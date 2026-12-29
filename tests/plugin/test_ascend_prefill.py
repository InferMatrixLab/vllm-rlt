"""Ascend prefill dispatch contracts using the real MRv2 CPU input buffers."""

import sys
from dataclasses import fields
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_rlt.config import AscendPrefillBucket as Bucket
from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.worker.ascend_prefill import PrefillPlan, capture_bindings, prepare_capture_layout


def select_bucket(spans, buckets, pages):
    return PrefillPlan(buckets).resolve(spans, pages)[0]


def prompt(count, key="p", start=0):
    return LoopSpan(key, start, count, 0, prefill=True)


def test_layouts_are_opt_in_and_normalized():
    assert not LoopRuntimeConfig.from_additional_config({}).ascend_prefill_layouts
    plan = LoopRuntimeConfig.from_additional_config(
        {
            "rlt_ascend_prefill_layouts": [[1024, 8, 0], [512, 4, 1], [512, 4, 0], [512, 4, 1]],
            "rlt_ascend_prefill_buckets": [1024, 512],
        }
    )
    assert plan.ascend_prefill_buckets == (512, 1024)
    assert plan.ascend_prefill_layouts == (Bucket(512, 4), Bucket(512, 4, 1), Bucket(1024, 8))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        128,
        [512, 4, 1],
        [[2, 2]],
        [[512, 2, 1, 0]],
        [[128, 0, 0]],
        [[64, 1, 0]],
        [[0, 2, 0]],
        [[3, 2, 0]],
        [[5, 4, 1]],
        [[512, 2, 2]],
        [[512, 3, -1]],
        [[4, 2, False]],
        [[512, 4, 0, False]],
        [[512, 4, 0, 127]],
        [[512, 4, 0, 507]],
        [[512, 4, 0, 128], [512, 4, 0]],
    ],
)
def test_invalid_layouts(bad):
    with pytest.raises(ValueError, match="prefill_layouts|Conflicting Ascend query limits"):
        LoopRuntimeConfig.from_additional_config({"rlt_ascend_prefill_layouts": bad})


def test_tight_packed_bound_checks_the_physical_tail():
    tight, ragged = Bucket.parse_layouts([[64, 4, 0, 16], [72, 4, 0, 32]])
    assert tight.fixed_offsets and not ragged.fixed_offsets
    assert Bucket(132, 5, 4).fixed_offsets
    assert not Bucket(2048, 16).fixed_offsets
    plan = PrefillPlan((ragged, tight))
    rows = tuple(prompt(16, str(i)) for i in range(4))
    assert plan.resolve(rows, (128,)) == (tight, "exact")
    # Each live row fits in 16, but the last would grow to 17.
    short = (prompt(15), *rows[1:])
    assert PrefillPlan((tight,)).resolve(short, (128,)) == (None, "query_limit")
    assert plan.resolve(short, (128,)) == (ragged, "padded")
    skew = (prompt(10, "x"), prompt(22, "y"), *rows[2:])
    assert plan.resolve(skew, (128,)) == (ragged, "padded")


def test_large_single_buckets_never_cross_an_unallocated_page():
    buckets = tuple(Bucket(n) for n in (64, 128, 256, 512, 1024))
    for n in range(1, 1026):
        got = select_bucket((prompt(n),), buckets, (128, 256))
        expected = next((b for b in buckets if 1 < n <= b.tokens <= ((n + 127) // 128) * 128), None)
        assert got == expected, n
    assert select_bucket((prompt(1023),), buckets, ()) is None
    assert select_bucket((prompt(1024),), buckets, ()) == Bucket(1024)


def test_match_uses_last_physical_query_and_all_page_sizes():
    pure, mixed = Bucket(512, 4), Bucket(512, 4, 1)
    plan = (Bucket(512), pure, mixed, Bucket(1024, 8))
    prompts = tuple(prompt(n, str(i)) for i, n in enumerate((135, 115, 125, 120)))
    # MRv2 sorts the longest prompt last. Its final page has room for 17 pads.
    assert select_bucket(prompts, plan, (64, 128)) == pure
    assert select_bucket(tuple(reversed(prompts)), plan, (64, 128)) == pure
    decode = LoopSpan("d", 37, 1, 0)
    rows = (prompt(128), decode, prompt(128, "q"), prompt(220, "r"))
    assert select_bucket(rows, plan, (64, 128)) == mixed
    assert select_bucket(rows, plan, (32, 128)) is None
    assert select_bucket(rows, (pure,), (128,)) is None
    # A global token sum that rounds safely can still overflow the last request.
    assert (
        select_bucket(
            (prompt(128), prompt(127, "a"), prompt(128, "b"), prompt(128, "c")), plan, (128,)
        )
        is None
    )
    assert select_bucket(tuple(prompt(128, str(i)) for i in range(8)), plan, (128,)) == Bucket(
        1024, 8
    )


def test_prompt_row_padding_is_explicit_and_part_of_tp_inventory():
    key = "rlt_ascend_prefill_row_padding"
    layouts = {"rlt_ascend_prefill_layouts": [[512, 4, 0, 256], [260, 6, 4, 128]]}
    parse = LoopRuntimeConfig.from_additional_config
    assert not any(b.pad_rows for b in parse(layouts).ascend_prefill_layouts)
    active = parse({key: True, **layouts}).ascend_prefill_layouts
    assert active == (Bucket(260, 6, 4, 128), Bucket(512, 4, 0, 256, pad_rows=True))
    assert active != parse(layouts).ascend_prefill_layouts
    for invalid in ("false", 1, None):
        with pytest.raises(ValueError, match="boolean"):
            parse({key: invalid})


def test_capacity_fallback_keeps_decode_split_and_real_pages():
    from vllm_rlt.worker.input_batch import _matches_prefill_rows

    batch = tuple(prompt(128, str(i)) for i in range(8))
    b4 = Bucket(512, 4, 0, 256, pad_rows=True)
    b8 = Bucket(1024, 8, 0, 128, pad_rows=True)
    plan = PrefillPlan((b8, b4))
    pages = (128, 256)
    for rows in (3, 5, 6, 7):
        target = b4 if rows == 3 else b8
        assert plan.resolve(batch[:rows], pages) == (target, "row_padded")
        local = tuple((s.request_id, i, 0, 128, True) for i, s in enumerate(batch[:rows]))
        assert _matches_prefill_rows(target, local)
        assert not _matches_prefill_rows(target, (*local[:-1], ("d", 1, 50, 1, False)))
        assert not _matches_prefill_rows(target, (*local[:-1], ("c", 1, 8, 128, True)))
    assert plan.resolve(batch[:4], pages) == (b4, "exact")
    assert plan.resolve(batch[:8], pages) == (b8, "exact")
    assert plan.resolve(batch[:3], (64, 128))[0] is None
    assert plan.resolve(batch[:3], ())[0] is None
    assert plan.resolve(batch[:1], pages)[0] is None
    assert plan.resolve((*batch[:2], LoopSpan("d", 3, 1, 0)), pages)[0] is None
    assert plan.resolve((*batch[:2], prompt(128, start=1)), pages)[0] is None
    assert plan.resolve((*batch[:2], prompt(1)), pages)[0] is None
    assert PrefillPlan((Bucket(512, 4, 0, 256),)).resolve(batch[:3], pages)[0] is None
    # The original exact-width bucket always wins, even when padding is enabled.
    exact = Bucket(384, 3)
    assert PrefillPlan((b4, exact)).resolve(batch[:3], pages) == (exact, "exact")


def test_multi_policy_changes_only_fresh_packed_prefill():
    single = Bucket(128)
    pair = Bucket(256, 2, 0, 254, pad_rows=True)
    multi = Bucket(512, 4, 0, 256, pad_rows=True)
    pages = (128,)
    for packed in ((), (pair, multi)):
        plan = PrefillPlan((single, *packed))
        assert plan.resolve((prompt(90),), pages) == (single, "padded")
        # A single request must not be routed through a packed capture.
        assert plan.resolve((prompt(160),), pages)[0] is None
        if not packed:
            continue
        exact = (prompt(150, "a"), prompt(106, "b"))
        assert plan.resolve(exact, pages) == (pair, "exact")
        tail = (prompt(150, "a"), prompt(90, "b"))
        assert plan.resolve(tail, pages) == (pair, "padded")
        short = (*tail, prompt(154, "c"))
        assert plan.resolve(short, pages)[0] == multi
        assert plan.resolve((*short, LoopSpan("d", 2, 1, 0)), pages)[0] is None
        assert plan.resolve((*tail, prompt(154, "c", start=1)), pages)[0] is None


def test_minimize_physical_tokens_before_row_count():
    fewer_rows = Bucket(256, 2, 0, 254, pad_rows=True)
    fewer_tokens = Bucket(224, 3, 0, 192, pad_rows=True)
    tie = Bucket(256, 3, 0, 192, pad_rows=True)
    rows = (prompt(70, "a"), prompt(140, "b"))
    for spans in (rows, rows[::-1]):
        plan = PrefillPlan((fewer_rows, fewer_tokens, tie))
        assert plan.resolve(spans, (128,)) == (fewer_tokens, "row_padded")
        assert PrefillPlan((tie, fewer_rows)).resolve(spans, (128,)) == (fewer_rows, "padded")
        # A page too small for the extra row prevents the alternative.
        assert plan.resolve(spans, (8, 128))[0] is None


def test_ragged_row_padding_respects_physical_query_bounds():
    b = Bucket(512, 4, 0, 256, pad_rows=True)
    plan = PrefillPlan((b,))

    def pick(*lengths):
        spans = tuple(prompt(n, str(i)) for i, n in enumerate(lengths))
        return plan.resolve(spans, (128,))[0]

    assert pick(101, 120, 163) == b  # one independent 128-token suffix
    assert pick(101, 120, 162) is None  # dummy would cross a page
    assert pick(128, 128, 254) == b
    assert pick(128, 128, 255) is None  # a one-token suffix changes SFA classification
    assert pick(128, 128, 256) is None
    assert pick(100, 125, 257) is None
    assert pick(128, 127) is None


def test_lookup_does_not_substitute_a_larger_row_split():
    plan = PrefillPlan((Bucket(1024, 8), Bucket(136, 9, 8), Bucket(264, 9, 8), Bucket(512, 4)))
    streams = tuple(LoopSpan(f"d{i}", 17 + i, 1, 0) for i in range(8))
    pages = (128,)
    assert plan.resolve((*streams, prompt(126)), pages) == (Bucket(136, 9, 8), "padded")
    assert plan.resolve((*streams, prompt(256)), pages) == (Bucket(264, 9, 8), "exact")
    assert plan.resolve((*streams, prompt(257)), pages) == (None, "capacity")
    assert plan.resolve((*streams, prompt(127, start=1)), pages) == (None, "continuation")
    # A 16-way, 2048-token wave stays eager unless explicitly captured.
    wave = tuple(prompt(128, str(i)) for i in range(16))
    assert plan.resolve(wave, pages) == (None, "row_split")
    assert plan.resolve(wave[:8], pages) == (Bucket(1024, 8), "exact")
    ragged = (*wave[:3], prompt(127, "fourth"))
    assert plan.resolve(ragged, pages) == (None, "page")


@pytest.mark.parametrize(
    "spans",
    [
        (prompt(128, "a"), prompt(128, "a")),
        (prompt(128), prompt(128, "b", start=4)),
        (prompt(255), prompt(1, "b")),
        (prompt(255), LoopSpan("b", 0, 1, 0)),
        (prompt(254), LoopSpan("b", 6, 2, 0)),
        (LoopSpan("a", 3, 1, 0), LoopSpan("b", 5, 1, 0)),
    ],
)
def test_ambiguous_or_cached_batches_do_not_enter_prefill(spans):
    assert select_bucket(spans, (Bucket(256, 2), Bucket(256, 2, 1)), (128,)) is None


@pytest.mark.parametrize(
    ("bucket", "counts"),
    [
        (Bucket(512, 4), [128] * 4),
        (Bucket(512, 4, 0, 128), [128] * 4),
        (Bucket(1024, 8), [128] * 8),
        (Bucket(256, 4, 2), [1, 1, 127, 127]),
        (Bucket(512, 4, 1), [1, 170, 170, 171]),
    ],
)
def test_native_dummy_uses_real_decode_boundary(monkeypatch, bucket, counts):
    states = NS(PrefillNoCache="fresh", ChunkedPrefill="mixed")
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.attention_v1", NS(AscendAttentionState=states)
    )
    update = Mock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.rotary_embedding", NS(update_cos_sin=update))
    buffers = InputBuffers(8, 1024, device=torch.device("cpu"))
    batch = InputBatch.make_dummy(
        bucket.requests, bucket.tokens, buffers, max_query_len=bucket.max_query_len
    )
    # The Ascend subclass uses the native CPU lengths as its NumPy view.
    batch = NS(
        **{f.name: getattr(batch, f.name) for f in fields(batch)},
        seq_lens_np=batch.seq_lens_cpu_upper_bound.numpy(),
    )
    prepare_capture_layout(batch, bucket)
    d = bucket.decodes
    assert batch.attn_state == ("mixed" if d else "fresh")
    assert batch.num_scheduled_tokens.tolist() == counts
    assert batch.is_prefilling_np.tolist() == [i >= d for i in range(len(counts))]
    assert batch.query_start_loc.tolist() == batch.query_start_loc_np.tolist()
    assert batch.query_start_loc.diff().tolist() == counts
    assert torch.equal(batch.logits_indices, batch.query_start_loc[1:] - 1)
    assert (
        batch.seq_lens.tolist()
        == batch.seq_lens_np.tolist()
        == [n + int(i < d) for i, n in enumerate(counts)]
    )
    assert batch.positions.tolist() == [1] * d + [i for n in counts[d:] for i in range(n)]
    update.assert_called_once_with(batch.positions)


def test_indexer_and_sfa_keep_distinct_capture_contracts():
    lens = torch.arange(2, dtype=torch.int32)
    sfa = NS(num_actual_tokens=129, num_decode_tokens=1, cum_query_lens=lens, seq_lens=lens)
    indexer = NS(
        num_actual_tokens=129,
        num_decode_tokens=0,
        actual_seq_lengths_query=lens,
        actual_seq_lengths_key=lens,
        seq_lens=lens,
    )
    metadata = {"sfa": sfa, "alias": sfa, "index": indexer}
    bindings = capture_bindings(metadata, Bucket(129, 2, 1))
    assert len(bindings) == 2
    lens.add_(2)
    for entry in bindings:
        entry.check(metadata, 129)
    for name in ("seq_lens", "actual_seq_lengths_query", "actual_seq_lengths_key"):
        setattr(indexer, name, lens.clone())
        with pytest.raises(RuntimeError, match=f"index.{name}"):
            bindings[1].check(metadata, 129)
        setattr(indexer, name, lens)
    sfa.num_decode_tokens = 0
    with pytest.raises(RuntimeError, match="split"):
        bindings[0].check(metadata, 129)
    with pytest.raises(ValueError, match="split"):
        capture_bindings(metadata, Bucket(129, 2, 1))


def test_batch_padding_is_bounded_even_on_large_pages():
    buckets = (Bucket(128, 2),)
    assert select_bucket((prompt(3), prompt(4, "b")), buckets, (128,)) is None
    assert select_bucket((prompt(32), prompt(32, "b")), buckets, (128,)) == buckets[0]


def test_only_largest_fresh_query_can_own_physical_padding():
    from vllm_rlt.worker.input_batch import _matches_prefill_rows

    bucket = Bucket(256, 3, 1)
    decoder = ("stream", 2, 66, 1, False)
    first, last = ("p", 0, 0, 64, True), ("q", 1, 0, 177, True)
    assert _matches_prefill_rows(bucket, (decoder, first, last))
    assert not _matches_prefill_rows(bucket, (decoder, last, first))
    assert not _matches_prefill_rows(bucket, (first, decoder, last))
    assert not _matches_prefill_rows(bucket, (decoder, first, ("q", 1, 1, 177, True)))
    assert not _matches_prefill_rows(bucket, (decoder, first, ("q", 1, 0, 192, True)))
    assert not _matches_prefill_rows(Bucket(256, 3, 1, 180), (decoder, first, last))


def test_capture_plan_rejects_overcommit_before_capture():
    from vllm_rlt.worker.ascend_prefill import capture_plan

    runner = NS(model_config=NS(max_model_len=2048), block_tables=NS(block_sizes=[128]))
    config = NS(
        scheduler_config=NS(
            max_num_batched_tokens=1024, max_num_seqs=8, enable_chunked_prefill=False
        )
    )
    for row in ([1024, 9, 0], [1025, 4, 0], [128, 3, 1]):
        config.additional_config = {"rlt_ascend_prefill_layouts": [row]}
        with pytest.raises(ValueError, match="limit|chunked"):
            capture_plan(config, runner)
    config.scheduler_config.enable_chunked_prefill = True
    assert capture_plan(config, runner) == ((Bucket(128, 3, 1),), (128,), ())


def test_tp_disagrees_on_one_mixed_layout_only(monkeypatch):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import parallel_graph
    from vllm_rlt.worker.graph_utils import graph_stages
    from vllm_rlt.worker.npu_graph import LoopAscendGraphManager

    layout = LoopLayout(2, True, True, False)
    pure, mixed = Bucket(512, 4), Bucket(512, 4, 1)
    manager = object.__new__(LoopAscendGraphManager)
    manager._stage_signature = ("sfa",)
    manager.mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager.prefill_buckets = (pure, mixed)
    manager.full_decode_sizes = manager.piecewise_sizes = ()
    manager.prefill_graphs = {
        (op, depth, b): object()
        for op, depth in graph_stages(layout)
        for b in manager.prefill_buckets
    }
    runner = NS(parallel_config=NS(tensor_parallel_size=8))
    monkeypatch.setattr(parallel_graph, "_tp_graph_ineligibility_reason", lambda _: None)
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, local, *, group):
        mode, inventory = local
        peer = inventory.copy()
        del peer["prefill", mixed]
        peers[:] = [local] * 7 + [(mode, peer)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert manager.prefill_buckets == (pure,)
    assert manager.prefill_plan.enabled == {pure}
    assert ("prefill", mixed) not in manager.capture_inventory(layout)
    op, depth = graph_stages(layout)[0]
    del manager.prefill_graphs[op, depth, pure]
    assert not manager.capture_inventory(layout)


def test_piecewise_only_pads_compute_rows():
    from vllm_rlt.worker.ascend_piecewise import prefill_capacity

    key = "rlt_ascend_piecewise_sizes"
    config = LoopRuntimeConfig.from_additional_config
    assert config({}).ascend_piecewise_sizes == ()
    sizes = config({key: [256, 128, 128]}).ascend_piecewise_sizes
    assert sizes == (128, 256)
    for invalid in (None, [], 128, [True], [1], [128.0]):
        with pytest.raises(ValueError, match=key):
            config({key: invalid})
    assert prefill_capacity(sizes, (prompt(43), prompt(73, "b"))) == 128
    assert prefill_capacity(sizes, (prompt(129, start=256),)) == 256
    for spans in (
        (),
        (prompt(63),),
        (prompt(257),),
        (prompt(64), prompt(64, start=64)),
        (prompt(64), prompt(1, "b")),
        (prompt(64), LoopSpan("d", 0, 1, 0)),
        (prompt(64), LoopSpan("d", 8, 2, 0)),
        (prompt(64), LoopSpan("p", 64, 1, 0)),
        (LoopSpan("d", 8, 1, 0),),
    ):
        assert prefill_capacity(sizes, spans) is None


def test_piecewise_selects_by_total_tokens_without_reordering_the_batch():
    from vllm_rlt.worker.ascend_piecewise import prefill_capacity

    sizes = (128, 256, 512, 1024, 2048)
    decodes = tuple(LoopSpan(str(i), i + 1, 1, 0) for i in range(7))
    for start in (0, 2048):
        group = (*decodes, prompt(128, start=start))
        assert prefill_capacity(sizes, group) == 256
        assert prefill_capacity(sizes, group[::-1]) == 256
    assert prefill_capacity(sizes, (*decodes, prompt(2041, start=1024))) == 2048
    assert prefill_capacity(sizes, (*decodes, prompt(2042))) is None
    assert prefill_capacity(sizes, (*decodes, prompt(56))) is None
    assert prefill_capacity(sizes, (*decodes, prompt(57))) == 128
    assert prefill_capacity(sizes, decodes) is None


def test_piecewise_one_token_requires_history_and_keeps_prefill_identity():
    from vllm_rlt.worker.ascend_piecewise import prefill_capacity

    sizes = (128, 256)
    tail = prompt(1, start=2048)
    decode = LoopSpan("d", 4, 1, 0)
    for group in ((tail,), (decode, tail), (tail, prompt(127, "b"))):
        assert prefill_capacity(sizes, group) == 128
    assert tail.prefill and tail.token_start == 2048
    assert prefill_capacity(sizes, (prompt(1),)) is None
    assert prefill_capacity(sizes, (tail, prompt(2, "b"))) is None
    assert prefill_capacity((), (tail,)) is None
