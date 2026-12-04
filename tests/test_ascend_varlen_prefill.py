"""Exercise the engine's KV manager with a real paged NPU op or a CPU contract double."""

import math

import pytest
import torch
from torch.nn import functional as F

from vllm_rlt.attention.backend import AttentionBackend, BackendCapabilities
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from vllm_rlt.device import resolve_device
from vllm_rlt.kernels.ascend_attention import AscendAttention, AscendPagedPrefill

# Absolute starting position and query length, in packed request order.
SCENARIOS = [
    ("c4_h1", [(128, 16), (0, 144), (0, 144), (0, 144)], True),
    ("all_suffix", [(96, 32)] * 4, True),
    ("cold_ragged", [(0, 15), (0, 16), (0, 17)], True),
    ("mixed_q_and_kv", [(128, 16), (0, 96), (160, 32)], True),
    ("one_token_suffix", [(16, 1), (32, 17), (0, 31)], True),
    ("long_suffix", [(2048, 16), (64, 16)], True),
    ("cold_uniform", [(0, 32)] * 3, False),
    ("single_cold_later_chunk", [(16, 7)], False),
    ("single_cold_initial", [(0, 32)], False),
    ("decode", [(16, 1), (32, 1)], False),
]


def dense(q, k, v, start):
    # Full original request in FP32, independent of the paged operator metadata.
    causal = torch.arange(len(k))[None, :] <= (start + torch.arange(len(q)))[:, None]
    return F.scaled_dot_product_attention(
        q.float().transpose(0, 1),
        k.float().transpose(0, 1),
        v.float().transpose(0, 1),
        attn_mask=causal,
    ).transpose(0, 1)


def cpu_paged(q, keys, values, **args):
    assert args["input_layout"] == "TND" and args["block_size"] == 16
    assert args["num_heads"] == args["num_key_value_heads"] == 16
    assert args["sparse_mode"] == 3 and args["inner_precise"] == 0
    assert args["scale"] == 128**-0.5
    mask = args["atten_mask"]
    assert mask.shape == (2048, 2048) and mask.dtype == torch.bool
    assert mask[0, 1] and not mask[1, 0] and not mask[2, 2]
    outputs = []
    begin = 0
    for end, kv, table in zip(
        args["actual_seq_lengths"], args["actual_seq_lengths_kv"], args["block_table"], strict=True
    ):
        pages = table[: math.ceil(kv / 16)].long()
        k = keys[pages].view(-1, 16, 128)[:kv]
        v = values[pages].view(-1, 16, 128)[:kv]
        outputs.append(dense(q[begin:end], k, v, kv - (end - begin)))
        begin = end
    assert begin == len(q)
    return torch.cat(outputs).to(q.dtype), None


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("npu:0", marks=pytest.mark.npu)])
@pytest.mark.parametrize("case,spans,fuses", SCENARIOS, ids=[s[0] for s in SCENARIOS])
@torch.inference_mode()
def test_varlen_pool_attention(device_name, case, spans, fuses):
    device = resolve_device(device_name)
    if device_name == "cpu":
        operator = cpu_paged
    else:
        import torch_npu

        torch.npu.set_device(device)
        operator = torch_npu.npu_fused_infer_attention_score

    def checked_operator(q, k, v, **kwargs):
        # Full pool aliases, including the second layer; no layer repack or gather.
        assert k.data_ptr() == cache.key_cache.data_ptr()
        assert v.data_ptr() == cache.value_cache.data_ptr()
        assert kwargs["block_table"].dtype == torch.int32
        return operator(q, k, v, **kwargs)

    strategy = AscendPagedPrefill(checked_operator)
    backend = AttentionBackend(
        AscendAttention(),
        BackendCapabilities(packed_prefill=True),
        {"selected_backend": "ascend_eager"},
        strategy,
    )
    layers, loops = 2, 4
    blocks = loops * sum(math.ceil((s + n) / 16) for s, n in spans)
    cache = KVCacheManager(
        layers, 16, 128, blocks, 16, loops, device=device, dtype=torch.bfloat16, attention=backend
    )
    generator = torch.Generator().manual_seed(421559278)

    def tensor(rows):
        return torch.randn(rows, 16, 128, generator=generator).to(torch.bfloat16)

    query = tensor(sum(n for _, n in spans))
    ids, depths, positions = [], [], []
    # Use separate logical sequences and recurrence planes across the batch.
    for i, (start, n) in enumerate(spans):
        rid = str(i)
        assert cache.allocate(rid, start + n)
        ids.extend([rid] * n)
        depths.extend([i % loops] * n)
        positions.extend(range(start, start + n))
    batch = cache._prepare_batch(ids, depths, positions, for_write=False, packed_prefill=True)
    with pytest.raises(RuntimeError, match="uninitialized KV history"):
        cache._attend_prepared(0, batch, query.to(device))
    assert strategy.calls == 0
    for layer in range(layers):
        references = []
        begin = 0
        for i, (start, n) in enumerate(spans):
            kv = start + n
            k, v = tensor(kv), tensor(kv)
            cache.write(
                layer, [str(i)] * kv, [i % loops] * kv, list(range(kv)), k.to(device), v.to(device)
            )
            references.append(dense(query[begin : begin + n], k, v, start))
            begin += n
        out = cache._attend_prepared(layer, batch, query.to(device))
        torch.testing.assert_close(out.cpu().float(), torch.cat(references), atol=0.016, rtol=0.02)
    assert strategy.calls == (layers if fuses else 0)
    assert strategy.plans == int(fuses)
    cache.free("0")
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query.to(device))
    assert strategy.calls == (layers if fuses else 0)


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("npu:0", marks=pytest.mark.npu)])
@pytest.mark.parametrize(
    "prefix_len,chunks,layers,loops",
    [
        (96, (32, 8, 1), 2, 4),
        *((96, (n,), 1, 1) for n in (1, 15, 17, 31, 33)),
        (3072, (256, 256, 256, 256), 1, 1),
    ],
    ids=["four_depths", "q1", "q15", "q17", "q31", "q33", "w3_chunks"],
)
@torch.inference_mode()
def test_single_hit_across_chunks_and_decode(device_name, prefix_len, chunks, layers, loops):
    device = resolve_device(device_name)
    operator = cpu_paged
    if device.type == "npu":
        import torch_npu

        torch.npu.set_device(device)
        operator = torch_npu.npu_fused_infer_attention_score

    strategy = AscendPagedPrefill(operator)
    backend = AttentionBackend(
        AscendAttention(),
        BackendCapabilities(packed_prefill=True),
        {"selected_backend": "ascend_eager"},
        strategy,
    )
    total = prefix_len + sum(chunks)
    cache = KVCacheManager(
        layers,
        16,
        128,
        loops * math.ceil(total / 16),
        16,
        loops,
        device=device,
        dtype=torch.bfloat16,
        attention=backend,
        enable_prefix_caching=True,
    )
    gen = torch.Generator().manual_seed(797543261)
    k, v = [torch.randn(layers, loops, total, 16, 128, generator=gen).bfloat16() for _ in range(2)]
    q = torch.randn(total, 16, 128, generator=gen).bfloat16()
    assert cache.allocate("donor", prefix_len)
    for layer in range(layers):
        for depth in range(loops):
            cache.write(
                layer,
                ["donor"] * prefix_len,
                [depth] * prefix_len,
                list(range(prefix_len)),
                k[layer, depth, :prefix_len].to(device),
                v[layer, depth, :prefix_len].to(device),
            )
    cache.publish_prefix("donor", list(range(prefix_len)), prefix_len)
    cache.free("donor")
    prefix = cache.lookup_prefix(list(range(total)))
    assert len(prefix) == prefix_len // 16 and cache.allocate("target", total, prefix=prefix)

    start = prefix_len
    for n in chunks:
        end = start + n
        for depth in range(loops):
            ids, depths, pos = ["target"] * n, [depth] * n, list(range(start, end))
            batch = cache._prepare_batch(ids, depths, pos, for_write=False, packed_prefill=True)
            before = strategy.calls
            before_sdpa = cache.attention.kernel.sdpa_calls
            query = q[start:end].to(device)
            for layer in range(layers):
                with pytest.raises(RuntimeError, match="uninitialized KV history"):
                    cache._attend_prepared(layer, batch, query)
                cache.write(
                    layer,
                    ids,
                    depths,
                    pos,
                    k[layer, depth, start:end].to(device),
                    v[layer, depth, start:end].to(device),
                )
                actual = cache._attend_prepared(layer, batch, query)
                ref = dense(q[start:end], k[layer, depth, :end], v[layer, depth, :end], start)
                torch.testing.assert_close(actual.cpu().float(), ref, atol=0.016, rtol=0.02)
            assert strategy.calls - before == (layers if n > 1 else 0)
            assert cache.attention.kernel.sdpa_calls - before_sdpa == (layers if n == 1 else 0)
        start = end

    def private_pages():
        return {
            page for d in range(loops) for page in cache.get_block_table("target", d)[len(prefix) :]
        }

    original_pages = private_pages()
    cache.free("target")
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query)
    assert cache.num_used_blocks == 0
    if chunks != (33,):
        return
    # The same request ID claims exactly the same physical suffix pages again.
    assert cache.allocate("target", total, prefix=prefix)
    assert original_pages and private_pages() == original_pages
    before = strategy.calls
    with pytest.raises(RuntimeError, match="stale"):
        cache._attend_prepared(0, batch, query)
    assert strategy.calls == before
    n = chunks[0]
    ids, depths, pos = ["target"] * n, [0] * n, list(range(prefix_len, prefix_len + n))
    fresh = cache._prepare_batch(ids, depths, pos, for_write=False, packed_prefill=True)
    query = q[prefix_len : prefix_len + n].to(device)
    with pytest.raises(RuntimeError, match="uninitialized KV history"):
        cache._attend_prepared(0, fresh, query)
    # Different contents in the recycled pages make a stale mapping observable.
    changed_v = v[0, 0, : prefix_len + n].clone()
    changed_v[prefix_len:] += 8
    cache.write(
        0,
        ids,
        depths,
        pos,
        k[0, 0, prefix_len : prefix_len + n].to(device),
        changed_v[prefix_len:].to(device),
    )
    result = cache._attend_prepared(0, fresh, query)
    ref = dense(query.cpu(), k[0, 0, : prefix_len + n], changed_v, prefix_len)
    torch.testing.assert_close(result.cpu().float(), ref, atol=0.016, rtol=0.02)
    assert strategy.calls == before + 1
    cache.free("target")
    assert cache.num_used_blocks == 0


@pytest.mark.parametrize("changes", [{"page": 128}, {"packed": False}, {"streams": True}])
def test_invalid_paged_prefill_configuration(changes):
    from tests.test_device import npu_model_stub
    from vllm_rlt import CacheConfig, ExecutionConfig
    from vllm_rlt.engine.stage_engine import StageEngine

    model = npu_model_stub(num_attention_heads=16, num_key_value_heads=16, head_dim=128)
    with pytest.raises(ValueError, match="Ascend paged prefill"):
        StageEngine(
            model,
            attention_backend="ascend_eager",
            cache_config=CacheConfig(block_size=changes.get("page", 16), num_blocks=8),
            execution_config=ExecutionConfig(
                ascend_paged_prefill=True,
                multi_stream=changes.get("streams", False),
                packed_prefill=changes.get("packed", True),
            ),
        )


@pytest.mark.parametrize(
    "hot,expected_hits", [(0, [0] * 4), (1, [0, 0, 0, 32]), (2, [0, 48, 0, 48]), (4, [48] * 4)]
)
@torch.inference_mode()
def test_queued_continuations_use_surviving_pages(monkeypatch, hot, expected_hits):
    from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
    from vllm_rlt.engine import stage_engine
    from vllm_rlt.models.ouro import OuroConfig, OuroForCausalLM
    from vllm_rlt.request import RequestPhase

    model = (
        OuroForCausalLM(
            OuroConfig(hidden_size=32, intermediate_size=32, num_hidden_layers=1, vocab_size=128)
        )
        .bfloat16()
        .eval()
    )
    strategy = AscendPagedPrefill(cpu_paged)
    backend = AttentionBackend(
        AscendAttention(),
        BackendCapabilities(packed_prefill=True),
        {"selected_backend": "ascend_eager"},
        strategy,
    )
    monkeypatch.setattr(stage_engine, "create_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(stage_engine, "packed_prefill_eligible", lambda *args, **kwargs: True)
    engine = stage_engine.StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(num_blocks=60, block_size=16, enable_prefix_caching=True),
        execution_config=ExecutionConfig(multi_stream=False, use_uva=False, packed_prefill=True),
        scheduler_config=SchedulerConfig(
            max_num_seqs=2, max_num_batched_tokens=64, prefill_chunk_size=32
        ),
    )
    params = SamplingParams(max_tokens=2, temperature=0, min_loops=4, max_loops=4, ignore_eos=True)
    shared = list(range(16, 64))
    try:
        engine.add_request("donor", shared + [8] * 16, params)
        while engine.has_unfinished_requests():
            engine.step()
        cache = engine.cache_manager
        before = cache.prefix_hits
        for i in range(4):
            is_hot = (i + 1) * hot // 4 > i * hot // 4
            tokens = (shared if is_hot else [i] * 48) + [9 + i] * 16
            engine.add_request(str(i), tokens, params)
        starts, completions = {}, {}
        rows = 0
        while engine.has_unfinished_requests():
            previous_calls = strategy.calls
            outputs = engine.step()
            schedule = engine.last_schedule
            if schedule and schedule.phase == RequestPhase.PREFILL:
                for item in schedule.requests:
                    starts.setdefault(item.request.request_id, item.token_start)
                    rows += item.token_count
                if all(starts[item.request.request_id] > 0 for item in schedule.requests):
                    # Each layer and loop handles the entire borrowed suffix batch in one call.
                    assert strategy.calls - previous_calls == 4
            else:
                assert strategy.calls == previous_calls
            for out in outputs:
                if out.finished:
                    completions[out.request_id] = (
                        len(out.token_ids),
                        out.exit_depths,
                        out.finish_reason,
                    )
        assert [starts[str(i)] for i in range(4)] == expected_hits
        assert cache.prefix_hits - before == sum(expected_hits)
        assert rows == 256 - sum(expected_hits)
        assert completions == {str(i): (2, [4, 4], "length") for i in range(4)}
        assert cache.num_used_blocks == 0
    finally:
        engine.close()
