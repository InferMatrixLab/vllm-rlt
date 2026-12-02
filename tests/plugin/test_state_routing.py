from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_draft_batch_snapshot_survives_source_reuse(order):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling2.state import _InklingState
    from vllm_rlt.worker.loop_execution import LoopExecution

    stack = torch.arange(4 * 3 * 2).reshape(4, 3, 2)
    original = stack.clone()
    state = _InklingState(stack, stack[0], stack[1:2], stack[2:3], 0, 2)
    spans = tuple(LoopSpan(req, 5, 1, 0, draft_coda=True) for req in ("a", "b"))
    drafts = {}
    state.store_draft_rows(spans, drafts)
    frame = drafts["a"][5].frame
    assert frame is not None and frame is drafts["b"][5].frame
    stack.fill_(-1)
    ordered = tuple(spans[i] for i in order)
    step = LoopExecution(LoopOp.CODA, ordered, {}, drafts)
    step.ordered_spans = ordered
    step.num_tokens_after_padding = 2
    model = object.__new__(LoopInklingForConditionalGeneration)
    result = model._pop_batch_state(step)
    assert (result is frame) == (order == (0, 1))
    assert torch.equal(result.stack[:3], original[:3, list(order)])
    assert torch.equal(result.inputs, original[1:2, list(order)])
    assert torch.equal(result.prelude, original[0, list(order)])
    assert torch.equal(result.bank, original[2:3, list(order)])


def test_prefill_coda_keeps_the_exact_suffix_of_the_worker_state():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling2.state import _InklingState
    from vllm_rlt.worker.loop_execution import LoopExecution

    stack = torch.arange(16).reshape(2, 8, 1)
    original = _InklingState(stack, stack[0], stack[:1], None, 0, 1)
    prefix = LoopSpan("prompt", 10, 7, 2, prefill=True, coda_remainder=1)
    states = {"prompt": {10: original}}
    step = LoopExecution(LoopOp.CODA, (prefix,), states, {})
    step.ordered_spans = step.spans
    actual = LoopInklingForConditionalGeneration._pop_batch_state(SimpleNamespace(), step)
    assert torch.equal(actual.stack, stack[:, :7])
    assert tuple(states["prompt"]) == (17,)
    assert torch.equal(states["prompt"][17].stack, stack[:, 7:])

    suffix = LoopSpan("prompt", 17, 1, 2, prefill=True, sample=True)
    step = LoopExecution(LoopOp.CODA, (suffix,), states, {})
    step.ordered_spans = step.spans
    actual = LoopInklingForConditionalGeneration._pop_batch_state(SimpleNamespace(), step)
    assert torch.equal(actual.inputs, stack[:1, 7:])
    assert not states["prompt"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_live_core_routes_reuse_kernel_across_batch_shapes():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.state import CoreRoutes, _route_live_rows, route_live_rows

    hidden = 2304
    generator = torch.Generator(device="cuda").manual_seed(413)
    cache = _route_live_rows.device_caches[torch.cuda.current_device()][0]
    keys = None
    for stride, continuing, terminal, width in (
        (36_864, 2, 2, 3),
        (147_456, 1, 15, 16),
        (1_769_472, 16, 1, 16),
        (147_456, 16, 16, 32),
    ):
        rows = continuing + terminal
        order = sorted(range(rows), key=lambda row: row % 2)
        core_rows, coda_rows = sorted(order[:continuing]), sorted(order[continuing:])
        offsets = [None] * rows
        for lane, indices in enumerate((core_rows, coda_rows)):
            for destination, source in enumerate(indices):
                offsets[source] = (source, destination, lane)
        routes = CoreRoutes(
            ([], []),
            (continuing, terminal),
            torch.tensor(offsets, device="cuda", dtype=torch.int32).flatten(),
        )
        reference = torch.randn((3, rows, hidden), device="cuda", generator=generator).bfloat16()

        def pitched(values):
            return torch.empty_strided(
                values.shape, (stride, hidden, 1), device="cuda", dtype=values.dtype
            ).copy_(values)

        stack = pitched(reference)
        previous = pitched(-reference[:2])
        inputs = pitched(reference[:2])
        state = SimpleNamespace(
            stack=stack, prelude=reference[2], inputs=previous, bank=True, prelude_blocks=1
        )
        seq_idx = torch.arange(rows, device="cuda", dtype=torch.int32)
        cstack, cp, ci, bank, tstack, tp, ti = route_live_rows(
            state, 2, inputs, routes, seq_idx, width
        )
        if keys is None:
            keys = set(cache)
        assert set(cache) == keys

        for actual, expected in (
            (cstack[0, :continuing], stack[0, core_rows]),
            (cstack[1, :continuing], state.prelude[core_rows]),
            (cp[:continuing], state.prelude[core_rows]),
            (ci[:, :continuing], previous[:, core_rows]),
            (bank[0, :continuing], stack[2, core_rows]),
            (tstack, stack[:, coda_rows]),
            (tp, state.prelude[coda_rows]),
            (ti, inputs[:, coda_rows]),
        ):
            assert torch.equal(actual, expected)
        for padding in (
            cstack[:2, continuing:],
            cp[continuing:],
            ci[:, continuing:],
            bank[:, continuing:],
        ):
            assert torch.count_nonzero(padding).item() == 0


@pytest.mark.parametrize(
    "device",
    (
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="requires CUDA state movement",
            ),
        ),
    ),
)
@pytest.mark.parametrize("with_inputs", (False, True))
def test_gather_state_rows_reorders_live_rows_and_clears_padding(device, with_inputs):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.state import gather_state_rows

    source = torch.tensor([10, -1, 20, -1], device=device, dtype=torch.bfloat16)
    source = source.reshape(1, 4, 1).expand(4, 4, 1)
    stack, prelude, inputs, bank = gather_state_rows(
        source,
        source[0],
        source[:1].float() if with_inputs else None,
        source[1:3] if with_inputs else None,
        torch.tensor([2, 0], device=device),
        3,
        padded_tokens=3,
    )
    assert stack[:3, :, 0].tolist() == [[20, 10, 0]] * 3
    assert prelude[:, 0].tolist() == [20, 10, 0]
    if with_inputs:
        assert inputs.dtype == torch.float32
        assert inputs[0, :, 0].tolist() == [20, 10, 0]
        assert bank[:, :, 0].tolist() == [[20, 10, 0]] * 2
    else:
        assert inputs is None and bank is None


def test_mixed_core_retains_owned_rows_from_a_decode_slot():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling2.state import _InklingState, _InklingStateSlot

    rows = torch.arange(12).reshape(3, 4, 1)
    backing = _InklingState(rows, rows[0], rows[:1], rows[1:2], 0, 2)
    prefill = backing.slice_rows(0, 2)
    spans = (LoopSpan("decode", 8, 1, 1), LoopSpan("prompt", 0, 2, 0, prefill=True))
    step = SimpleNamespace(
        states_by_request={
            "decode": {8: _InklingStateSlot(backing, 2)},
            "prompt": {0: prefill},
        }
    )

    decode, prompt = LoopInklingForConditionalGeneration._pop_core_states(step, spans)
    rows.zero_()

    assert decode.stack[:, 0, 0].tolist() == [2, 6, 10]
    assert decode.inputs.flatten().tolist() == [2]
    assert decode.bank.flatten().tolist() == [6]
    assert prompt is prefill
    assert not any(step.states_by_request.values())


@pytest.mark.parametrize(
    "device",
    (
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="requires CUDA state movement",
            ),
        ),
    ),
)
def test_decode_state_slots_gather_by_mrv2_order_and_preserve_live_positions(device):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.state import _InklingDecodeStatePool, _InklingState

    source = torch.tensor([10, 20], device=device, dtype=torch.bfloat16)
    source = source.reshape(1, 2, 1).expand(4, 2, 1)
    first = _InklingState(source, source[0], source[:1].float(), source[1:3], 1, 2)
    pool = _InklingDecodeStatePool(4)
    store = {}
    spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 11, 1, 0))
    pool.store(first, spans, store, (2, 0), torch.tensor([2, 0], device=device))

    slab = store["a"][8].state
    gathered = slab.select_rows(torch.tensor([0, 2], device=device), padded_tokens=3)
    assert gathered.stack[:3, :, 0].tolist() == [[20, 10, 0]] * 3
    assert gathered.prelude[:, 0].tolist() == [20, 10, 0]
    assert gathered.inputs.dtype == torch.float32
    assert gathered.inputs[0, :, 0].tolist() == [20, 10, 0]
    assert gathered.bank[:, :, 0].tolist() == [[20, 10, 0]] * 2

    next_state = _InklingState(
        first.stack[:, :1] + 5,
        first.prelude[:1],
        first.inputs[:, :1],
        first.bank[:, :1],
        1,
        2,
    )
    pool.store(next_state, (LoopSpan("a", 9, 1, 0),), store, (2,), torch.tensor([2], device=device))
    assert store["a"][8].stack[:3, 0, 0].tolist() == [10, 10, 10]
    assert slab.stack[:3, 2, 0].tolist() == [15, 15, 15]


def test_packed_decode_writes_terminal_and_continuing_slots_in_request_order(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2 import model as inkling_plugin
    from vllm_rlt.models.inkling2.state import _InklingDecodeStatePool, _InklingState

    state_cls = _InklingState
    scheduler_state = {}
    slots = (2, 0, 3, 1)
    spans = (
        LoopSpan("a", 8, 1, 1, last_core=True),
        LoopSpan("b", 11, 1, 0),
        LoopSpan("c", 7, 1, 1),
        LoopSpan("d", 13, 1, 2, last_core=True),
    )
    step = SimpleNamespace(
        ordered_spans=spans,
        states_by_request=scheduler_state,
        prepared_batch=SimpleNamespace(
            row_keys=tuple(
                (span.request_id, slot) for span, slot in zip(spans, slots, strict=True)
            ),
            input_batch=SimpleNamespace(idx_mapping=torch.tensor(slots)),
        ),
    )
    stack = torch.arange(12).reshape(3, 4, 1)
    execution = SimpleNamespace(stack=stack, num_blocks=2, coda_inputs=stack[:1] + 100)
    states = []
    for index, span in enumerate(spans):
        row = stack[:, index : index + 1]
        states.append(state_cls(row, row[0], row[:1] + 20, row[1:2] if span.depth else None, 0, 0))
    monkeypatch.setattr(
        inkling_plugin,
        "async_tensor_h2d",
        lambda values, *, device, dtype: torch.tensor(values, device=device, dtype=dtype),
    )

    def continue_core(state, previous):
        state.inputs = previous if previous is not None else state.prelude.unsqueeze(0)
        state.bank = state.stack[1:2].clone()
        state.num_blocks = 0

    pool = _InklingDecodeStatePool(4)
    adapter = SimpleNamespace(_prepare_next_core_state=continue_core)
    inkling_plugin.LoopInklingForConditionalGeneration._store_packed_decode(
        adapter,
        step,
        pool,
        states,
        execution,
    )
    for span, slot, expected in zip(spans, slots, (100, 1, 22, 103), strict=True):
        stored = scheduler_state[span.request_id][span.token_start]
        assert stored.index == slot
        assert stored.get_row_state().inputs.item() == expected


@pytest.mark.parametrize("prefill_count", (1, 4))
def test_merged_core_stages_both_routes_in_one_transfer(monkeypatch, prefill_count):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2 import model as inkling_plugin

    transfers = []

    def transfer(indices, *, device, dtype):
        transfers.append((indices, device, dtype))
        return torch.tensor(indices, dtype=dtype)

    monkeypatch.setattr(inkling_plugin, "async_tensor_h2d", transfer)
    step = SimpleNamespace(
        ordered_spans=(
            LoopSpan("a", 5, 1, 0, last_core=True),
            LoopSpan("b", 7, prefill_count, 0, prefill=prefill_count > 1),
            LoopSpan("c", 9, 1, 0, last_core=True),
        )
    )
    continuing, terminal = inkling_plugin.LoopInklingForConditionalGeneration._prepare_core_routes(
        step, "cuda"
    )
    continuing_rows = list(range(1, prefill_count + 1))
    terminal_rows = [0, prefill_count + 1]
    assert transfers == [(continuing_rows + terminal_rows, "cuda", torch.long)]
    assert continuing[0] == [1] and continuing[1].tolist() == continuing_rows
    assert terminal[0] == [0, 2] and terminal[1].tolist() == terminal_rows


@pytest.mark.parametrize(
    ("rows", "physical_tokens", "reuse"),
    (((0, 1), 8, True), ((1, 0), 8, False), ((0,), 8, False), ((0, 1), 5, False)),
)
def test_routed_state_reuse_requires_the_complete_frame_in_order(rows, physical_tokens, reuse):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling2.state import _InklingState

    stack = torch.arange(16).reshape(2, 8, 1)
    frame = _InklingState(stack, stack[0], stack[:1], None, 0, 0)
    spans = (LoopSpan("prefill", 32, 3, 1, prefill=True), LoopSpan("decode", 8, 2, 1))
    states = {}
    frame.store_rows(spans, states, copy=False, keep_frame=True)
    step = SimpleNamespace(
        ordered_spans=tuple(spans[index] for index in rows),
        states_by_request=states,
        draft_states_by_request={},
        prepared_batch=None,
        num_tokens_after_padding=physical_tokens,
    )

    model = object.__new__(LoopInklingForConditionalGeneration)
    actual = model._pop_batch_state(step)
    assert (actual is frame) is reuse
    if not reuse:
        row_tokens = ([0, 1, 2], [3, 4])
        expected = [token for row in rows for token in row_tokens[row]]
        expected += [0] * (physical_tokens - len(expected))
        assert actual.prelude.flatten().tolist() == expected
        assert actual.stack[0].flatten().tolist() == expected
