"""ARLoop cross-depth tensor routing and request-state handoff."""

from dataclasses import replace

import pytest
import torch

from tests.plugin.test_arloop import _arloop_model, _run_span, _set_active_slices
from tests.reference.arloop import dense_arloop_reference
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.arloop.attnres import attnres_route_torch
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


def test_packed_attnres_masks_inactive_values_and_scores():
    gen = torch.Generator().manual_seed(7)
    slots = torch.randn((4, 4, 32), generator=gen)
    queries, norms = torch.randn((2, 4, 32), generator=gen)
    output_norm = torch.randn((32,), generator=gen)
    counts = [3, 1, 2, 1]
    active = torch.arange(4)[None, :] < torch.tensor(counts)[:, None]
    active[:, -1] = True
    slots[~active] = torch.nan
    expected = torch.cat(
        [
            attnres_route_torch(
                slots[i : i + 1], queries[i], norms[i], n, 1e-5, output_norm_weight=output_norm
            )
            for i, n in enumerate(counts)
        ]
    )
    actual = attnres_route_torch(
        slots, queries, norms, 3, 1e-5, output_norm_weight=output_norm, inactive_mask=~active
    )
    torch.testing.assert_close(actual, expected)


class _ReferenceKV:
    """Run the selected reference GQA for each row after a single shared projection."""

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.layers = []

    def ready(self, groups):
        return groups == ["test"]

    def route(self, depths):
        self.calls.append(depths.tolist())
        spans = loop_execution.get().ordered_spans

        def attend(layer, q, k, v):
            self.layers.append(layer)
            outputs = []
            for row, (span, depth) in enumerate(zip(spans, self.calls[-1], strict=True)):
                attn = self.model.transformer["h"][layer].attn.pass_attns[depth]
                attn.active_slices = [(span.request_id, span.token_start, 1)]
                outputs.append(attn(q[row : row + 1], k[row : row + 1], v[row : row + 1]))
            return torch.cat(outputs)

        return attend


@pytest.mark.parametrize("layers,window", [(4, 1), (5, 3), (18, 3), (24, 3)])
@torch.inference_mode()
def test_arloop_packed_single_traversal_and_state_handoff(monkeypatch, layers, window):
    model, weights = _arloop_model(
        monkeypatch,
        physical_layers=layers,
        attnres_block_size=layers if layers % 2 == 0 else 4,
        sw_blocks=window,
        embedding_scale=0.8,
    )
    from vllm_rlt.models.arloop import npu_kv
    from vllm_rlt.models.arloop.packed import ARLoopPackedDecode

    assert not model.can_pack_decode(["test"])
    monkeypatch.setattr(npu_kv, "AscendPackedKV", _ReferenceKV)
    packed = model.packed_decode = ARLoopPackedDecode(model)
    assert model.can_pack_decode(["test"]) and not model.can_pack_decode([])

    states = {}
    tokens = {
        "a": torch.tensor([1, 2, 3, 4]),
        "b": torch.tensor([5, 6]),
        "c": torch.tensor([7, 8, 9]),
        "d": torch.tensor([10, 11, 12, 13, 14]),
    }
    expected = {}
    for req, seq in tokens.items():
        _run_span(model, states, req, req, seq[:-1], 0, prefill=True)
        expected[req] = dense_arloop_reference(model.config, weights, seq)

    class Graphs:
        outputs = None

        def can_replay_packed(self, step, size):
            return size == 4

        def run_packed(self, step, *args):
            self.outputs = packed.compute(*args)
            return self.outputs

    graphs = Graphs()

    def run(rows, prepared=None):
        spans = tuple(
            LoopSpan(req, len(tokens[req]) - 1, 1, d, last_core=d == 2, sample=d == 2)
            for req, d in rows
        )
        mixed = len({s.depth for s in spans}) > 1
        # Deliberately use a different scheduler order from the physical rows.
        step = LoopExecution(LoopOp.CORE, spans[::-1], states, {}, graphs if mixed else None)
        step.ordered_spans = spans
        step.prepared_batch = prepared
        step.packed_core = mixed
        ids = None
        if any(span.depth == 0 for span in spans):
            ids = torch.tensor([tokens[r][-1].item() if d == 0 else -1 for r, d in rows])
        _set_active_slices(model, [(s.request_id, s.token_start, 1) for s in spans])
        context = loop_execution.set(step)
        try:
            hidden = model(ids, torch.tensor([s.token_start for s in spans]))
        finally:
            loop_execution.reset(context)
        if mixed and graphs.outputs is not None:
            for buffer in graphs.outputs:
                buffer.fill_(torch.nan)
            graphs.outputs = None
        for row, (req, depth) in enumerate(rows):
            if depth == 2:
                ref_hidden, ref_logits = expected[req]
                torch.testing.assert_close(hidden[row], ref_hidden[-1], rtol=2e-4, atol=2e-5)
                logits = torch.nn.functional.linear(hidden[row], model.lm_head.weight)
                torch.testing.assert_close(logits, ref_logits[-1], rtol=5e-4, atol=5e-5)
                assert not states[req]

    run([("d", 0)])
    run([("b", 0), ("d", 1)])  # No terminal rows in this packed batch.
    run([("b", 1)])
    prepared = PreparedBatch((), None, None)
    run([("a", 0)], prepared)
    assert prepared.packed_state is not None
    visits = []
    for block in model.transformer["h"]:
        block.attn.qkv_proj.register_forward_pre_hook(
            lambda module, args: visits.append(args[0].shape[0])
        )

    run([("d", 2), ("c", 0), ("a", 1), ("b", 2)], prepared)
    assert prepared.packed_state is None
    assert list(states["c"]) == [2] and list(states["a"]) == [3]
    run([("c", 1), ("a", 2)])
    assert visits == [4] * layers + [2] * layers
    assert packed.kv.calls == [[0, 1], [2, 0, 1, 2], [1, 2]]
    assert packed.kv.layers == list(range(layers)) * 3
    run([("c", 2)])
    assert all(not state for state in states.values())


def test_arloop_packed_rejects_invalid_rows_before_consuming_state(monkeypatch):
    model, _ = _arloop_model(monkeypatch)
    from vllm_rlt.models.arloop import npu_kv
    from vllm_rlt.models.arloop.packed import ARLoopPackedDecode

    monkeypatch.setattr(npu_kv, "AscendPackedKV", _ReferenceKV)
    packed = ARLoopPackedDecode(model)
    saved = object()
    states = {"a": {5: saved}}
    first, other = LoopSpan("a", 5, 1, 1), LoopSpan("b", 2, 1, 0)
    for bad in (
        replace(other, request_id="a"),
        replace(other, prefill=True),
        replace(other, token_count=2),
        replace(other, depth=3),
        replace(other, block_start=2),
        replace(other, exit_threshold=0.8),
        replace(other, input_token=4),
    ):
        step = LoopExecution(LoopOp.CORE, (first, bad), states, {})
        step.ordered_spans = step.spans
        with pytest.raises(ValueError, match="one unpadded token"):
            packed.run(step, torch.tensor([0, 7]), torch.tensor([5, 2]))
        assert states == {"a": {5: saved}}
