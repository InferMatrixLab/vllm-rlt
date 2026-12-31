"""Small executable stage contract. Uses the installed GLM forward and synthetic layers."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import torch
from vllm.forward_context import override_forward_context

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

POISON = 999999
STAGES = ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CORE, 1), (LoopOp.CODA, 1))


def build(
    adapter: Any,
    *,
    groups=7,
    width=8,
    capacity=32,
    device="cpu",
    dense=1,
    prelude=2,
    sharing=2,
    coda=2,
):
    """Keep several distinct anchor groups while shrinking hidden width and layer count."""
    core = groups * sharing
    start, middle, end = prelude, prelude + core, prelude + core * 2
    pattern = (
        "F" * prelude + ("F" + "S" * (sharing - 1)) * groups + "S" * core + "F" + "S" * (coda - 1)
    )

    def physical(slot):
        return slot if slot < middle else slot - core

    class Gate(torch.nn.Module):
        def __init__(self, observations):
            super().__init__()
            self.observations = observations

        def forward(self, x, candidate):
            self.observations().append(x.clone())
            return torch.lerp(x, candidate, 0.25)

    def attend(live, hidden):
        # Two entries at an overlapping position are independent terms.
        scores = torch.stack([live[:, 0].float() / 10000, hidden[:, 0] / 100], 1)
        hidden.add_(scores.softmax(1)[:, :1])

    class Toy(adapter.LoopGlmModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            # The installed DeepseekV2Model.__call__ reads this even in Eager.
            self.do_not_compile = True
            self.device = device
            self.hidden_size = 4
            self.config = NS(
                model_type="glm_loop_text",
                loop_prelude_layers=prelude,
                loop_layers=core,
                loop_cycles=2,
                loop_coda_layers=coda,
                loop_swa_window=128,
                index_topk=width,
                index_topk_pattern=pattern,
            )
            self.loop_layout = NS(
                start=start,
                first_loop_end=middle,
                coda_start=end,
                physical_layer=physical,
                loop_layers=core,
                effective_layers=len(pattern),
            )
            self.end_layer = len(pattern)
            self.aux_hidden_state_layers = ()
            self.compilation_config = NS(
                # Mirror expand_loop_moe_calls: duplicate Core prefixes only.
                static_all_moe_layers=[
                    f"model.layers.{i}.mlp"
                    for i in (
                        *range(dense, start),
                        *range(max(dense, start), middle),
                        *range(max(dense, start), middle),
                        *range(max(dense, end), self.end_layer),
                    )
                ]
            )
            self.vllm_config = NS(
                model_config=NS(enforce_eager=True, dtype=torch.float32),
                parallel_config=NS(
                    data_parallel_size=1,
                    pipeline_parallel_size=1,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                ),
                scheduler_config=NS(
                    max_num_batched_tokens=capacity, disable_hybrid_kv_cache_manager=False
                ),
                cache_config=NS(enable_prefix_caching=False),
                attention_config=NS(hisparse_config=None),
            )
            self.rope_frequency = torch.tensor([0.5, 0.25, 0.125], device=device)
            self.rope_axes = torch.arange(3, device=device)
            self.attention_impls: list[Any] = []
            for slot, kind in enumerate(pattern):
                if kind == "F":
                    buf = torch.zeros(capacity, width, device=device, dtype=torch.int32)
                impl = NS(
                    layer_name=f"layers.{slot}.attn",
                    position_rope=None,
                    skip_topk=kind == "S",
                    has_indexer=kind == "F",
                    use_index_cache=True,
                    topk_indices_buffer=buf,
                )
                if middle <= slot < end:
                    src = self.attention_impls[physical(slot)]
                    cache = NS(_source_ref=lambda src=src: NS(impl=src), attend=attend)
                    impl._cache_ref = lambda cache=cache: cache
                    impl.topk_indices_buffer = src.topk_indices_buffer
                self.attention_impls.append(impl)
            self.gates: list[torch.Tensor] = []
            self.damp_gates = [Gate(lambda: self.gates) for _ in range(2)]
            self.ranges = []
            self.moe_calls = []
            self.columns = torch.arange(width, device=device, dtype=torch.int32)
            self.fail_at = None

        def embed_input_ids(self, ids):
            return ids.float().unsqueeze(-1).repeat(1, self.hidden_size)

        def _run_layers(self, positions, hidden, residual, first, last):
            from vllm.forward_context import get_forward_context

            ctx = get_forward_context()
            self.ranges.append((first, last))
            for slot in range(first, last):
                impl = self.attention_impls[slot]
                assert impl.position_rope is not None
                if slot == self.fail_at:
                    raise RuntimeError("synthetic layer failure")
                if slot >= dense and ctx.all_moe_layers is not None:
                    self.moe_calls.append(ctx.all_moe_layers[ctx.moe_layer_index])
                    ctx.moe_layer_index += 1
                live = impl.topk_indices_buffer[: len(positions)]
                if pattern[slot] == "F":
                    live.copy_(positions[:, None].int() * 100 + self.columns + slot)
                if middle <= slot < end:
                    impl._cache_ref().attend(live, hidden)
                hidden.add_(impl.position_rope[0].reshape(len(positions), -1)[:, :1] / 16)
            return hidden, torch.full_like(hidden, 0.125)

        @staticmethod
        def _finish_region(h, residual, n):
            return (h if residual is None else h + residual)[:n]

        @staticmethod
        def norm(h, residual=None):
            return h / 2 if residual is None else ((h + residual) / 2, residual)

    return Toy()


def stage(model, op, spans, store, ids, positions, *, prepared=None, context=None):
    step = LoopExecution(op, spans, store, {})
    step.ordered_spans = spans
    step.prepared_batch = prepared
    if context is None:
        context = NS(
            moe_layer_index=0,
            all_moe_layers=model.compilation_config.static_all_moe_layers,
            attn_metadata={},
        )
    token = loop_execution.set(step)
    try:
        with override_forward_context(context):
            return model(ids if op is LoopOp.PRELUDE else None, positions)
    finally:
        loop_execution.reset(token)


@torch.inference_mode()
def compare(adapter, *, device="cpu", groups=7, rows=5, width=8):
    model = build(adapter, device=device, groups=groups, capacity=rows, width=width)
    ids = torch.arange(rows, device=device)
    pos = ids if rows == 1 else torch.stack([ids, ids + 1, ids + 2])
    ctx: Any = NS(
        moe_layer_index=0,
        all_moe_layers=model.compilation_config.static_all_moe_layers,
        attn_metadata={},
    )
    with override_forward_context(ctx):
        reference = model(ids, pos)
    calls, ranges, gates = model.moe_calls, model.ranges, model.gates
    model.moe_calls, model.ranges, model.gates = [], [], []
    # Standalone test has no engine or global AscendConfig.
    config = NS(sparse_kv_offload_config=NS(enabled=False))
    with patch.object(adapter, "get_ascend_config", return_value=config):
        model.validate_rlt_runtime()
    stub: Any = NS()
    prepared = PreparedBatch((), stub, stub)
    store: dict = {}
    for op, depth in STAGES:
        span = LoopSpan("toy", 0, rows, depth)
        output = stage(model, op, (span,), store, ids, pos, prepared=prepared)
        if op is LoopOp.CORE and depth == 0:
            assert len(store["toy"][0].topk) == groups
            for buf in model._rlt.buffers.values():
                buf.fill_(POISON)
        if op is LoopOp.CORE and depth == 1:
            for anchor, buf in model._rlt.buffers.items():
                expected = ids[:, None].int() * 100 + model.columns + anchor
                torch.testing.assert_close(buf, expected, rtol=0, atol=0)
        assert all(i.position_rope is None for i in model.attention_impls)
    assert not store and prepared.packed_state is None
    assert calls == model.moe_calls and ranges == model.ranges and len(model.gates) == 2
    torch.testing.assert_close(gates, model.gates, rtol=0, atol=0)
    torch.testing.assert_close(reference, output, rtol=0, atol=0)
