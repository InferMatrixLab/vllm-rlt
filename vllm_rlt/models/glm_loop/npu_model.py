"""RLT stages for the native vLLM-Ascend GLM-5.4 text backbone."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.utils import extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.glm54.loop import interleaved_rope
from vllm_ascend.models.glm54.model import Glm54ForCausalLM, Glm54Model
from vllm_ascend.models.glm54.multimodal import Glm54ForConditionalGeneration

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.glm_loop.config import (
    GlmLoopTopkPlan,
    resolve_boundary_topk_anchors,
    resolve_rlt_glm_loop_layout,
    slot_range_for_op,
)
from vllm_rlt.models.glm_loop.npu_model_state import LoopGlmAscendModelState
from vllm_rlt.models.glm_loop.state import (
    prepared_for_stage,
    restore_stage,
    save_stage,
)
from vllm_rlt.worker.ascend_piecewise import BreakableRegion
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution
from vllm_rlt.worker.npu_graph import AscendStagePlan, LoopAscendGraphManager

if TYPE_CHECKING:
    from vllm_rlt.models.glm_loop.config import GlmLoopGeometry


@dataclass(frozen=True, slots=True)
class _Runtime:
    stages: GlmLoopGeometry
    topk: GlmLoopTopkPlan
    buffers: dict[int, torch.Tensor]
    moe_offsets: tuple[int, ...]


def _check_config(config: Any) -> None:
    mode = getattr(getattr(config, "compilation_config", None), "cudagraph_mode", None)
    if not config.model_config.enforce_eager and mode is not CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("GLM-5.4 on RLT Ascend requires --enforce-eager or FULL_DECODE_ONLY")
    parallel = config.parallel_config
    for name in (
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name) != 1:
            raise ValueError(f"GLM-5.4 on RLT Ascend requires {name}=1")
    for name in ("enable_dbo", "use_ubatching", "enable_eplb"):
        if getattr(parallel, name, False):
            raise ValueError(f"GLM-5.4 on RLT Ascend does not support {name}")
    for name in ("speculative_config", "kv_transfer_config", "lora_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"GLM-5.4 on RLT Ascend does not support {name}")
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-5.4 requires the hybrid KV cache manager")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("GLM-5.4 on RLT Ascend requires --no-enable-prefix-caching")
    if getattr(config.attention_config, "hisparse_config", None) is not None:
        raise ValueError("GLM-5.4 on RLT Ascend does not support HiSparse")
    if get_ascend_config().sparse_kv_offload_config.enabled:
        raise ValueError("GLM-5.4 on RLT Ascend does not support sparse KV offload")


def _moe_offsets(layout: Any, registered: list[str]) -> tuple[int, ...]:
    """Count actual expert calls before each slot, including reused physical experts."""
    indices = [extract_layer_index(name) for name in registered]
    experts = set(indices)
    calls = 0
    offsets = []
    for slot in range(layout.effective_layers):
        offsets.append(calls)
        # Only later cycles reuse an earlier MLP. Native Coda layers are
        # constructed with their expanded slot prefixes, even though those
        # weights are loaded from lower, physical checkpoint indices.
        shared = layout.first_loop_end <= slot < layout.coda_start
        owner = layout.physical_layer(slot) if shared else slot
        if owner in experts:
            if calls >= len(indices) or indices[calls] != owner:
                raise ValueError(f"Unexpected GLM-5.4 MoE call order at slot {slot}")
            calls += 1
    if calls != len(indices):
        raise ValueError("Unexpected extra entries in GLM-5.4 MoE call order")
    return tuple(offsets)


def _window_source(impl: Any, slot: int) -> Any:
    """Resolve Ascend's weak references once, before any stage runs."""
    try:
        return impl._cache_ref()._source_ref().impl
    except (AttributeError, ReferenceError, TypeError) as exc:
        raise ValueError(f"Cannot resolve GLM-5.4 window source for Core slot {slot}") from exc


def _bind_anchors(
    model: Glm54Model, cfg: GlmLoopGeometry, plan: GlmLoopTopkPlan
) -> dict[int, torch.Tensor]:
    impls = model.attention_impls
    capacity = model.vllm_config.scheduler_config.max_num_batched_tokens
    device = torch.device(model.device)
    buffers: dict[int, torch.Tensor] = {}
    storage: set[int] = set()
    for anchor in plan.cycle0_anchors:
        owner = impls[anchor]
        if owner.skip_topk or not owner.has_indexer or not owner.use_index_cache:
            raise ValueError(f"GLM-5.4 anchor {anchor} cannot refresh its shared indices")
        buf = getattr(owner, "topk_indices_buffer", None)
        if (
            not isinstance(buf, torch.Tensor)
            or buf.dtype != torch.int32
            or buf.ndim != 2
            or buf.shape[1] != model.config.index_topk
            or buf.shape[0] < capacity
            or not buf.is_contiguous()
        ):
            raise ValueError(f"Invalid GLM-5.4 Top-K buffer at anchor {anchor}")
        if buf.device.type != device.type or (device.index is not None and buf.device != device):
            raise ValueError(
                f"GLM-5.4 Top-K buffer at anchor {anchor} is on {buf.device}, expected {device}"
            )
        ptr = buf.untyped_storage().data_ptr()
        if ptr in storage:
            raise ValueError(f"GLM-5.4 anchor {anchor} aliases another anchor")
        storage.add(ptr)
        buffers[anchor] = buf

    for slot, anchor in enumerate(plan.cycle0_slot_anchors, cfg.first_cycle_start):
        buf = buffers[anchor]
        first = impls[slot]
        later = impls[slot + cfg.loop_layers]
        # The later implementation delegates to its physical source. Merely
        # checking buffer identity misses swaps within a shared indexer group.
        if (
            first.skip_topk != (slot != anchor)
            or not later.skip_topk
            or later.has_indexer
            or _window_source(later, slot) is not first
        ):
            raise ValueError(f"Invalid GLM-5.4 indexer or window source for Core slot {slot}")
        for impl in (first, later):
            other = getattr(impl, "topk_indices_buffer", None)
            if other is not buf and (
                not isinstance(other, torch.Tensor)
                or other.device != buf.device
                or other.dtype != buf.dtype
                or other.shape != buf.shape
                or other.stride() != buf.stride()
                or other.data_ptr() != buf.data_ptr()
            ):
                raise ValueError(f"Core slot {slot} does not share Top-K anchor {anchor}")
    return buffers


class LoopGlmModel(Glm54Model):
    """Execute one half-open slot range per forward, retaining the native layers."""

    _rlt: _Runtime | None = None

    def validate_rlt_runtime(self) -> None:
        if self._rlt is not None:
            return
        _check_config(self.vllm_config)
        cfg = resolve_rlt_glm_loop_layout(self.config)
        layout = self.loop_layout
        if (
            cfg.cycles != 2
            or layout.start != cfg.first_cycle_start
            or layout.first_loop_end != cfg.first_loop_end
            or layout.coda_start != cfg.first_coda_slot
            or self.end_layer != cfg.effective_layers
            or len(self.attention_impls) != cfg.effective_layers
            or len(self.damp_gates) != cfg.cycles
            or self.aux_hidden_state_layers
        ):
            raise ValueError("Expected a two-cycle GLM-5.4 backbone with one gate per Core")
        pattern = self.config.index_topk_pattern
        plan = resolve_boundary_topk_anchors(cfg, pattern)
        if set(pattern) - {"F", "S"} or "F" in pattern[cfg.first_loop_end : cfg.first_coda_slot]:
            raise ValueError("Invalid GLM-5.4 indexer pattern for shared Core slots")
        self._rlt = _Runtime(
            cfg,
            plan,
            _bind_anchors(self, cfg, plan),
            _moe_offsets(layout, self.compilation_config.static_all_moe_layers),
        )

    def decode_graph_plan(self) -> AscendStagePlan:
        self.validate_rlt_runtime()
        assert self._rlt is not None
        return AscendStagePlan(
            self.hidden_size,
            self._run_region,
            (self._rlt.stages, self._rlt.topk.cycle0_anchors, self._rlt.moe_offsets),
            piecewise=BreakableRegion(
                self._bind_region, self._attention_count, self._compute_region
            ),
        )

    def _attention_count(self, op: LoopOp, depth: int) -> int:
        # Both regular SFA and second-pass window attention use native mla_forward.
        assert self._rlt is not None
        start, end = slot_range_for_op(self._rlt.stages, op, depth)
        return end - start

    def _run_region(
        self,
        op: LoopOp,
        depth: int,
        positions: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Pure stage boundary shared by Eager and capture. No request bookkeeping."""
        with self._bind_region(op, depth, positions, hidden):
            return self._compute_region(op, depth, positions, hidden)

    @contextmanager
    def _bind_region(
        self, op: LoopOp, depth: int, positions: torch.Tensor, hidden: torch.Tensor
    ) -> Iterator[None]:
        """Eager MLA breaks must see this call's MRoPE and stage offsets."""
        runtime = self._rlt
        assert runtime is not None
        start, _ = slot_range_for_op(runtime.stages, op, depth)
        ctx = get_forward_context() if is_forward_context_available() else None
        previous = ctx.moe_layer_index if ctx is not None else 0
        try:
            if ctx is not None and ctx.all_moe_layers is not None:
                ctx.moe_layer_index = runtime.moe_offsets[start]
            if self.rope_frequency is not None:
                dtype = self.vllm_config.model_config.dtype if hidden.ndim == 1 else hidden.dtype
                rope = interleaved_rope(positions, self.rope_frequency, self.rope_axes, dtype)
                for impl in self.attention_impls:
                    impl.position_rope = rope
            yield
        finally:
            if ctx is not None:
                ctx.moe_layer_index = previous
            for impl in self.attention_impls:
                impl.position_rope = None

    def _compute_region(
        self, op: LoopOp, depth: int, positions: torch.Tensor, hidden: torch.Tensor
    ) -> torch.Tensor:
        runtime = self._rlt
        assert runtime is not None
        start, end = slot_range_for_op(runtime.stages, op, depth)
        if op is LoopOp.PRELUDE and hidden.ndim == 1:
            hidden = self.embed_input_ids(hidden)
        pos = positions[0] if positions.ndim == 2 else positions
        # Native decoder layers can mutate the residual stream. Preserve
        # the original inputs for DampGate, which computes its own beta.
        core = op is LoopOp.CORE
        output, residual = self._run_layers(
            pos, hidden.clone() if core else hidden, None, start, end
        )
        if op is LoopOp.CODA:
            output = self.norm(output) if residual is None else self.norm(output, residual)[0]
            residual = None
        output = self._finish_region(output, residual, pos.shape[0])
        return self.damp_gates[depth](hidden, output) if core else output

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is None:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        if intermediate_tensors is not None:
            raise ValueError("GLM-5.4 RLT stages do not accept pipeline intermediates")
        if self._rlt is None:
            self.validate_rlt_runtime()
        runtime = self._rlt
        assert runtime is not None
        spans = step.ordered_spans
        if not spans:
            raise ValueError("GLM-5.4 Ascend requires live ordered spans")
        depth = spans[0].depth if step.op is LoopOp.CORE else 0
        if step.op is LoopOp.CORE and (
            not 0 <= depth < runtime.stages.cycles or any(s.depth != depth for s in spans)
        ):
            raise ValueError("GLM-5.4 CORE requires a valid uniform depth")
        if len(spans) > 1 and len({(s.request_id, s.token_start) for s in spans}) != len(spans):
            raise ValueError("Duplicate GLM-5.4 stage span")
        rows = positions.shape[-1]
        live_rows = sum(span.token_count for span in spans)
        if rows > self.vllm_config.scheduler_config.max_num_batched_tokens or live_rows > rows:
            raise ValueError("GLM-5.4 stage row count exceeds input or Top-K capacity")
        prepared = prepared_for_stage(step)
        if step.op is LoopOp.PRELUDE:
            hidden = input_ids if inputs_embeds is None else inputs_embeds
            if hidden is None:
                raise ValueError("GLM-5.4 Prelude needs token IDs or embeddings")
        elif step.op in (LoopOp.CORE, LoopOp.CODA):
            hidden = _restore(step, prepared, depth, rows, runtime)
        else:
            raise ValueError(f"Unsupported GLM-5.4 stage {step.op}")
        replay = step.cudagraph_mode_override is CUDAGraphMode.FULL
        if replay:
            manager = step.cudagraph_manager
            if not isinstance(manager, LoopAscendGraphManager) or (
                not step.is_uniform_decode and step.prefill_bucket is None
            ):
                raise RuntimeError("Invalid GLM Ascend FULL stage dispatch")
            output = manager.replay_stage(
                step.op,
                depth,
                positions,
                hidden,
                get_forward_context().attn_metadata,
                live_rows=live_rows,
                bucket=step.prefill_bucket,
            )
        elif step.cudagraph_mode_override is CUDAGraphMode.PIECEWISE:
            manager = step.cudagraph_manager
            if (
                not isinstance(manager, LoopAscendGraphManager)
                or step.is_uniform_decode
                or step.prefill_bucket is not None
            ):
                raise RuntimeError("Invalid GLM Ascend PIECEWISE stage dispatch")
            output = manager.replay_piecewise(step.op, depth, positions, hidden, live_rows)
            replay = True
        else:
            output = self._run_region(step.op, depth, positions, hidden)
        if step.op is not LoopOp.CODA:
            anchors = runtime.topk.anchors_for_next_stage(step.op, depth, runtime.stages.cycles)
            # SFA may overwrite live Top-K rows even within a retained batch.
            save_stage(
                step,
                None if anchors else prepared,
                output.unsqueeze(0),
                None,
                runtime.buffers,
                anchors,
                source_stage=(step.op.value, depth),
                from_graph=replay,
            )
        return output


def _restore(
    step: LoopExecution, prepared: PreparedBatch | None, depth: int, rows: int, runtime: _Runtime
) -> torch.Tensor:
    previous = runtime.stages.cycles if step.op is LoopOp.CODA else depth
    source = (LoopOp.CORE.value, previous - 1) if previous else (LoopOp.PRELUDE.value, 0)
    anchors = runtime.topk.anchors_consumed_by_stage(step.op, depth)
    stack, _ = restore_stage(
        step,
        prepared,
        rows,
        runtime.buffers,
        anchors,
        expect_beta=False,
        expected_source_stage=source,
    )
    hidden = stack[0]
    if anchors and is_forward_context_available():
        # CATLASS translation keys use tensor identity. Restoring logical rows
        # in place changes the generation without changing that identity.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            for item in metadata.values():
                translation = getattr(item, "catlass_qsfa_translation", None)
                if translation is not None:
                    translation.slots = None
    return hidden


class LoopGlmForCausalLM(Glm54ForCausalLM):
    model_cls = LoopGlmModel
    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        self.model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmAscendModelState]:
        return LoopGlmAscendModelState


class LoopGlmForConditionalGeneration(Glm54ForConditionalGeneration):
    """Native wrapper constructs the nested LM through the model registry."""

    rlt_loop_ops = True

    def validate_rlt_runtime(self) -> None:
        if not self.multimodal_config.language_model_only:
            raise ValueError("GLM-5.4 on RLT Ascend requires --language-model-only")
        if not isinstance(self.language_model.model, LoopGlmModel):
            raise ValueError("GLM-5.4 nested LM was not registered with the RLT adapter")
        self.language_model.validate_rlt_runtime()

    @classmethod
    def get_model_state_cls(cls) -> type[LoopGlmAscendModelState]:
        return LoopGlmAscendModelState
