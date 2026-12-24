"""Device state kept by the loop runner between operation boundaries."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import torch
    from numpy.typing import NDArray
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.config import PrefillCapacity
    from vllm_rlt.models.inkling2.compact_core import CompactCoreGroup
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, _PreparedGraphCache
    from vllm_rlt.worker.prefill import CapacityPrefillPlan

from vllm.config.compilation import CUDAGraphMode

from vllm_rlt.core.loop_types import LoopOp, LoopSpan

InputRowKey: TypeAlias = tuple[str, int, int, int, bool]
"""Request ID, request slot, absolute token start, token count, and prefill flag."""

LoopStateStore: TypeAlias = dict[str, dict[int, object]]
"""Model-specific values keyed by request ID and absolute token start."""


class PackedLoopState(Protocol):
    def unpack(self) -> None: ...


@dataclass(slots=True)
class PreparedBatch:
    # All views borrow MRv2's most recently prepared input and backend buffers.
    row_keys: tuple[InputRowKey, ...]
    descriptor: BatchExecutionDescriptor
    input_batch: InputBatch
    attn_inputs: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None
    attn_metadata: dict[str, object] | None = None
    graph_cache: _PreparedGraphCache | None = None
    packed_state: PackedLoopState | None = None
    decode_slots_prepared: bool = False
    keep_model_state: bool = True
    bound_prefill_plan: CapacityPrefillPlan | None = None

    def unpack_state(self) -> None:
        if self.packed_state is not None:
            self.packed_state.unpack()
            self.packed_state = None


def prepare_cached_attn_metadata(
    step: LoopExecution | None,
    input_batch: InputBatch,
    cudagraph_mode: CUDAGraphMode,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    *,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    for_capture: bool,
    ubatch_idx: int,
    model_specific_attn_metadata: object | None,
    build: Callable[[CUDAGraphMode], dict[str, Any]],
) -> dict[str, Any]:
    """Reuse prepared attention metadata when MRv2's inputs and mode match."""
    prepared = step.prepared_batch if step is not None else None
    if step is not None and step.cudagraph_mode_override is not None:
        # MRv2 passes its original descriptor's mode. FULL metadata must
        # use the padding chosen for this loop op, even with fresh inputs.
        cudagraph_mode = step.cudagraph_mode_override
    eligible = (
        prepared is not None
        and prepared.input_batch is input_batch
        and prepared.descriptor.cg_mode is cudagraph_mode
        and prepared.attn_inputs is not None
        and prepared.attn_inputs[0] is block_tables
        and prepared.attn_inputs[1] is slot_mappings
        and not for_capture
        and not ubatch_idx
        and model_specific_attn_metadata is None
    )
    plan = None
    if step is not None and step.prefill_capacity is not None:
        manager = step.cudagraph_manager
        if (
            not eligible
            or cudagraph_mode is not CUDAGraphMode.FULL
            or manager is None
            or attn_groups is None
            or kv_cache_config is None
        ):
            raise SystemExit("Incompatible MRv2 capacity-prefill frame")
        plan = manager.prefill_plans.get(step.prefill_capacity)
        if plan is None:
            raise SystemExit(f"Missing prefill plan for {step.prefill_capacity}")
    if not eligible:
        if prepared is not None:
            prepared.bound_prefill_plan = None
            prepared.attn_metadata = None
            prepared.graph_cache = None
        return build(cudagraph_mode)

    assert prepared is not None
    # A plan may build fresh metadata instead of returning its capture dictionary.
    if prepared.attn_metadata is None or prepared.bound_prefill_plan is not plan:
        prepared.graph_cache = None
        prepared.attn_metadata = (
            build(cudagraph_mode)
            if plan is None
            else plan.bind(
                input_batch,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                build=lambda: build(cudagraph_mode),
            )
        )
        prepared.bound_prefill_plan = plan
    return prepared.attn_metadata


@dataclass(slots=True)
class LoopExecution:
    op: LoopOp
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    draft_states_by_request: LoopStateStore
    cudagraph_manager: LoopCudaGraphManager | None = None
    prepared_batch: PreparedBatch | None = field(init=False, default=None)
    release_uva_inputs: Callable[[], None] | None = field(init=False, default=None)
    num_tokens_after_padding: int | None = field(init=False, default=None)
    cudagraph_mode_override: CUDAGraphMode | None = field(init=False, default=None)
    is_uniform_decode: bool | None = field(init=False, default=None)
    prefill_capacity: PrefillCapacity | None = field(init=False, default=None)
    graph_stack: torch.Tensor | None = field(init=False, default=None)
    max_model_len: int | None = field(init=False, default=None)
    coda_tail_moe: bool = field(init=False, default=False)
    merged_core: bool = field(init=False, default=False)
    merged_block_l1: bool = field(init=False, default=False)
    mixed_block_coda: bool = field(init=False, default=False)
    compact_core: bool = field(init=False, default=False)
    packed_core: bool = field(init=False, default=False)
    explicit_positions: bool = field(init=False, default=False)
    # Absolute starts in physical CORE row order. None uses MRv2's request starts.
    core_row_positions: NDArray[np.int32] | None = field(init=False, default=None)
    core_groups: tuple[CompactCoreGroup, ...] = field(init=False, default=())
    packed_core_metadata: tuple = field(init=False, default=())
    decode_slot_capacity: int = field(init=False, default=0)
    # Span order follows the physical InputBatch layout.
    ordered_spans: tuple[LoopSpan, ...] = field(init=False, default=())
    exit_depths: dict[str, int] = field(init=False, default_factory=dict)
    uncommitted_row_ids: torch.Tensor | None = field(init=False, default=None)
    async_adaptive_gate: bool = field(init=False, default=False)
    terminal_mask_gpu: torch.Tensor | None = field(init=False, default=None)


loop_execution: ContextVar[LoopExecution | None] = ContextVar("loop_execution", default=None)
