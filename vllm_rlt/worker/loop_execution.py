"""Device state kept by the loop runner between operation boundaries."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import torch
    from numpy.typing import NDArray
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.models.inkling2.compact_core import CompactCoreGroup
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, PrefillPlan, _PreparedGraphCache

from vllm_rlt.core.loop_types import LoopOp, LoopSpan

InputRowKey: TypeAlias = tuple[str, int, int, int, bool]
"""Request ID, request slot, absolute token start, token count, and prefill flag."""

LoopStateStore: TypeAlias = dict[str, dict[int, object]]
"""Model-specific values keyed by request ID and absolute token start."""


class PackedLoopState(Protocol):
    def unpack(self) -> None: ...


_ModelInputsT = TypeVar("_ModelInputsT", bound=dict[str, Any])


@dataclass(frozen=True, slots=True, eq=False)
class CoreReplayFrame:
    """Immutable layout and borrowed MRv2 views, owned by one PreparedBatch."""

    row_keys: tuple[InputRowKey, ...]
    width: int
    input_batch: InputBatch
    attn_metadata: dict[str, object]
    slot_mapping: dict[str, torch.Tensor]
    model_positions: torch.Tensor | None = None


@dataclass(slots=True)
class DPFullStepState:
    """Prepared attention and extra inputs bridged to `LoopDPCudaGraphProxy.run_fullgraph`."""

    input_batch: InputBatch
    attn_metadata: dict[str, Any]
    slot_mappings: torch.Tensor
    extra_inputs: dict[str, Any] | None = None


@dataclass(slots=True)
class PreparedBatch:
    # All views borrow MRv2's most recently prepared input and backend buffers.
    row_keys: tuple[InputRowKey, ...]
    descriptor: BatchExecutionDescriptor
    input_batch: InputBatch
    attn_inputs: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None
    attn_metadata: dict[str, Any] | None = None
    graph_cache: _PreparedGraphCache | None = None
    packed_state: PackedLoopState | None = None
    decode_slots_prepared: bool = False
    keep_model_state: bool = True
    replay_frame: CoreReplayFrame | None = None
    bound_prefill_plan: PrefillPlan | None = None
    model_positions: torch.Tensor | None = None

    def unpack_state(self) -> None:
        if self.packed_state is not None:
            self.packed_state.unpack()
            self.packed_state = None


def finalize_loop_model_inputs(
    step: LoopExecution | None,
    model_inputs: _ModelInputsT,
) -> _ModelInputsT:
    """Attach DP FULL extra inputs if state exists and release early UVA staging."""
    if step is None:
        return model_inputs
    if step.dp_full_state is not None:
        step.dp_full_state.extra_inputs = model_inputs
    if step.release_uva_inputs is not None:
        step.release_uva_inputs()
        step.release_uva_inputs = None
    return model_inputs


def prepare_cached_attn_metadata(
    step: LoopExecution | None,
    input_batch: InputBatch,
    cudagraph_mode: CUDAGraphMode,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    *,
    attn_groups: list[list[AttentionGroup]] | None = None,
    kv_cache_config: KVCacheConfig | None = None,
    for_capture: bool,
    ubatch_idx: int,
    model_specific_attn_metadata: object | None,
    build: Callable[[CUDAGraphMode], dict[str, Any]],
) -> dict[str, Any]:
    """Reuse prepared attention metadata when MRv2's inputs and mode match."""
    if step is not None and step.is_dp_dummy:
        step.apply_dp_graph_mode(cudagraph_mode, input_batch.num_tokens_after_padding)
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
    if step is not None and step.prefill_capacity is not None:
        from vllm.config.compilation import CUDAGraphMode

        manager = step.cudagraph_manager
        if (
            not eligible
            or prepared is None
            or cudagraph_mode is not CUDAGraphMode.FULL
            or manager is None
            or attn_groups is None
            or kv_cache_config is None
        ):
            raise SystemExit("Incompatible FULL prefill inputs")
        plan = manager.prefill_plans.get(step.prefill_capacity)
        if plan is None:
            raise SystemExit("Missing FULL prefill plan")
        if prepared.bound_prefill_plan is not plan or prepared.attn_metadata is None:
            prepared.graph_cache = None
            prepared.attn_metadata = plan.bind(
                input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
            )
            prepared.bound_prefill_plan = plan
        return prepared.attn_metadata
    if eligible and prepared is not None and prepared.attn_metadata is not None:
        metadata = prepared.attn_metadata
    else:
        if prepared is not None:
            prepared.bound_prefill_plan = None
            prepared.attn_metadata = None
            prepared.graph_cache = None
        metadata = build(cudagraph_mode)
        if eligible:
            assert prepared is not None
            prepared.attn_metadata = metadata
    # Upstream MRv2 passes `for_capture=dummy_run` (`True`) during runtime DP
    # dummy steps, which still execute via `LoopDPCudaGraphProxy.run_fullgraph`.
    if step is not None and step.dp_full_capture and (not for_capture or step.is_dp_dummy):
        from vllm.config.compilation import CUDAGraphMode

        if cudagraph_mode is CUDAGraphMode.FULL:
            step.dp_full_state = DPFullStepState(input_batch, metadata, slot_mappings)
    return metadata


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
    prefill_capacity: BatchExecutionDescriptor | None = field(init=False, default=None)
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
    sensenova_grouped_core: tuple[list[tuple[int, slice]], dict[str, torch.Tensor]] | None = field(
        init=False, default=None
    )
    decode_slot_capacity: int = field(init=False, default=0)
    # Span order follows the physical InputBatch layout.
    ordered_spans: tuple[LoopSpan, ...] = field(init=False, default=())
    exit_depths: dict[str, int] = field(init=False, default_factory=dict)
    uncommitted_row_ids: torch.Tensor | None = field(init=False, default=None)
    async_adaptive_gate: bool = field(init=False, default=False)
    terminal_mask_gpu: torch.Tensor | None = field(init=False, default=None)
    is_dp_dummy: bool = field(init=False, default=False)
    dp_full_capture: bool = field(init=False, default=False)
    dp_full_state: DPFullStepState | None = field(init=False, default=None)

    def apply_dp_graph_mode(self, mode: CUDAGraphMode, padded_tokens: int) -> None:
        """Apply the DP-synchronized graph mode and padded width to this loop step."""
        from vllm.config.compilation import CUDAGraphMode

        self.cudagraph_mode_override = mode
        self.is_uniform_decode = mode is CUDAGraphMode.FULL
        self.num_tokens_after_padding = None if mode is CUDAGraphMode.NONE else padded_tokens


loop_execution: ContextVar[LoopExecution | None] = ContextVar("loop_execution", default=None)


class EarlyUvaReleaseMixin:
    """Finalize loop model inputs and release UVA staging once `prepare_inputs()` returns."""

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs: dict[str, torch.Tensor | None] = cast(Any, super()).prepare_inputs(
            input_batch, req_states
        )
        return finalize_loop_model_inputs(loop_execution.get(), model_inputs)


class CachedAttnMetadataMixin:
    """Reuse prepared MRv2 attention metadata across loop ops sharing a PreparedBatch."""

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        parent_prepare_attn = cast(Any, super()).prepare_attn
        return prepare_cached_attn_metadata(
            loop_execution.get(),
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=lambda mode: parent_prepare_attn(
                input_batch,
                mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            ),
        )
