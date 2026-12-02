"""Device state kept by the loop runner between operation boundaries."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import torch
    from numpy.typing import NDArray
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.models.inkling2.compact_core import CompactCoreGroup
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager, _PreparedGraphCache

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

    def unpack_state(self) -> None:
        if self.packed_state is not None:
            self.packed_state.unpack()
            self.packed_state = None


@dataclass(slots=True)
class LoopExecution:
    op: LoopOp
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    draft_states_by_request: LoopStateStore
    cudagraph_manager: LoopCudaGraphManager | None = None
    core_end_depth: int | None = field(init=False, default=None)
    fused_token: bool = field(init=False, default=False)
    prepared_batch: PreparedBatch | None = field(init=False, default=None)
    # A fused forward can reuse the graph layout even without reusable input rows.
    graph_cache: _PreparedGraphCache | None = field(init=False, default=None)
    release_uva_inputs: Callable[[], None] | None = field(init=False, default=None)
    num_tokens_after_padding: int | None = field(init=False, default=None)
    cudagraph_mode_override: CUDAGraphMode | None = field(init=False, default=None)
    is_uniform_decode: bool | None = field(init=False, default=None)
    graph_stack: torch.Tensor | None = field(init=False, default=None)
    max_model_len: int | None = field(init=False, default=None)
    coda_tail_moe: bool = field(init=False, default=False)
    merged_core: bool = field(init=False, default=False)
    merged_block_l1: bool = field(init=False, default=False)
    compact_core: bool = field(init=False, default=False)
    packed_core: bool = field(init=False, default=False)
    explicit_positions: bool = field(init=False, default=False)
    # Absolute starts in physical CORE row order. None uses MRv2's request starts.
    core_row_positions: NDArray[np.int32] | None = field(init=False, default=None)
    core_groups: tuple[CompactCoreGroup, ...] = field(init=False, default=())
    packed_core_metadata: tuple = field(init=False, default=())
    # Span order follows the physical InputBatch layout.
    ordered_spans: tuple[LoopSpan, ...] = field(init=False, default=())
    exit_depths: dict[str, int] = field(init=False, default_factory=dict)
    uncommitted_row_ids: torch.Tensor | None = field(init=False, default=None)


loop_execution: ContextVar[LoopExecution | None] = ContextVar("loop_execution", default=None)
