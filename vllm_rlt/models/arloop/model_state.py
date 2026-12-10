"""ARLoop MRv2 model state, packed loop state, and FULL-decode CUDA Graph capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode
from vllm.utils.math_utils import round_up
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_rlt.worker.loop_execution import LoopStateStore, loop_execution

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(slots=True)
class _ARLoopState:
    slots: torch.Tensor  # [token_count, W, D]
    ve: torch.Tensor  # [token_count, kv_dim]


@dataclass(slots=True)
class _ARLoopBatchState:
    """Packed batch state kept across depths while a PreparedBatch stays live."""

    slots: torch.Tensor  # [padded_tokens, W, D]
    ve: torch.Tensor  # [padded_tokens, kv_dim]
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore

    def unpack(self) -> None:
        offset = 0
        for span in self.spans:
            end = offset + span.token_count
            self.states_by_request.setdefault(span.request_id, {})[span.token_start] = _ARLoopState(
                self.slots[offset:end].clone(),
                self.ve[offset:end].clone(),
            )
            offset = end


class _PassthroughGraphMetadata:
    """Pass live attention metadata when PIECEWISE capture is not used."""

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None:
        return metadata


def _configure_fa3_cudagraph_builders(
    attn_groups: list[list[AttentionGroup]],
    max_batch_size: int,
) -> list[tuple[list[str], Any]]:
    """Enable FA3 persistent scheduler_metadata buffers for RLT FULL graphs."""
    configured: list[tuple[list[str], Any]] = []
    for groups in attn_groups:
        for group in groups_with_metadata_builders(groups):
            builder: Any = group.get_metadata_builder()
            if getattr(builder, "aot_schedule", False) and hasattr(builder, "use_full_cuda_graph"):
                if (
                    not builder.use_full_cuda_graph
                    or getattr(builder, "scheduler_metadata", None) is None
                    or getattr(builder, "max_cudagraph_size", 0) < max_batch_size
                ):
                    builder.use_full_cuda_graph = True
                    builder.max_cudagraph_size = max_batch_size
                    size = 1 + round_up(max_batch_size, 4) * 4
                    builder.scheduler_metadata = torch.zeros(
                        size, dtype=torch.int32, device=builder.device
                    )
                    builder.max_num_splits = (
                        builder.attention_config.flash_attn_max_num_splits_for_cuda_graph
                    )
                configured.append((group.layer_names, builder))
    return configured


class _ARLoopGraphCapture:
    """Supply FULL-decode loop graph capture capabilities for ARLoop."""

    supports_piecewise = False

    def __init__(self, runner: LoopModelRunner) -> None:
        self._runner = runner

    def persistent_metadata_storage(self) -> set[int]:
        storage: set[int] = set()
        for groups in self._runner.attn_groups:
            for group in groups_with_metadata_builders(groups):
                builder = group.get_metadata_builder()
                sched = getattr(builder, "scheduler_metadata", None)
                if isinstance(sched, torch.Tensor):
                    storage.add(sched.untyped_storage().data_ptr())
        return storage

    @staticmethod
    def piecewise_metadata(
        metadata: dict[str, Any], max_reqs: int, persistent_storage: set[int]
    ) -> _PassthroughGraphMetadata:
        return _PassthroughGraphMetadata()

    def core_graph(self, tokens: int) -> None:
        return None

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return False


class LoopARLoopModelState(DefaultModelState):
    """Enable FULL-decode loop CUDA Graphs and PreparedBatch metadata reuse."""

    _fa3_builders: list[tuple[list[str], Any]] | None = None
    _fa3_capture_sched_lens: dict[tuple[int, int], int] | None = None
    _cached_prepared_mode: tuple[int, CUDAGraphMode] | None = None

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self._fa3_builders = None
        self._fa3_capture_sched_lens = None
        self._cached_prepared_mode = None
        clear_scratch = getattr(self.model, "clear_scratch_buffers", None)
        if callable(clear_scratch):
            clear_scratch()

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> _ARLoopGraphCapture:
        graphs = runner._loop_cudagraph_manager
        max_batch = max(
            self.vllm_config.scheduler_config.max_num_seqs,
            max(graphs.decode_sizes) if graphs is not None and graphs.decode_sizes else 0,
        )
        self._fa3_builders = _configure_fa3_cudagraph_builders(runner.attn_groups, max_batch)
        self._fa3_capture_sched_lens = {}
        self._cached_prepared_mode = None
        return _ARLoopGraphCapture(runner)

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
        step = loop_execution.get()
        prepared = step.prepared_batch if step is not None else None
        if step is not None:
            if step.cudagraph_mode_override is not None:
                cudagraph_mode = step.cudagraph_mode_override
            elif (
                not for_capture
                and step.cudagraph_manager is not None
                and step.cudagraph_manager.mode_for(step) is CUDAGraphMode.FULL
                and input_batch.num_tokens_after_padding in step.cudagraph_manager.full_decode_sizes
            ):
                cudagraph_mode = CUDAGraphMode.FULL
        eligible = (
            prepared is not None
            and prepared.input_batch is input_batch
            and prepared.attn_inputs is not None
            and prepared.attn_inputs[0] is block_tables
            and prepared.attn_inputs[1] is slot_mappings
            and not for_capture
            and not ubatch_idx
            and model_specific_attn_metadata is None
        )
        if (
            eligible
            and prepared is not None
            and prepared.attn_metadata is not None
            and self._cached_prepared_mode == (id(prepared), cudagraph_mode)
        ):
            return prepared.attn_metadata
        if prepared is not None:
            prepared.attn_metadata = None
            prepared.graph_cache = None
        self._cached_prepared_mode = None

        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if (
            (for_capture or cudagraph_mode is CUDAGraphMode.FULL)
            and self._fa3_builders
            and self._fa3_capture_sched_lens is not None
            and isinstance(metadata, dict)
        ):
            # FA3's _store_scheduler_metadata writes live entries into the persistent
            # buffer[:n] and zeros buffer[n:]. Match the captured slice length so
            # FULL CUDA Graph replay uses the persistent buffer without eager fallback.
            tokens = input_batch.num_tokens_after_padding
            seen: set[int] = set()
            for builder_idx, (layer_names, builder) in enumerate(self._fa3_builders):
                buf = getattr(builder, "scheduler_metadata", None)
                if not isinstance(buf, torch.Tensor):
                    continue
                for name in layer_names:
                    meta = metadata.get(name)
                    if meta is None or id(meta) in seen:
                        continue
                    sched = getattr(meta, "scheduler_metadata", None)
                    if not isinstance(sched, torch.Tensor):
                        continue
                    seen.add(id(meta))
                    key = (builder_idx, tokens)
                    if for_capture:
                        self._fa3_capture_sched_lens[key] = sched.shape[0]
                    else:
                        captured_n = self._fa3_capture_sched_lens.get(key)
                        if captured_n is not None and sched.shape[0] <= captured_n:
                            meta.scheduler_metadata = buf[:captured_n]
        if eligible and isinstance(metadata, dict):
            assert prepared is not None
            prepared.attn_metadata = metadata
            self._cached_prepared_mode = (id(prepared), cudagraph_mode)
        return metadata
