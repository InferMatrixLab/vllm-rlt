"""Ouro's loop graph capture hook and decode attention metadata."""

from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.worker.cuda_graph import FullDecodeGraphCapture
from vllm_rlt.worker.loop_execution import loop_execution

logger = init_logger("vllm_rlt.models.ouro")

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.worker.model_runner import LoopModelRunner


class LoopOuroModelState(DefaultModelState):
    def create_loop_graph_capture(
        self, runner: "LoopModelRunner", *, has_prefill_shapes: bool
    ) -> FullDecodeGraphCapture | None:
        config = self.vllm_config
        if (
            runner.device.type != "cuda"
            or runner.parallel_config.world_size != 1
            or runner.pcp_manager is not None
            or runner.dcp_size != 1
            or runner.ubatch_runner is not None
            or runner.fast_prefill is not None
            or runner.extensible_kv_cache is not None
            or config.kv_transfer_config is not None
            or config.speculative_config is not None
            or config.lora_config is not None
            or self.model_config.enable_sleep_mode
            or self.model_config.rswa_window is not None
            or not all(
                group.backend is TritonAttentionBackend
                and group.kernel_block_size is None
                and not group.kernel_block_stride
                for groups in runner.attn_groups
                for group in groups
            )
        ):
            logger.warning("Ouro runs decode eagerly for this configuration")
            return None
        # These scratch tensors live for the worker's lifetime, so the graph
        # reads them in place instead of restaging them each replay.
        storage: set[int] = set()
        for groups in runner.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                assert isinstance(builder, TritonAttentionMetadataBuilder)
                storage.update(
                    tensor.untyped_storage().data_ptr()
                    for tensor in (
                        builder.softmax_segm_output,
                        builder.softmax_segm_max,
                        builder.softmax_segm_expsum,
                    )
                )
        return FullDecodeGraphCapture(storage)

    def prepare_attn(
        self,
        input_batch: "InputBatch",
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list["AttentionGroup"]],
        kv_cache_config: "KVCacheConfig",
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: "ModelSpecificAttnMetadata | None" = None,
    ) -> dict[str, Any]:
        step = loop_execution.get()
        if step is not None and step.cudagraph_mode_override is CUDAGraphMode.FULL:
            # The native runner is eager, but the CORE graph reads padded metadata.
            cudagraph_mode = CUDAGraphMode.FULL
        return super().prepare_attn(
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
