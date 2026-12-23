"""ARLoop state for Ascend MRv2, imported only on NPU."""

from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.worker.loop_execution import loop_execution

logger = init_logger("vllm.rlt.arloop")


class LoopARLoopAscendModelState(AscendModelState):
    """Keep Ascend's attention metadata, including its host sequence lengths."""

    # Fixed-depth CORE groups can sample only in the final pass.
    rlt_single_terminal_group = True
    _kv_layout_logged = False
    _trace_packed = False

    @property
    def rlt_inference_kv_views(self) -> bool:
        return getattr(self.model, "packed_decode", None) is not None

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, *args: Any, **kwargs: Any
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        clear_scratch = getattr(self.model, "clear_scratch_buffers", None)
        if callable(clear_scratch):
            clear_scratch()

        options = LoopRuntimeConfig.from_additional_config(self.vllm_config.additional_config)
        self._trace_packed = options.trace_steps
        packed = getattr(self.model, "packed_decode", None)
        if packed is not None:
            npu = getattr(torch, "npu", None) if self._trace_packed else None
            allocated = npu.memory_allocated() if npu is not None else 0
            packed.kv.bind(kv_cache_config)
            if npu is not None:
                logger.info(
                    "rlt arloop packed kv bind allocated_delta_bytes=%d",
                    npu.memory_allocated() - allocated,
                )
        if self._kv_layout_logged or not options.trace_steps:
            return
        # Report logical attention layers, not storage addresses or block counts.
        names = {name for group in kv_cache_config.kv_cache_groups for name in group.layer_names}
        if not names:
            return
        config = self.model_config.hf_text_config
        counts = [
            sum(name.endswith(f".pass{depth}") for name in names)
            for depth in range(config.loop_count)
        ]
        logger.info(
            "rlt arloop npu kv physical_layers=%d logical_layers=%d %s",
            config.physical_layers,
            len(names),
            " ".join(f"pass{i}={count}" for i, count in enumerate(counts)),
        )
        self._kv_layout_logged = True

    def create_loop_graph_capture(self, runner: Any, *, has_prefill_shapes: bool) -> bool:
        from vllm_ascend.utils import use_updatable_graph

        config = self.vllm_config
        supported = (
            not has_prefill_shapes
            and runner.device.type == "npu"
            and runner.parallel_config.world_size == 1
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and config.kv_transfer_config is None
            and config.speculative_config is None
            and config.lora_config is None
            and not self.model_config.enable_sleep_mode
            and getattr(self.model_config, "rswa_window", None) is None
            and all(
                use_updatable_graph(group.backend)
                for groups in runner.attn_groups
                for group in groups
            )
        )
        if not supported:
            logger.warning("ARLoop runs decode eagerly on Ascend for this configuration")
        return supported

    def prepare_attn(
        self, input_batch: Any, cudagraph_mode: CUDAGraphMode, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        # The outer MRv2 runner is eager. Only eligible decode steps have a FULL override.
        step = loop_execution.get()
        if step is not None and step.cudagraph_mode_override is CUDAGraphMode.FULL:
            cudagraph_mode = CUDAGraphMode.FULL
        if self._trace_packed and step is not None and step.packed_core:
            logger.info(
                "rlt arloop packed forward depths=%s request_ids=%s",
                [span.depth for span in step.ordered_spans],
                [span.request_id for span in step.ordered_spans],
            )
        return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
