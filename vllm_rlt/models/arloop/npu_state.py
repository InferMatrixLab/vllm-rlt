"""Eager ARLoop state for Ascend MRv2, imported only on NPU."""

from typing import Any

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.config import LoopRuntimeConfig

logger = init_logger("vllm.rlt.arloop")


class LoopARLoopAscendModelState(AscendModelState):
    """Keep Ascend's attention metadata, including its host sequence lengths."""

    _kv_layout_logged = False

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, *args: Any, **kwargs: Any
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        clear_scratch = getattr(self.model, "clear_scratch_buffers", None)
        if callable(clear_scratch):
            clear_scratch()

        if self._kv_layout_logged:
            return
        options = LoopRuntimeConfig.from_additional_config(self.vllm_config.additional_config)
        if not options.trace_steps:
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
