"""Eager ARLoop state for Ascend MRv2, imported only on NPU."""

from typing import Any

from vllm_ascend.worker.v2.model_states.default import AscendModelState


class LoopARLoopAscendModelState(AscendModelState):
    """Keep Ascend's attention metadata, including its host sequence lengths."""

    def initialize_kv_cache(self, *args: Any, **kwargs: Any) -> None:
        super().initialize_kv_cache(*args, **kwargs)
        clear_scratch = getattr(self.model, "clear_scratch_buffers", None)
        if callable(clear_scratch):
            clear_scratch()
