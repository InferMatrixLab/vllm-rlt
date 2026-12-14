"""Ascend NPU model runner integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_rlt.worker.model_runner import LoopModelRunner
from vllm_rlt.worker.npu_graph import LoopAscendGraphManager, _torch_npu

if TYPE_CHECKING:
    from vllm_rlt.config import LoopRuntimeConfig


class LoopNPUModelRunner(LoopModelRunner, NPUModelRunner):
    """Execute loop operations on Ascend NPUs through vLLM-Ascend's MRv2 runner."""

    update_stream: Any

    def _use_early_uva_release(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        del vllm_config, options
        return False

    def _make_device_event(self) -> Any:
        return _torch_npu().Event(blocking=True)

    def _empty_device_cache(self) -> None:
        _torch_npu().empty_cache()

    def _free_device_memory(self) -> int:
        npu = _torch_npu()
        if hasattr(npu, "mem_get_info"):
            return int(npu.mem_get_info(self.device)[0])
        return super()._free_device_memory()

    def _make_loop_graph_manager(
        self, vllm_config: VllmConfig, graph_mode: CUDAGraphMode | None
    ) -> LoopAscendGraphManager | None:
        if graph_mode is None or graph_mode.decode_mode() is not CUDAGraphMode.FULL:
            return None
        if self.update_stream is None:
            self.update_stream = _torch_npu().Stream()
        if vllm_config.model_config.hf_text_config.model_type == "arloop":
            from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager

            return ARLoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
        return LoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
