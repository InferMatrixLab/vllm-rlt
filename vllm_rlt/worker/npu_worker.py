"""Ascend NPU worker lifecycle integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from copy import copy

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.worker import NPUWorker

from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner


class LoopNPUWorker(NPUWorker):
    """Ascend worker lifecycle paired with :class:`LoopNPUModelRunner`."""

    vllm_config: VllmConfig

    def _make_model_runner(self):
        parallel = self.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")

        if self.vllm_config.is_mm_encoder_only:
            return super()._make_model_runner()

        worker_config = copy(self.vllm_config)
        graph_config = copy(worker_config.compilation_config)
        graph_mode = graph_config.cudagraph_mode
        graph_config.cudagraph_mode = CUDAGraphMode.NONE
        worker_config.compilation_config = graph_config
        self.vllm_config = worker_config
        self.compilation_config = graph_config
        with set_current_vllm_config(worker_config):
            model_runner = LoopNPUModelRunner(worker_config, self.device, graph_mode)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            from vllm_ascend.worker.worker import initialize_static_kernel_runtime

            initialize_static_kernel_runtime(worker_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner
