"""Ascend NPU worker lifecycle integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from vllm.config import VllmConfig
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.worker import NPUWorker

from vllm_rlt.worker.model_runner import create_loop_model_runner
from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner


class LoopNPUWorker(NPUWorker):
    """Ascend worker lifecycle paired with :class:`LoopNPUModelRunner`."""

    vllm_config: VllmConfig

    def _make_model_runner(self):
        if (
            self.parallel_config.data_parallel_size == 1
            and self.parallel_config.pipeline_parallel_size == 1
            and getattr(getattr(self, "vllm_config", None), "is_mm_encoder_only", False)
        ):
            return super()._make_model_runner()

        model_runner = create_loop_model_runner(self, LoopNPUModelRunner)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            from vllm_ascend.worker.worker import initialize_static_kernel_runtime

            initialize_static_kernel_runtime(self.vllm_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner
