"""Run the RLT loop model runner on the vllm-ascend NPU worker."""

from copy import copy

from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker

from vllm_rlt.worker.model_runner import LoopModelRunner


class LoopNPUModelRunner(LoopModelRunner, NPUModelRunner):
    """Combine Ascend attention preparation with RLT loop execution."""


class _NPUStructuredOutputsWorker:
    """Keep the unsupported structured-output path out of NPU initialization."""

    def __init__(self, *args, **kwargs):
        del args, kwargs

    def apply_grammar_bitmask(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("structured outputs are not supported by the RLT NPU worker")


class LoopNPUWorker(NPUWorker):
    """Ascend worker facade that keeps the RLT model runner contract."""

    def _make_model_runner(self):
        parallel = self.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")

        worker_config = copy(self.vllm_config)
        graph_config = copy(worker_config.compilation_config)
        graph_mode = graph_config.cudagraph_mode
        graph_config.cudagraph_mode = CUDAGraphMode.NONE
        worker_config.compilation_config = graph_config
        self.vllm_config = worker_config
        self.compilation_config = graph_config
        import vllm.v1.worker.gpu.model_runner as gpu_model_runner
        from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

        gpu_model_runner.StructuredOutputsWorker = _NPUStructuredOutputsWorker
        gpu_model_runner.InputBatch = AscendInputBatch
        gpu_model_runner.InputBuffers = AscendInputBuffers
        import vllm_rlt.worker.model_runner as loop_model_runner

        loop_model_runner.InputBatch = AscendInputBatch
        with set_current_vllm_config(worker_config):
            return LoopNPUModelRunner(worker_config, self.device, graph_mode)
