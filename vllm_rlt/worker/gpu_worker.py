"""Use the upstream worker lifecycle with the loop model runner."""

from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.worker.model_runner import LoopModelRunner, create_loop_model_runner


class LoopWorker(Worker):
    def _make_model_runner(self):
        return create_loop_model_runner(self, LoopModelRunner)
