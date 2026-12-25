"""Use the upstream worker lifecycle with the loop model runner."""

from typing import Any

from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.model_runner import LoopModelRunner, create_loop_model_runner


class LoopWorker(Worker):
    def _make_model_runner(self):
        return create_loop_model_runner(self, LoopModelRunner, allow_dp=True)

    def execute_dp_dummy_batch(self, op_value: str) -> Any:
        return self.model_runner.execute_dp_dummy_batch(
            LoopOp(op_value), run_dummy=super().execute_dummy_batch
        )
