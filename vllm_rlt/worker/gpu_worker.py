"""Use the upstream worker lifecycle with the loop model runner."""

from typing import Any, cast

from vllm.logger import init_logger
from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.model_runner import LoopModelRunner, create_loop_model_runner

logger = init_logger(__name__)


class LoopWorker(Worker):
    def _make_model_runner(self):
        return create_loop_model_runner(self, LoopModelRunner, allow_dp=True)

    def execute_dp_dummy_batch(self, op_value: str) -> Any:
        return cast(LoopModelRunner, self.model_runner).execute_dp_dummy_batch(
            LoopOp(op_value), run_dummy=super().execute_dummy_batch
        )

    def execute_loop_step(self, scheduler_output: LoopSchedulerOutput):
        """Run both native worker hooks, with a single reply from the output rank."""
        phase = "execute_model"
        try:
            result = self.execute_model(scheduler_output)
            if result is not None:
                return result
            phase = "sample_tokens"
            return self.sample_tokens(None)
        except Exception as exc:
            # WorkerProc only forwards Exceptions from the reply rank. A failure
            # on any peer must reach the MP worker monitor, never retry a pass.
            logger.exception(
                "Fused loop step failed on rank %d (op=%s, phase=%s)",
                self.rank,
                scheduler_output.op,
                phase,
            )
            raise SystemExit(f"Fused loop step failed: {exc}") from exc
