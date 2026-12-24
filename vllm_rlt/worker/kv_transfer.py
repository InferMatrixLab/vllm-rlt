"""Keep native KV polling active between isolated transfer commands."""

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_rlt.core.output import can_run_transfer_only


class TransferOnlyKVConnector(KVConnector):
    """A loop pass may invoke MRv2 several times. Inherit its no-op forward hooks.

    Only a control step consumes metadata and takes pending completions. The
    native worker still owns the registered connector and shuts it down.
    """

    def __init__(self, native: KVConnector) -> None:
        self.native = native

    def no_forward(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        if scheduler_output.kv_connector_metadata is None:
            return super().no_forward(scheduler_output)

        if not can_run_transfer_only(scheduler_output):
            raise RuntimeError("KV transfer requires an isolated control step")
        return self.native.no_forward(scheduler_output)

    def next_poll_time(self) -> float | None:
        return self.native.next_poll_time()

    def poll(self) -> None:
        self.native.poll()

    def reset_capture_state(self) -> None:
        self.native.reset_capture_state()

    def set_disabled(self, disabled: bool) -> None:
        self.native.set_disabled(disabled)
