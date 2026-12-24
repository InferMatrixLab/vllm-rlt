"""Keep native KV polling active between isolated transfer commands."""

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_rlt.core.output import LoopSchedulerOutput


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

        # Only these fields may differ from an empty step. In particular, a
        # control step bypasses request updates, block copies and slot release.
        empty = LoopSchedulerOutput.make_empty()
        empty.kv_connector_metadata = scheduler_output.kv_connector_metadata
        empty.has_pending_kv_transfers = scheduler_output.has_pending_kv_transfers
        empty.iteration_details = scheduler_output.iteration_details
        if scheduler_output != empty:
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
