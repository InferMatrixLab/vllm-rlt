"""Construct a partial MRv2 runner for tests that replace upstream methods."""


def _make_runner():
    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner.max_num_reqs = 32
    runner._first_op = LoopOp.PRELUDE
    runner._loop_input_builder = LoopInputBuilder()
    return runner
