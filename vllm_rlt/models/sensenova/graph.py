"""CUDA Graph inputs for SenseNova staged execution."""

from vllm_rlt.worker.cuda_graph import LoopGraphCapture


class SenseNovaGraphCapture(LoopGraphCapture):
    supports_piecewise = False

    def capture_positions(self, runner, requests, tokens):
        return runner.model_state.prepare_dummy_inputs(requests, tokens).get(
            "positions", runner.input_buffers.positions[:tokens]
        )
