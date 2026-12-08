"""Ascend NPU model runner integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_rlt.worker.model_runner import LoopModelRunner
from vllm_rlt.worker.npu_graph import LoopAscendGraphManager


def _torch_npu() -> Any:
    return getattr(torch, "npu")


class LoopNPUModelRunner(LoopModelRunner, NPUModelRunner):
    """Execute loop operations on Ascend NPUs through vLLM-Ascend's MRv2 runner."""

    update_stream: Any

    def _make_loop_graph_manager(
        self, vllm_config: VllmConfig, graph_mode: CUDAGraphMode | None
    ) -> LoopAscendGraphManager | None:
        if graph_mode is None or graph_mode.decode_mode() is not CUDAGraphMode.FULL:
            return None
        if self.update_stream is None:
            self.update_stream = _torch_npu().Stream()
        return LoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
