"""Ascend NPU model runner integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import copy
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config
from vllm_rlt.worker.model_runner import LoopModelRunner
from vllm_rlt.worker.npu_graph import LoopAscendGraphManager, _torch_npu

if TYPE_CHECKING:
    from vllm_rlt.config import LoopRuntimeConfig


@contextmanager
def _inference_views(allocation_context: Any) -> Iterator[None]:
    # Restrict inference tensors to the native cache allocator. Normal views
    # retain their old storage via _base even after a later Tensor.set_().
    with allocation_context or nullcontext(), torch.inference_mode():
        yield


class LoopNPUModelRunner(LoopModelRunner, NPUModelRunner):
    """Execute loop operations on Ascend NPUs through vLLM-Ascend's MRv2 runner."""

    update_stream: Any

    def initialize_kv_cache(self, *args: Any, **kwargs: Any) -> None:
        if getattr(self.model_state, "rlt_inference_kv_views", False):
            # Ascend MRv2 passes its pool context as a keyword. Also accept
            # the positional form of the two-argument Ascend entry point.
            if len(args) == 2 and not isinstance(args[1], bool):
                args = args[0], _inference_views(args[1])
            else:
                key = "kv_cache_allocation_context"
                kwargs[key] = _inference_views(kwargs.get(key))
        super().initialize_kv_cache(*args, **kwargs)

    def _use_coda_tail_moe(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        del vllm_config, options
        return False

    def _use_early_uva_release(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        del vllm_config, options
        return False

    def _make_device_event(self) -> Any:
        return _torch_npu().Event(blocking=True)

    def _empty_device_cache(self) -> None:
        _torch_npu().empty_cache()

    def _free_device_memory(self) -> int:
        npu = _torch_npu()
        if hasattr(npu, "mem_get_info"):
            return int(npu.mem_get_info(self.device)[0])
        return super()._free_device_memory()

    def _make_loop_graph_manager(
        self, vllm_config: VllmConfig, graph_mode: CUDAGraphMode | None
    ) -> LoopAscendGraphManager | None:
        if graph_mode is None or graph_mode.decode_mode() is not CUDAGraphMode.FULL:
            return None
        model = getattr(vllm_config, "model_config", None)
        if is_glm_loop_text_config(getattr(model, "hf_text_config", None)):
            # MRv2 dispatch reads self.compilation_config and must stay NONE.
            # GLM and its SFA indexer read vllm_config during load and KV init.
            # Share the layer registries, but give them the real capture mode.
            self.compilation_config = copy(vllm_config.compilation_config)
            vllm_config.compilation_config.cudagraph_mode = graph_mode
        if self.update_stream is None:
            self.update_stream = _torch_npu().Stream()
        if vllm_config.model_config.hf_text_config.model_type == "arloop":
            from vllm_rlt.models.arloop.npu_graph import ARLoopAscendGraphManager

            return ARLoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
        return LoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
