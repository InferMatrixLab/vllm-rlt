"""Shared CPU fixtures for the Huginn adapter tests."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class ReferenceAttention(nn.Module):
    """Dense causal attention over one sequence, standing in for vLLM ``Attention``."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, *, cache_config, prefix):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size, self.scale = head_size, scale
        self.layer_name = prefix

    def forward(self, query, key, value):
        rows = query.shape[0]
        query, key, value = (
            tensor.view(rows, -1, self.head_size).transpose(0, 1) for tensor in (query, key, value)
        )
        attended = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=True, scale=self.scale
        )
        return attended.transpose(0, 1).reshape(rows, self.num_heads * self.head_size)


@contextmanager
def cpu_vllm(monkeypatch, *, dtype=torch.float32, model_config=None, additional_config=None):
    """Build and run vLLM layers on CPU, with attention replaced by a dense reference."""
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import rotary_embedding

    from vllm_rlt.models import huginn_layers

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(huginn_layers, "Attention", ReferenceAttention)
    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    if model_config is not None:
        vllm_config.model_config = model_config
    if additional_config is not None:
        vllm_config.additional_config = additional_config
    # get_rope shares one module per argument set across the process, and a BF16
    # forward on CPU rewrites its FP32 table. Keep that from leaking between tests.
    rotary_embedding._ROPE_DICT.clear()
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(vllm_config):
            yield vllm_config
    finally:
        torch.set_default_dtype(previous)
        rotary_embedding._ROPE_DICT.clear()


def prepare_for_forward(model):
    """Finish loading as vLLM does. On CPU, linear layers have no forward before this."""
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if isinstance(method, QuantizeMethodBase):
            method.process_weights_after_loading(module)
