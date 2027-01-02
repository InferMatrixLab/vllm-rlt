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


class HistoryAttention(ReferenceAttention):
    """Causal attention with its own KV history per instance and request.

    ``rows`` lists ``(request, first position, count)`` for the next forward in row
    order. A request needs every earlier position in this instance's history.
    """

    rows: list[tuple[str, int, int]] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, query, key, value):
        total = query.shape[0]
        query, key, value = (
            tensor.view(total, -1, self.head_size).transpose(0, 1) for tensor in (query, key, value)
        )
        outputs, row = [], 0
        for request, start, count in HistoryAttention.rows:
            end = row + count
            keys, values = key[:, row:end], value[:, row:end]
            if start:
                old_keys, old_values = self.history[request]
                assert old_keys.shape[1] >= start, (self.layer_name, request, start)
                keys = torch.cat((old_keys[:, :start], keys), dim=1)
                values = torch.cat((old_values[:, :start], values), dim=1)
            self.history[request] = (keys, values)
            visible = torch.arange(start + count) <= torch.arange(start, start + count)[:, None]
            attended = torch.nn.functional.scaled_dot_product_attention(
                query[:, row:end], keys, values, attn_mask=visible, scale=self.scale
            )
            outputs.append(attended.transpose(0, 1).reshape(count, -1))
            row = end
        assert row == total, (row, total)
        return torch.cat(outputs)


def rope_table(head_dim=96, length=4096, base=50_000.0):
    """A checkpoint's ``freqs_cis``: FP32 ``[1, length, 1, head_dim // 2, (cos, sin)]``."""
    inverse = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(length, dtype=torch.float32), inverse)
    return torch.stack((angles.cos(), angles.sin()), dim=-1)[None, :, None]


def raven_checkpoint(*, n_embd=192, n_heads=2, intermediate_size=64, vocab_size=64):
    """A tiny checkpoint with Raven's tensor names and shapes, and random values."""
    generator = torch.Generator().manual_seed(125)

    def normal(*shape):
        return torch.randn(shape, generator=generator) * 0.05

    def scale():
        return 0.8 + 0.4 * torch.rand(n_embd, generator=generator)

    tensors = {
        "transformer.wte.weight": normal(vocab_size, n_embd),
        "transformer.adapter.weight": normal(n_embd, 2 * n_embd),
        "transformer.ln_f.weight": scale(),
        "freqs_cis": rope_table(n_embd // n_heads),
    }
    tensors["lm_head.weight"] = tensors["transformer.wte.weight"]
    for group, count in (("prelude", 2), ("core_block", 4), ("coda", 2)):
        for layer in range(count):
            prefix = f"transformer.{group}.{layer}."
            tensors.update({f"{prefix}norm_{i}.weight": scale() for i in range(1, 5)})
            tensors[f"{prefix}attn.Wqkv.weight"] = normal(3 * n_embd, n_embd)
            tensors[f"{prefix}attn.qk_bias"] = normal(2, 1, n_heads, n_embd // n_heads)
            tensors[f"{prefix}attn.proj.weight"] = normal(n_embd, n_embd)
            tensors[f"{prefix}mlp.fc.weight"] = normal(2 * intermediate_size, n_embd)
            tensors[f"{prefix}mlp.proj.weight"] = normal(n_embd, intermediate_size)
    return tensors


@contextmanager
def cpu_vllm(
    monkeypatch,
    *,
    dtype=torch.float32,
    model_config=None,
    additional_config=None,
    attention=ReferenceAttention,
):
    """Build and run vLLM layers on CPU, with attention replaced by a dense reference."""
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import rotary_embedding

    from vllm_rlt.models.huginn import layers as huginn_layers

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(huginn_layers, "Attention", attention)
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


def huginn_scheduler_config(
    scheduler_config_factory, *, depth=32, additional_config=None, **kwargs
):
    """Fixture config and KV layout for a Huginn setup the runtime check accepts."""
    from vllm.config.compilation import CUDAGraphMode

    config, kv_cache_config = scheduler_config_factory(
        text_config=SimpleNamespace(model_type="huginn_raven", mean_recurrence=depth),
        architecture="RavenForCausalLM",
        additional_config=additional_config or {},
        **kwargs,
    )
    config.model_config.dtype = torch.bfloat16
    config.model_config.runner_type = "generate"
    config.cache_config.cache_dtype = "auto"
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.scheduler_config.scheduler_cls = "vllm_rlt.core.scheduler.LoopScheduler"
    config.parallel_config.worker_cls = "vllm_rlt.worker.gpu_worker.LoopWorker"
    return config, kv_cache_config


def make_huginn_scheduler(scheduler_config_factory, **kwargs):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    config, kv_cache_config = huginn_scheduler_config(scheduler_config_factory, **kwargs)
    scheduler_cls = LoopAsyncScheduler if kwargs.get("async_scheduling") else LoopScheduler
    return scheduler_cls(config, kv_cache_config, None, 4, 4)


def huginn_request(request_id, *, prompt=(1, 2, 3), seed=None, max_tokens=3, extra_args=None):
    from vllm import SamplingParams

    from vllm_rlt.core.request import LoopRequest

    return LoopRequest(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        sampling_params=SamplingParams(
            temperature=0, max_tokens=max_tokens, seed=seed, extra_args=extra_args
        ),
        pooling_params=None,
    )
