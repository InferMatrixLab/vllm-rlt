"""Compile the bound controller's BI down projections using the worker's native registry."""

from collections.abc import Iterable, Iterator
from typing import Any, cast

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
    triton_warmup_inputs,
)
from vllm.models.inkling2.nvidia.loop import LOOP_STREAMS, Inkling2LoopModel

from vllm_rlt.ops.batch_invariant_bmm import _bmm_launch_config, bmm_kernel


def _warmup_inputs(
    *, weight: TritonWarmupTensor, max_rows: int, device: torch.device
) -> Iterator[dict[str, Any]]:
    streams, k, n = weight.shape
    pointer = TritonWarmupTensor(weight.dtype)
    for m in range(1, max_rows + 1):
        # pair_rms_norm and bmm_batch_invariant allocate compact, aligned A and C.
        # B is a slice of controller_down transposed to (streams, K, N).
        grid, config = _bmm_launch_config(streams, m, n, k, weight.dtype, device)
        yield triton_warmup_inputs(
            bmm_kernel,
            pointer,
            weight,
            pointer,
            streams,
            m,
            n,
            k,
            m * k,
            k,
            1,
            *cast(tuple[int, ...], weight.stride()),
            m * n,
            n,
            1,
            grid=grid,
            **config,
        )


# A compile-only owner. Runtime still calls the original Triton launcher directly.
_warmup_owner = triton_kernel_dispatcher_with_warmup(warmup_inputs=_warmup_inputs)(bmm_kernel)


def register_controller_warmup(
    model: Inkling2LoopModel, max_tokens: int, graph_sizes: Iterable[int], device: torch.device
) -> None:
    # Eager decode rows are bounded by both max_num_seqs and max_num_batched_tokens.
    # Prefill can occupy the full token budget; include the RLT physical capture sizes.
    max_rows = max(max_tokens, max(graph_sizes, default=0))
    mlp = LOOP_STREAMS.index("mlp")
    layouts = set()
    layers = cast(torch.nn.ModuleList, model.layers)
    for index in model.loop_core:
        down = cast(torch.Tensor, layers[index].controller_down)
        for view in (down[:mlp].transpose(1, 2), down[mlp:].transpose(1, 2)):
            weight = TritonWarmupTensor(
                view.dtype,
                aligned=view.data_ptr() % 16 == 0,
                shape=tuple(view.shape),
                strides=view.stride(),
            )
            if weight not in layouts:
                _warmup_owner.register_warmup(weight=weight, max_rows=max_rows, device=device)
                layouts.add(weight)
