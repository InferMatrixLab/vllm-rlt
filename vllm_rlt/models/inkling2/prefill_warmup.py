"""Compile unaligned eager prefill paths above the last configured graph bucket."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch
from vllm import envs
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
    triton_scalar_specialization_rep,
    triton_warmup_inputs,
)
from vllm.models.inkling2.nvidia.ops.attn_res import _attn_res_kernel
from vllm.models.inkling2.nvidia.ops.linear import TMA_MIN_TOKENS, _k_group_kernel
from vllm.models.inkling2.nvidia.ops.moe import LAUNCH_DEPENDENTS_MAX_TOKENS, _combine_kernel
from vllm.models.inkling2.nvidia.ops.moe_sm90 import _select_kernel
from vllm.models.inkling2.nvidia.ops.seq_parallel import HALO_ROWS
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.mem_utils import get_max_shared_memory_bytes

if TYPE_CHECKING:
    from vllm.config import ModelConfig

# Pinned linear.k_group_partials and moe_sm90.select_experts tile transitions.
# Keep these local to the warmup recipes, independent of graph dispatch.
_SMALL_TILE_LIMIT = 128
_WIDE_TILE_LIMIT = 256
_K_GROUP = 1024
_COMBINE_TILE = 256
_UNALIGNED = triton_scalar_specialization_rep(2)
_BF = TritonWarmupTensor(torch.bfloat16)
_FP = TritonWarmupTensor(torch.float32)
_IDX = TritonWarmupTensor(torch.int32)


def _router_cases(
    *, rows: int, hidden: int, experts: int, small_smem: bool
) -> Iterator[dict[str, Any]]:
    # k_group_partials and select_experts both change tiles at 256.
    wide = rows > _WIDE_TILE_LIMIT
    block_n = 128 if wide else 64
    yield triton_warmup_inputs(
        _k_group_kernel,
        _BF,
        _BF,
        _FP,
        rows,
        experts,
        hidden,
        64,
        block_n,
        True,
        num_warps=8 if wide else 4,
        num_stages=2 if wide or small_smem else 3,
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
        grid=(triton.cdiv(experts, block_n), triton.cdiv(rows, 64), triton.cdiv(hidden, _K_GROUP)),
    )


def _select_cases(*, rows: int, hidden: int, experts: int, topk: int) -> Iterator[dict[str, Any]]:
    yield triton_warmup_inputs(
        _select_kernel,
        _FP,
        _FP,
        _IDX,
        TritonWarmupTensor(torch.bool),
        _IDX,
        _FP,
        _IDX,
        rows,
        1.0,
        E=experts,
        E_POW2=triton.next_power_of_2(experts),
        GROUPS=triton.cdiv(hidden, _K_GROUP),
        TOPK=topk,
        SORT=False,
        num_warps=1 if rows > _WIDE_TILE_LIMIT else 4,
        grid=(rows,),
    )


def _combine_cases(*, rows: int, hidden: int, topk: int) -> Iterator[dict[str, Any]]:
    block = 2 * _COMBINE_TILE if hidden % (2 * _COMBINE_TILE) == 0 else _COMBINE_TILE
    yield triton_warmup_inputs(
        _combine_kernel,
        _BF,
        _IDX,
        _BF,
        None,
        rows,
        1,
        hidden,
        topk,
        block,
        rows <= LAUNCH_DEPENDENTS_MAX_TOKENS,
        False,
        HALO_ROWS,
        num_warps=2,
        launch_pdl=current_platform.is_arch_support_pdl(),
        grid=(rows, hidden // block),
    )


def _residual_cases(*, rows: int, hidden: int) -> Iterator[dict[str, Any]]:
    # One query, one stacked source, no addend or final norm.
    yield triton_warmup_inputs(
        _attn_res_kernel,
        _BF,
        _BF,
        None,
        _FP,
        _FP,
        _FP,
        rows * hidden,
        rows,
        1e-6,
        0.0,
        D=hidden,
        N_STACK=1,
        HAS_ADDEND=False,
        NORMALIZE=True,
        APPLY_NORM=False,
        BLOCK_N=2,
        # Keep the native **meta order. Triton 3.8 includes str(options)
        # in the in-process key even when disk binaries are identical.
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
        BLOCK_D=1024,
        num_warps=4,
        grid=(1, rows),
    )


_router = triton_kernel_dispatcher_with_warmup(warmup_inputs=_router_cases)(_k_group_kernel)
_select = triton_kernel_dispatcher_with_warmup(warmup_inputs=_select_cases)(_select_kernel)
_combine = triton_kernel_dispatcher_with_warmup(warmup_inputs=_combine_cases)(_combine_kernel)
_residual = triton_kernel_dispatcher_with_warmup(warmup_inputs=_residual_cases)(_attn_res_kernel)


def register_eager_prefill_warmup(captured: int, capacity: int, config: "ModelConfig") -> None:
    """Probe the native unaligned regimes without warming TMA or sorted routing."""
    if captured < _SMALL_TILE_LIMIT or captured >= capacity:
        return
    hidden = config.get_hidden_size()
    text = config.hf_text_config
    experts = getattr(text, "n_routed_experts", 0)
    topk = getattr(text, "num_experts_per_tok", 0)
    # SM12x uses route() instead of select_experts(). _k_group_kernel here
    # assumes a split K projection and _combine_kernel tiles complete blocks.
    router = (
        envs.VLLM_MOE_SKIP_PADDING
        and not current_platform.is_device_capability_family(120)
        and hidden > _K_GROUP
        and hidden % _COMBINE_TILE == 0
        and isinstance(experts, int)
        and isinstance(topk, int)
        and 0 < topk <= experts
        and topk & (topk - 1) == 0
    )
    for lower, upper in (
        (_SMALL_TILE_LIMIT, _WIDE_TILE_LIMIT),
        (_WIDE_TILE_LIMIT, TMA_MIN_TOKENS - 1),
    ):
        rows = max(captured, lower) + 1
        if triton_scalar_specialization_rep(rows) != _UNALIGNED:
            rows += 1
        if rows > min(capacity, upper):
            continue
        if router:
            _router.register_warmup(
                rows=rows,
                hidden=hidden,
                experts=experts,
                small_smem=get_max_shared_memory_bytes() < 128 * 1024,
            )
            _select.register_warmup(rows=rows, hidden=hidden, experts=experts, topk=topk)
            _combine.register_warmup(rows=rows, hidden=hidden, topk=topk)
        if rows > _WIDE_TILE_LIMIT:
            _residual.register_warmup(rows=rows, hidden=hidden)
