"""Shared KV/Q scale propagation helper for multi-pass looped Qwen models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

KV_SCALE_ATTRS: tuple[str, ...] = (
    "k_scale",
    "v_scale",
    "q_scale",
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "_k_scale_float",
    "_v_scale_float",
    "_q_scale_float",
)

_MISSING = object()


@torch.no_grad()
def propagate_loop_pass_kv_scales(
    base_layers: Sequence[nn.Module] | nn.ModuleList,
    loop_pass_layers: Sequence[Sequence[nn.Module]] | nn.ModuleList,
    core_start: int,
    core_end: int,
) -> int:
    """Copy calibrated KV-cache scales from pass-0 attention submodules to extra passes."""
    n_copied = 0
    for pass_layers_mod in loop_pass_layers:
        pass_layers = cast(Sequence[nn.Module], pass_layers_mod)
        for i in range(core_end - core_start):
            src_sa = getattr(base_layers[core_start + i], "self_attn", None)
            dst_sa = getattr(pass_layers[i], "self_attn", None)
            if src_sa is None or dst_sa is None:
                continue
            pairs = [(src_sa, dst_sa)]
            src_attn = getattr(src_sa, "attn", None)
            dst_attn = getattr(dst_sa, "attn", None)
            if src_attn is not None and dst_attn is not None:
                pairs.append((src_attn, dst_attn))
            for s_obj, d_obj in pairs:
                for attr in KV_SCALE_ATTRS:
                    s_val = getattr(s_obj, attr, _MISSING)
                    d_val = getattr(d_obj, attr, _MISSING)
                    if s_val is _MISSING or d_val is _MISSING:
                        continue
                    if isinstance(s_val, torch.Tensor) and isinstance(d_val, torch.Tensor):
                        if s_val.shape == d_val.shape and not s_val.is_meta and not d_val.is_meta:
                            d_val.copy_(s_val.to(device=d_val.device, dtype=d_val.dtype))
                            n_copied += 1
                    elif isinstance(s_val, (int, float)):
                        setattr(d_obj, attr, s_val)
                        n_copied += 1
    return n_copied
