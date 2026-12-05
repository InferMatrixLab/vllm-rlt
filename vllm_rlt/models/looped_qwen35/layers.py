"""Recurrent workspace modules, fused sliced LoRA wrappers, and LoopCD guards."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

_MAX_FUSED_ZERO_PAD_BYTES = 4 * 1024 * 1024
RICCATI_RHO_MAX = 0.618034


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return sf * (ref_rms / src_rms)


class StandardRMSNorm(nn.Module):
    """RMSNorm with unit-centered weights (``eps=1e-5``), matching the adapter checkpoint."""

    weight: torch.Tensor

    def __init__(self, hidden: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(hidden, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight


class PreFoldedWorkspaceEntry(nn.Module):
    """Anchor-grounded recurrent entry gate pre-folded for pass ``p >= 1``."""

    entry_a_t: torch.Tensor
    entry_b_t: torch.Tensor
    gs_eff: torch.Tensor
    gm_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm_s = StandardRMSNorm(hidden, eps=1e-5)
        self.norm_a = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("entry_a_t", torch.zeros(hidden * 2, rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        dev: torch.device,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> None:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            gs = (
                gs
                + tensors["workspace_entry.g_state_pass"][pi].float()
                + tensors["workspace_entry.g_state_rem"][ri].float()
            )
            gm = (
                gm
                + tensors["workspace_entry.g_mix_pass"][pi].float()
                + tensors["workspace_entry.g_mix_rem"][ri].float()
            )
        self.to(dev)
        self.norm_s.weight.copy_(tensors["workspace_entry.norm_s.weight"].float().to(dev))
        self.norm_a.weight.copy_(tensors["workspace_entry.norm_a.weight"].float().to(dev))
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous().to(dev))
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous().to(dev))
        self.gs_eff.copy_(torch.tanh(gs).to(dev))
        self.gm_eff.copy_((torch.tanh(gm) if delta_rms_match else gm).to(dev))
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = rms_match_fp32(ns, af, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        delta_matched = rms_match_fp32(delta, af, eps=1e-6)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta_eff
        return out.to(orig_dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Low-rank cross-pass message gate for ``(pass p >= 1, core layer i)``."""

    mix_a_t: torch.Tensor
    mix_b_t: torch.Tensor
    g_eff: torch.Tensor
    dk_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("mix_a_t", torch.zeros(hidden, rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        dev: torch.device,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> None:
        self.to(dev)
        pfx = f"core_steps.{step_idx}.mixer."
        if f"{pfx}gamma" not in tensors:
            self.norm.weight.fill_(1.0)
            self.mix_a_t.zero_()
            self.mix_b_t.zero_()
            self.g_eff.zero_()
            self.dk_eff.zero_()
            self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)
            return

        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = (
                dk
                + tensors[f"{pfx}dkappa_pass"][pi].float()
                + tensors[f"{pfx}dkappa_rem"][ri].float()
            )
        self.norm.weight.copy_(tensors[f"{pfx}norm.weight"].float().to(dev))
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous().to(dev))
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous().to(dev))
        self.g_eff.copy_((torch.tanh(g) if delta_rms_match else g).to(dev))
        self.dk_eff.copy_((torch.tanh(dk) if delta_rms_match else dk).to(dev))
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        delta_matched = rms_match_fp32(delta, xf, eps=1e-6)
        delta_eff = delta + self.rms_flag * (delta_matched - delta)
        out = xf + self.dk_eff * xf + self.g_eff * delta_eff
        return out.to(orig_dtype)


def _infer_linear_dims(base: nn.Module) -> tuple[int | None, int | None]:
    """Infer rank-local ``(in_features, out_features)`` seen by ``base.forward(x)``."""
    in_dim: int | None = None
    in_attrs = (
        ("in_features", "input_size_per_partition", "input_size")
        if bool(getattr(base, "input_is_parallel", True))
        else ("in_features", "input_size", "input_size_per_partition")
    )
    for attr in in_attrs:
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            in_dim = int(val)
            break

    out_dim: int | None = None
    if bool(getattr(base, "gather_output", False)):
        for attr in ("out_features", "output_size"):
            val = getattr(base, attr, None)
            if isinstance(val, int) and val > 0:
                out_dim = int(val)
                break
    else:
        for attr in ("out_features", "output_size_per_partition", "output_size"):
            val = getattr(base, attr, None)
            if isinstance(val, int) and val > 0:
                out_dim = int(val)
                break
        if out_dim is None:
            for attr in ("output_partition_sizes", "output_sizes"):
                sizes = getattr(base, attr, None)
                if sizes is not None:
                    total = sum(int(s) for s in sizes)
                    if total > 0:
                        out_dim = total
                        break

    if (in_dim is None or out_dim is None) and getattr(base, "quant_method", None) is None:
        weight = getattr(base, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.is_floating_point():
            if out_dim is None and weight.shape[0] > 0:
                out_dim = int(weight.shape[0])
            if in_dim is None and weight.shape[1] > 0:
                in_dim = int(weight.shape[1])
    return in_dim, out_dim


def _lora_mm_addmm(
    out: torch.Tensor,
    x: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
) -> torch.Tensor:
    if out.numel() == 0 or a_t.shape[1] == 0:
        return out
    x_in = x if x.dtype == a_t.dtype else x.to(a_t.dtype)
    x_2d = x_in.reshape(-1, a_t.shape[0])
    if not (
        x_2d.is_contiguous()
        or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
    ):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a_t)
    out_dim = b_t.shape[1]
    if out.device.type != "cpu" and out.dtype == a_t.dtype and out.is_contiguous():
        return torch.addmm(out.view(-1, out_dim), mid, b_t).view(out.shape)
    delta = torch.mm(mid, b_t).view(out.shape)
    if delta.dtype == out.dtype:
        return out + delta
    return (out.to(torch.float32) + delta.to(torch.float32)).to(out.dtype)


class SlicedLoRALinear(nn.Module):
    """Wrap a frozen vLLM linear and add pre-folded low-rank LoRA deltas on column slices."""

    _fused_a_t: torch.Tensor
    _fused_b_t: torch.Tensor

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.fp32_eval = fp32_eval
        self.requires_unquantized_input = True
        self._ranges: list[tuple[int, int]] = []
        self._rank_offsets: list[tuple[int, int]] = []
        r_cursor = 0

        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i})")
            self._ranges.append((s_i, e_i))
            r_i = int(a_t.shape[1])
            self._rank_offsets.append((r_cursor, r_cursor + r_i))
            r_cursor += r_i
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_eff_t.contiguous())

        self._n_slices = len(self._ranges)
        self._total_rank = r_cursor
        self._has_fused = False

        if self._n_slices > 0 and r_cursor > 0:
            _, inferred_out_dim = _infer_linear_dims(base)
            is_single_full = (
                self._n_slices == 1
                and inferred_out_dim is not None
                and self._ranges[0] == (0, inferred_out_dim)
            )
            if not is_single_full and inferred_out_dim is not None:
                a0: torch.Tensor = getattr(self, "a_t_0")
                b0: torch.Tensor = getattr(self, "b_t_0")
                in0, dt0, dev0 = int(a0.shape[0]), a0.dtype, a0.device
                max_end = max(e for _, e in self._ranges)
                active_elems = sum(
                    (e - s) * (r1 - r0)
                    for (s, e), (r0, r1) in zip(self._ranges, self._rank_offsets, strict=True)
                )
                zero_bytes = max(0, r_cursor * inferred_out_dim - active_elems) * a0.element_size()
                if (
                    max_end <= inferred_out_dim
                    and zero_bytes <= _MAX_FUSED_ZERO_PAD_BYTES
                    and b0.dtype == dt0
                    and b0.device == dev0
                    and all(
                        getattr(self, f"a_t_{i}").shape[0] == in0
                        and getattr(self, f"a_t_{i}").dtype == dt0
                        and getattr(self, f"b_t_{i}").dtype == dt0
                        and getattr(self, f"a_t_{i}").device == dev0
                        and getattr(self, f"b_t_{i}").device == dev0
                        for i in range(self._n_slices)
                    )
                ):
                    fused_a = torch.empty((in0, r_cursor), dtype=dt0, device=dev0)
                    fused_b = torch.zeros((r_cursor, inferred_out_dim), dtype=dt0, device=dev0)
                    for idx, ((s0, s1), (r0, r1)) in enumerate(
                        zip(self._ranges, self._rank_offsets, strict=True)
                    ):
                        fused_a[:, r0:r1].copy_(getattr(self, f"a_t_{idx}"))
                        fused_b[r0:r1, s0:s1].copy_(getattr(self, f"b_t_{idx}"))
                    self.register_buffer("_fused_a_t", fused_a, persistent=False)
                    self.register_buffer("_fused_b_t", fused_b, persistent=False)
                    self._has_fused = True

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        if isinstance(res, tuple):
            out, bias = res
            is_tuple = True
        else:
            out, bias = res, None
            is_tuple = False

        if self._n_slices == 0 or self._total_rank == 0 or out.numel() == 0:
            return (out, bias) if is_tuple else out

        if not self.fp32_eval:
            if self._n_slices == 1 and self._ranges[0] == (0, out.shape[-1]):
                out = _lora_mm_addmm(out, x, getattr(self, "a_t_0"), getattr(self, "b_t_0"))
                return (out, bias) if is_tuple else out
            if self._has_fused and out.shape[-1] == self._fused_b_t.shape[1]:
                out = _lora_mm_addmm(out, x, self._fused_a_t, self._fused_b_t)
                return (out, bias) if is_tuple else out

        out = out.clone()
        for idx, (start, end) in enumerate(self._ranges):
            a_t: torch.Tensor = getattr(self, f"a_t_{idx}")
            b_t: torch.Tensor = getattr(self, f"b_t_{idx}")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out[..., start:end] = out[..., start:end] + delta
        return (out, bias) if is_tuple else out


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
    per_pass: bool,
    dtype: torch.dtype = torch.bfloat16,
    max_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load ``(lora_a, lora_b)`` and fold per-pass gates into ``(a_t, b_eff_t)``."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()
    b = tensors[kb].float()
    rank = a.shape[0]
    if rank > 0 and lora_alpha > 0.0:
        scale = lora_alpha / float(rank)
    elif rank > 0:
        scale = 1.0
    else:
        scale = 0.0
    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


def apply_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: float,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 0.0,
    token_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply LoopCD-Hidden extrapolation with optional outlier masking and per-token gating."""
    if omega == 0.0:
        return m_prev
    mf = m_prev.float()
    rf = m_ref.float()
    if outlier_rms_thresh > 0.0:
        rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + eps)
        keep_mask = torch.abs(mf) <= (outlier_rms_thresh * rms)
    else:
        keep_mask = torch.ones_like(mf, dtype=torch.bool)

    if token_mask is not None:
        t_mask = token_mask.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        t_mask = None
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + float(omega) * delta
    if rms_match_enabled:
        if outlier_rms_thresh == 0.0 and t_mask is None:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + eps) / torch.sqrt(src_ms + eps)
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)
    return h_cd.to(m_prev.dtype)


def riccati_damp_step(
    h_prev: torch.Tensor,
    h_cand: torch.Tensor,
    prev_delta: torch.Tensor | None,
    *,
    pass_idx: int,
    rho_guard: float,
) -> torch.Tensor:
    """Bound deep interior pass step contraction ``||step|| / ||prev_delta|| <= rho_guard``."""
    if pass_idx < 3 or prev_delta is None or rho_guard <= 0.0:
        return h_cand
    if not (math.isfinite(rho_guard) and 0.0 < rho_guard < RICCATI_RHO_MAX):
        raise ValueError(f"riccati_rho_guard must lie in (0, {RICCATI_RHO_MAX}), got {rho_guard!r}")
    prev_f = h_prev.float()
    step = h_cand.float() - prev_f
    prev_norm = torch.linalg.vector_norm(prev_delta.float(), dim=-1, keepdim=True)
    step_norm = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
    max_step = rho_guard * prev_norm
    scale = torch.where(
        prev_norm <= 1e-12,
        torch.zeros_like(step_norm),
        torch.clamp(max_step / step_norm.clamp_min(1e-12), max=1.0),
    )
    return (prev_f + step * scale).to(h_cand.dtype)
