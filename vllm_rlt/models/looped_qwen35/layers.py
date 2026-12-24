"""Looped Qwen3.8-27B v3.1 workspace gates, fused sliced LoRA wrapper, and LoopCD-Hidden."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from vllm.triton_utils import HAS_TRITON, tl, triton

_MAX_FUSED_ZERO_PAD_BYTES = 4 * 1024 * 1024
_MAX_TRITON_HIDDEN = 8192


def _triton_block_size(hidden: int) -> int:
    return max(64, int(triton.next_power_of_2(hidden)))


def _as_2d_row_contiguous(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2 and x.stride(-1) == 1:
        return x
    return x.contiguous().view(-1, x.shape[-1])


if HAS_TRITON:

    @triton.jit
    def _rms_unit_norm_kernel(
        x_ptr,
        out_ptr,
        stride_x,
        stride_o,
        hidden: tl.constexpr,
        eps: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block)
        mask = cols < hidden
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / hidden
        inv_rms = tl.rsqrt(mean_sq + eps)
        tl.store(
            out_ptr + row * stride_o + cols,
            (x * inv_rms).to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _workspace_entry_prologue_kernel(
        a_ptr,
        s_ptr,
        wa_ptr,
        ws_ptr,
        gs_ptr,
        cat_ptr,
        base_ptr,
        stride_a,
        stride_s,
        stride_cat,
        stride_base,
        hidden: tl.constexpr,
        eps_norm: tl.constexpr,
        eps_match: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block)
        mask = cols < hidden
        af = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        sf = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
        wa = tl.load(wa_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        ws = tl.load(ws_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        gs = tl.load(gs_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        a_ms = tl.sum(af * af, axis=0) / hidden
        s_ms = tl.sum(sf * sf, axis=0) / hidden
        na = af * tl.rsqrt(a_ms + eps_norm) * wa
        ns = sf * tl.rsqrt(s_ms + eps_norm) * ws

        ns_rms = tl.sqrt(tl.sum(ns * ns, axis=0) / hidden + eps_match)
        a_rms = tl.sqrt(a_ms + eps_match)
        s_hat = ns * (a_rms / ns_rms)

        base = af + gs * (s_hat - af)
        cat_row = cat_ptr + row * stride_cat
        tl.store(cat_row + cols, ns.to(cat_ptr.dtype.element_ty), mask=mask)
        tl.store(cat_row + hidden + cols, na.to(cat_ptr.dtype.element_ty), mask=mask)
        tl.store(base_ptr + row * stride_base + cols, base, mask=mask)

    @triton.jit
    def _gated_residual_epilogue_kernel(
        x_ptr,
        res_ptr,
        delta_ptr,
        scale_x_ptr,
        gate_ptr,
        out_ptr,
        stride_x,
        stride_res,
        stride_delta,
        stride_o,
        hidden: tl.constexpr,
        has_res: tl.constexpr,
        has_scale_x: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block)
        mask = cols < hidden
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        if has_res:
            r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
            x = x + r
        if has_scale_x:
            sx = tl.load(scale_x_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            x = x * sx
        d = tl.load(delta_ptr + row * stride_delta + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = x + d * g
        tl.store(out_ptr + row * stride_o + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _loopcd_hidden_kernel(
        m_ptr,
        ref_ptr,
        mask_ptr,
        out_ptr,
        stride_m,
        stride_ref,
        stride_o,
        omega,
        hidden: tl.constexpr,
        eps: tl.constexpr,
        has_mask: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, block)
        mask = cols < hidden
        mf = tl.load(m_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32)
        if has_mask:
            active = tl.load(mask_ptr + row)
            if active == 0:
                tl.store(
                    out_ptr + row * stride_o + cols,
                    mf.to(out_ptr.dtype.element_ty),
                    mask=mask,
                )
                return
        rf = tl.load(ref_ptr + row * stride_ref + cols, mask=mask, other=0.0).to(tl.float32)
        raw = mf + omega * (mf - rf)
        ref_rms = tl.sqrt(tl.sum(mf * mf, axis=0) / hidden + eps)
        raw_rms = tl.sqrt(tl.sum(raw * raw, axis=0) / hidden + eps)
        out = raw * (ref_rms / raw_rms)
        tl.store(out_ptr + row * stride_o + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def project_cross_pass_mids(
    m_prev: torch.Tensor,
    stacked_a_eff_t: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Unit-RMS-normalize ``m_prev`` once and project all Core mixers in one GEMM."""
    m_2d = _as_2d_row_contiguous(m_prev)
    rows, hidden = m_2d.shape
    if rows == 0:
        return m_2d.new_empty((0, stacked_a_eff_t.shape[1]), dtype=stacked_a_eff_t.dtype)
    if HAS_TRITON and m_2d.is_cuda and hidden <= _MAX_TRITON_HIDDEN:
        m_unit = torch.empty((rows, hidden), dtype=stacked_a_eff_t.dtype, device=m_2d.device)
        _rms_unit_norm_kernel[(rows,)](
            m_2d,
            m_unit,
            m_2d.stride(0),
            m_unit.stride(0),
            hidden=hidden,
            eps=eps,
            block=_triton_block_size(hidden),
        )
    else:
        mf = m_2d.float()
        m_unit = (mf * torch.rsqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + eps)).to(
            stacked_a_eff_t.dtype
        )
    return torch.mm(m_unit, stacked_a_eff_t)


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    cap = n_slots - 1 if max_slot is None else min(n_slots - 1, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def _require_tensor(
    tensors: dict[str, torch.Tensor],
    key: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    expected_ndim: int | None = None,
) -> torch.Tensor:
    if key not in tensors:
        raise ValueError(f"Missing required v3.1 adapter tensor {key!r}")
    t = tensors[key]
    if expected_shape is not None and tuple(t.shape) != expected_shape:
        raise ValueError(
            f"Unexpected shape for v3.1 adapter tensor {key!r}: "
            f"got {tuple(t.shape)}, expected {expected_shape}"
        )
    if expected_ndim is not None and t.ndim != expected_ndim:
        raise ValueError(
            f"Unexpected rank for v3.1 adapter tensor {key!r}: "
            f"got {t.ndim}D, expected {expected_ndim}D"
        )
    return t


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return sf * (ref_rms / src_rms)


class StandardRMSNorm(nn.Module):
    """Unit-centered FP32 RMSNorm (``eps=1e-5``) matching the v3.1 adapter checkpoint."""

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
    _entry_a_t_fused: torch.Tensor
    _entry_b_t_fused: torch.Tensor

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm_s = StandardRMSNorm(hidden, eps=1e-5)
        self.norm_a = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("entry_a_t", torch.zeros(hidden * 2, rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("_entry_a_t_fused", torch.empty(0), persistent=False)
        self.register_buffer("_entry_b_t_fused", torch.empty(0), persistent=False)
        self._has_fused_cache = False

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        dev: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_slot: int | None = None,
    ) -> None:
        hidden = int(self.gs_eff.shape[0])
        rank = int(self.entry_a_t.shape[1])
        gs_base = _require_tensor(
            tensors, "workspace_entry.g_state_base", expected_shape=(hidden,)
        ).float()
        gm_base = _require_tensor(
            tensors, "workspace_entry.g_mix_base", expected_shape=(hidden,)
        ).float()
        gs_pass = _require_tensor(tensors, "workspace_entry.g_state_pass", expected_ndim=2)
        gs_rem = _require_tensor(
            tensors, "workspace_entry.g_state_rem", expected_shape=tuple(gs_pass.shape)
        )
        gm_pass = _require_tensor(
            tensors, "workspace_entry.g_mix_pass", expected_shape=tuple(gs_pass.shape)
        )
        gm_rem = _require_tensor(
            tensors, "workspace_entry.g_mix_rem", expected_shape=tuple(gs_pass.shape)
        )
        if gs_pass.shape[0] < 1 or gs_pass.shape[1] != hidden:
            raise ValueError(
                f"Unexpected workspace_entry.g_state_pass shape {tuple(gs_pass.shape)}; "
                f"expected (>=1, {hidden})"
            )
        norm_s_w = _require_tensor(
            tensors, "workspace_entry.norm_s.weight", expected_shape=(hidden,)
        )
        norm_a_w = _require_tensor(
            tensors, "workspace_entry.norm_a.weight", expected_shape=(hidden,)
        )
        entry_a = _require_tensor(
            tensors, "workspace_entry.entry_a", expected_shape=(rank, hidden * 2)
        )
        entry_b = _require_tensor(tensors, "workspace_entry.entry_b", expected_shape=(hidden, rank))

        ns = int(gs_pass.shape[0])
        pi = _clamp_slot(p_idx, ns, max_slot)
        ri = _clamp_slot(rem_idx, ns, max_slot)
        gs = gs_base.clone() + gs_pass[pi].float() + gs_rem[ri].float()
        gm = gm_base.clone() + gm_pass[pi].float() + gm_rem[ri].float()
        self.to(dev)
        self.norm_s.weight.copy_(norm_s_w.float().to(dev))
        self.norm_a.weight.copy_(norm_a_w.float().to(dev))
        self.entry_a_t.copy_(entry_a.float().t().contiguous().to(dev))
        self.entry_b_t.copy_(entry_b.float().t().contiguous().to(dev))
        self.gs_eff.copy_(torch.tanh(gs).to(dev))
        self.gm_eff.copy_(gm.to(dev))
        self._entry_a_t_fused = self.entry_a_t.to(dtype).contiguous()
        self._entry_b_t_fused = self.entry_b_t.to(dtype).contiguous()
        self._has_fused_cache = True

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        if (
            HAS_TRITON
            and self._has_fused_cache
            and anchor.is_cuda
            and anchor.numel() > 0
            and anchor.dtype == self._entry_a_t_fused.dtype
            and anchor.shape[-1] <= _MAX_TRITON_HIDDEN
        ):
            a_2d = _as_2d_row_contiguous(anchor)
            s_2d = _as_2d_row_contiguous(s_prev)
            rows, hidden = a_2d.shape
            block = _triton_block_size(hidden)
            cat = torch.empty((rows, hidden * 2), dtype=anchor.dtype, device=anchor.device)
            base = torch.empty((rows, hidden), dtype=torch.float32, device=anchor.device)
            _workspace_entry_prologue_kernel[(rows,)](
                a_2d,
                s_2d,
                self.norm_a.weight,
                self.norm_s.weight,
                self.gs_eff,
                cat,
                base,
                a_2d.stride(0),
                s_2d.stride(0),
                cat.stride(0),
                base.stride(0),
                hidden=hidden,
                eps_norm=self.norm_a.eps,
                eps_match=1e-6,
                block=block,
            )
            delta = torch.mm(torch.mm(cat, self._entry_a_t_fused), self._entry_b_t_fused)
            out = torch.empty((rows, hidden), dtype=anchor.dtype, device=anchor.device)
            _gated_residual_epilogue_kernel[(rows,)](
                base,
                base,
                delta,
                self.gm_eff,
                self.gm_eff,
                out,
                base.stride(0),
                base.stride(0),
                delta.stride(0),
                out.stride(0),
                hidden=hidden,
                has_res=False,
                has_scale_x=False,
                block=block,
            )
            return out.view(anchor.shape)

        af = anchor.float()
        ns = self.norm_s(s_prev.float())
        na = self.norm_a(af)
        s_hat = rms_match_fp32(ns, af, eps=1e-6)
        delta = (torch.cat([ns, na], dim=-1) @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(anchor.dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Low-rank cross-pass message gate for ``(pass p >= 1, core layer i)``."""

    mix_a_t: torch.Tensor
    mix_b_t: torch.Tensor
    g_eff: torch.Tensor
    dk_eff: torch.Tensor
    _mix_a_eff_t: torch.Tensor
    _mix_b_t_fused: torch.Tensor
    _scale_x: torch.Tensor

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("mix_a_t", torch.zeros(hidden, rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("_mix_a_eff_t", torch.empty(0), persistent=False)
        self.register_buffer("_mix_b_t_fused", torch.empty(0), persistent=False)
        self.register_buffer("_scale_x", torch.empty(0), persistent=False)
        self._has_fused_cache = False

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        dev: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_slot: int | None = None,
    ) -> None:
        hidden = int(self.g_eff.shape[0])
        rank = int(self.mix_a_t.shape[1])
        pfx = f"core_steps.{step_idx}.mixer."
        g_base = _require_tensor(tensors, f"{pfx}gamma", expected_shape=(hidden,)).float()
        dk_base = _require_tensor(tensors, f"{pfx}delta_kappa", expected_shape=(hidden,)).float()
        g_pass = _require_tensor(tensors, f"{pfx}gamma_pass", expected_ndim=2)
        g_rem = _require_tensor(tensors, f"{pfx}gamma_rem", expected_shape=tuple(g_pass.shape))
        dk_pass = _require_tensor(tensors, f"{pfx}dkappa_pass", expected_shape=tuple(g_pass.shape))
        dk_rem = _require_tensor(tensors, f"{pfx}dkappa_rem", expected_shape=tuple(g_pass.shape))
        if g_pass.shape[0] < 1 or g_pass.shape[1] != hidden:
            raise ValueError(
                f"Unexpected {pfx}gamma_pass shape {tuple(g_pass.shape)}; expected (>=1, {hidden})"
            )
        norm_w = _require_tensor(tensors, f"{pfx}norm.weight", expected_shape=(hidden,))
        mix_a = _require_tensor(tensors, f"{pfx}mix_a", expected_shape=(rank, hidden))
        mix_b = _require_tensor(tensors, f"{pfx}mix_b", expected_shape=(hidden, rank))

        ns = int(g_pass.shape[0])
        pi = _clamp_slot(p_idx, ns, max_slot)
        ri = _clamp_slot(rem_idx, ns, max_slot)
        g = g_base.clone() + g_pass[pi].float() + g_rem[ri].float()
        dk = dk_base.clone() + dk_pass[pi].float() + dk_rem[ri].float()
        self.to(dev)
        self.norm.weight.copy_(norm_w.float().to(dev))
        self.mix_a_t.copy_(mix_a.float().t().contiguous().to(dev))
        self.mix_b_t.copy_(mix_b.float().t().contiguous().to(dev))
        self.g_eff.copy_(g.to(dev))
        self.dk_eff.copy_(dk.to(dev))
        self._mix_a_eff_t = (self.norm.weight.unsqueeze(1) * self.mix_a_t).to(dtype).contiguous()
        self._mix_b_t_fused = self.mix_b_t.to(dtype).contiguous()
        self._scale_x = (1.0 + self.dk_eff).contiguous()
        self._has_fused_cache = True

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        precomputed_mid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            HAS_TRITON
            and self._has_fused_cache
            and x.is_cuda
            and x.numel() > 0
            and x.dtype == self._mix_b_t_fused.dtype
            and x.shape[-1] <= _MAX_TRITON_HIDDEN
        ):
            x_2d = _as_2d_row_contiguous(x)
            rows, hidden = x_2d.shape
            if precomputed_mid is not None:
                mid = precomputed_mid
            else:
                mid = project_cross_pass_mids(m_prev, self._mix_a_eff_t, eps=self.norm.eps)
            delta = torch.mm(mid, self._mix_b_t_fused)
            out = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
            has_res = residual is not None
            r_2d = _as_2d_row_contiguous(residual) if residual is not None else x_2d
            _gated_residual_epilogue_kernel[(rows,)](
                x_2d,
                r_2d,
                delta,
                self._scale_x,
                self.g_eff,
                out,
                x_2d.stride(0),
                r_2d.stride(0),
                delta.stride(0),
                out.stride(0),
                hidden=hidden,
                has_res=has_res,
                has_scale_x=True,
                block=_triton_block_size(hidden),
            )
            return out.view(x.shape)

        xf = x.float() if residual is None else (x.float() + residual.float())
        delta = (self.norm(m_prev.float()) @ self.mix_a_t) @ self.mix_b_t
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(x.dtype)


def _infer_out_dim(base: nn.Module) -> int | None:
    for attr in ("out_features", "output_size_per_partition", "output_size"):
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    for attr in ("output_partition_sizes", "output_sizes"):
        sizes = getattr(base, attr, None)
        if sizes is not None:
            total = sum(int(s) for s in sizes)
            if total > 0:
                return total
    weight = getattr(base, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.shape[0] > 0:
        return int(weight.shape[0])
    return None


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
    return (out.float() + delta.float()).to(out.dtype)


class SlicedLoRALinear(nn.Module):
    """Wrap a frozen vLLM linear and add pre-folded pass-specific LoRA deltas on column slices."""

    _fused_a_t: torch.Tensor
    _fused_b_t: torch.Tensor

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        super().__init__()
        self.base = base
        self.requires_unquantized_input = True
        self._ranges: list[tuple[int, int]] = []
        r_cursor = 0
        rank_offsets: list[tuple[int, int]] = []
        parsed: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []

        expected_in_dim: int | None = None
        for start, end, a_t, b_eff_t in slices:
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i})")
            if a_t.ndim != 2 or b_eff_t.ndim != 2 or a_t.shape[1] != b_eff_t.shape[0]:
                raise ValueError(
                    f"Incompatible LoRA slice shapes a_t={tuple(a_t.shape)}, "
                    f"b_eff_t={tuple(b_eff_t.shape)} for range ({s_i}, {e_i})"
                )
            slice_width = e_i - s_i
            if int(b_eff_t.shape[1]) != slice_width:
                raise ValueError(
                    f"LoRA slice output width {int(b_eff_t.shape[1])} does not match "
                    f"slice range ({s_i}, {e_i}) width {slice_width}"
                )
            if expected_in_dim is None:
                expected_in_dim = int(a_t.shape[0])
            elif int(a_t.shape[0]) != expected_in_dim:
                raise ValueError(
                    f"Inconsistent LoRA slice input width {int(a_t.shape[0])} != {expected_in_dim}"
                )
            self._ranges.append((s_i, e_i))
            r_i = int(a_t.shape[1])
            rank_offsets.append((r_cursor, r_cursor + r_i))
            r_cursor += r_i
            parsed.append((s_i, e_i, a_t.contiguous(), b_eff_t.contiguous()))

        self._n_slices = len(self._ranges)
        self._total_rank = r_cursor
        self._has_fused = False

        out_dim = _infer_out_dim(base)
        can_fuse = False
        if self._n_slices > 0 and r_cursor > 0 and out_dim is not None:
            is_single_full = self._n_slices == 1 and self._ranges[0] == (0, out_dim)
            if not is_single_full:
                a0 = parsed[0][2]
                in0, dt0, dev0 = int(a0.shape[0]), a0.dtype, a0.device
                active_elems = sum(
                    (e - s) * (r1 - r0)
                    for (s, e), (r0, r1) in zip(self._ranges, rank_offsets, strict=True)
                )
                zero_bytes = max(0, r_cursor * out_dim - active_elems) * a0.element_size()
                if (
                    max(e for _, e in self._ranges) <= out_dim
                    and zero_bytes <= _MAX_FUSED_ZERO_PAD_BYTES
                ):
                    fused_a = torch.empty((in0, r_cursor), dtype=dt0, device=dev0)
                    fused_b = torch.zeros((r_cursor, out_dim), dtype=dt0, device=dev0)
                    for (_, _, a_t, b_t), (s0, s1), (r0, r1) in zip(
                        parsed, self._ranges, rank_offsets, strict=True
                    ):
                        fused_a[:, r0:r1].copy_(a_t)
                        fused_b[r0:r1, s0:s1].copy_(b_t)
                    # Register only the fused buffers as persistent state to avoid
                    # duplicating GPU memory and keep load_state_dict() consistent.
                    self.register_buffer("_fused_a_t", fused_a, persistent=True)
                    self.register_buffer("_fused_b_t", fused_b, persistent=True)
                    self._has_fused = True
                    can_fuse = True

        if not can_fuse:
            for idx, (_, _, a_t, b_t) in enumerate(parsed):
                self.register_buffer(f"a_t_{idx}", a_t)
                self.register_buffer(f"b_t_{idx}", b_t)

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
        out, bias = res if isinstance(res, tuple) else (res, None)
        is_tuple = isinstance(res, tuple)

        if self._n_slices == 0 or self._total_rank == 0 or out.numel() == 0:
            return (out, bias) if is_tuple else out

        if self._has_fused:
            if out.shape[-1] != self._fused_b_t.shape[1]:
                raise ValueError(
                    f"SlicedLoRALinear output dim {out.shape[-1]} != "
                    f"fused LoRA dim {self._fused_b_t.shape[1]}"
                )
            out = _lora_mm_addmm(out, x, self._fused_a_t, self._fused_b_t)
            return (out, bias) if is_tuple else out
        if self._n_slices == 1 and self._ranges[0] == (0, out.shape[-1]):
            out = _lora_mm_addmm(out, x, getattr(self, "a_t_0"), getattr(self, "b_t_0"))
            return (out, bias) if is_tuple else out

        out = out.clone()
        for idx, (start, end) in enumerate(self._ranges):
            a_t: torch.Tensor = getattr(self, f"a_t_{idx}")
            b_t: torch.Tensor = getattr(self, f"b_t_{idx}")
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
    dtype: torch.dtype = torch.bfloat16,
    max_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load ``(lora_a, lora_b)`` and fold per-pass gates into ``(a_t, b_eff_t)``."""
    ka, kb = f"{key_prefix}.lora_a", f"{key_prefix}.lora_b"
    has_a, has_b = ka in tensors, kb in tensors
    if not has_a and not has_b:
        return None
    if has_a != has_b:
        raise ValueError(
            f"Incomplete v3.1 LoRA pair for {key_prefix!r}: "
            f"{ka!r} present={has_a}, {kb!r} present={has_b}"
        )
    a = tensors[ka].float()
    b = tensors[kb].float()
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(
            f"Incompatible v3.1 LoRA shapes for {key_prefix!r}: "
            f"lora_a={tuple(a.shape)}, lora_b={tuple(b.shape)}"
        )
    rank = int(a.shape[0])
    scale = (lora_alpha / float(rank)) if rank > 0 else 0.0
    gate = torch.ones(rank, dtype=torch.float32)
    if p_idx is not None and rem_idx is not None:
        kp, kr = f"{key_prefix}.pass_delta", f"{key_prefix}.rem_delta"
        pass_delta = _require_tensor(tensors, kp, expected_ndim=2)
        rem_delta = _require_tensor(tensors, kr, expected_shape=tuple(pass_delta.shape))
        if pass_delta.shape[0] < 1 or pass_delta.shape[1] != rank:
            raise ValueError(
                f"Incompatible conditioning shape for {key_prefix!r}: "
                f"got {tuple(pass_delta.shape)}, expected (>=1, {rank})"
            )
        ns = int(pass_delta.shape[0])
        pi = _clamp_slot(p_idx, ns, max_slot)
        ri = _clamp_slot(rem_idx, ns, max_slot)
        gate = gate + pass_delta[pi].float() + rem_delta[ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


def apply_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: float,
    token_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply v3.1 LoopCD-Hidden extrapolation with RMS matching and optional per-token gating."""
    if omega == 0.0:
        return m_prev
    if (
        HAS_TRITON
        and m_prev.is_cuda
        and m_prev.numel() > 0
        and m_prev.shape[-1] <= _MAX_TRITON_HIDDEN
    ):
        m_2d = _as_2d_row_contiguous(m_prev)
        r_2d = _as_2d_row_contiguous(m_ref)
        rows, hidden = m_2d.shape
        flat_mask: torch.Tensor | None = None
        if token_mask is not None:
            cand = token_mask.to(device=m_prev.device, dtype=torch.uint8).reshape(-1)
            if cand.numel() == rows:
                flat_mask = cand.contiguous()
        if token_mask is None or flat_mask is not None:
            out = torch.empty((rows, hidden), dtype=m_prev.dtype, device=m_prev.device)
            _loopcd_hidden_kernel[(rows,)](
                m_2d,
                r_2d,
                flat_mask if flat_mask is not None else m_2d,
                out,
                m_2d.stride(0),
                r_2d.stride(0),
                out.stride(0),
                float(omega),
                hidden=hidden,
                eps=eps,
                has_mask=flat_mask is not None,
                block=_triton_block_size(hidden),
            )
            return out.view(m_prev.shape)

    mf = m_prev.float()
    h_cd = rms_match_fp32(mf + float(omega) * (mf - m_ref.float()), mf, eps=eps)
    if token_mask is not None:
        t_mask = token_mask.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        h_cd = torch.where(t_mask, h_cd, mf)
    return h_cd.to(m_prev.dtype)
