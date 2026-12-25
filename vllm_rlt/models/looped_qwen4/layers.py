"""Reusable adapter layers and LoopCD guards for looped Qwen models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

# Source: jasontitus/loopedqwen SlicedLoRALinear max zero-padding overhead per fused projection.
_MAX_FUSED_ZERO_PAD_BYTES = 4 * 1024 * 1024
# Source: Standard FP32 stabilization epsilon for rms_match and LoopCD-Hidden.
_MATCH_EPS = 1e-6
# Source: Zero-velocity norm threshold in loop_guards.riccati_damp_step.
_RICCATI_ZERO_NORM_EPS = 1e-12


@dataclass(slots=True)
class LoopedCodaState:
    """Per-span recurrent state passed into CODA."""

    m0: torch.Tensor
    m_prev: torch.Tensor
    m_penult: torch.Tensor


@dataclass(slots=True)
class LoopedCoreState(LoopedCodaState):
    """Per-span recurrent state threaded across extra CORE passes."""

    anchor: torch.Tensor


class ResidualGate(nn.Module):
    """Per-pass residual blend gate buffer for ``residual_refine`` mode."""

    gate: torch.Tensor

    def __init__(self, dims: int) -> None:
        super().__init__()
        self.register_buffer("gate", torch.zeros(int(dims), dtype=torch.float32))


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    limit = n_slots - 1
    if max_slot is not None:
        limit = min(limit, max_slot)
    return min(max(0, int(idx)), max(0, limit))


def _validate_staged_shapes(
    mod: nn.Module, staged: dict[str, torch.Tensor]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    resolved: list[tuple[torch.Tensor, torch.Tensor]] = []
    for name, val in staged.items():
        live = mod.get_buffer(name)
        if tuple(live.shape) != tuple(val.shape):
            raise ValueError(
                f"Adapter buffer shape mismatch for {name}: "
                f"expected {tuple(live.shape)}, got {tuple(val.shape)}"
            )
        resolved.append((live, val))
    return resolved


def _commit_staged_buffers(
    staged: Sequence[tuple[torch.Tensor, torch.Tensor]], *, dev: torch.device
) -> None:
    for live, val in staged:
        live.copy_(val.to(device=dev, dtype=live.dtype))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = _MATCH_EPS) -> torch.Tensor:
    """Rescale ``src`` in FP32 so its per-token RMS matches ``ref``."""
    sf = src.float()
    rf = ref.float()
    src_ms = torch.mean(sf * sf, dim=-1, keepdim=True)
    ref_ms = torch.mean(rf * rf, dim=-1, keepdim=True)
    scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
    return sf * scale


def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: torch.Tensor,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 0.0,
    thinking_mask: torch.Tensor | None = None,
    eps: float = _MATCH_EPS,
) -> torch.Tensor:
    """Apply LoopCD-Hidden extrapolation with optional outlier masking and thinking mask."""
    if m_prev.shape != m_ref.shape:
        raise ValueError(
            f"Shape mismatch: m_prev={tuple(m_prev.shape)}, m_ref={tuple(m_ref.shape)}"
        )

    omega_t = omega.to(device=m_prev.device, dtype=torch.float32)
    mf = m_prev.float()
    rf = m_ref.float()

    if float(outlier_rms_thresh) > 0.0:
        tok_rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + float(eps))
        keep_mask = torch.abs(mf) <= float(outlier_rms_thresh) * tok_rms
    else:
        keep_mask = torch.ones_like(mf, dtype=torch.bool)

    if thinking_mask is not None:
        t_mask = thinking_mask.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + omega_t * delta
    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0 and thinking_mask is None:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    return h_cd.to(m_prev.dtype)


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = _MATCH_EPS) -> torch.Tensor:
    """Compute per-(token, HC stream) RMS in FP32 and broadcast across each stream."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


def rms_match_per_stream(
    src: torch.Tensor, ref: torch.Tensor, hc_count: int, eps: float = _MATCH_EPS
) -> torch.Tensor:
    """Scale each HC stream of ``src`` in FP32 to match the per-stream RMS of ``ref``."""
    d = src.shape[-1] // hc_count
    sg = src.float().reshape(*src.shape[:-1], hc_count, d)
    rg = ref.float().reshape(*ref.shape[:-1], hc_count, d)
    return rms_match_fp32(sg, rg, eps=eps).reshape(src.shape)


def _blend_rms_matched_delta(
    delta: torch.Tensor, ref: torch.Tensor, hc_count: int, rms_flag: torch.Tensor
) -> torch.Tensor:
    delta_matched = rms_match_per_stream(delta, ref, hc_count, eps=_MATCH_EPS)
    return delta + rms_flag * (delta_matched - delta)


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream FP32 RMSNorm for ``hc_count * hidden`` hyper-connection states."""

    weight: torch.Tensor

    def __init__(self, dims: int, group_size: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(
            torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps
        )
        return normed.reshape(orig_shape) * self.weight


def riccati_damp_step(
    h_prev: torch.Tensor,
    h_cand: torch.Tensor,
    prev_delta: torch.Tensor,
    *,
    rho_guard: float = 0.58,
) -> torch.Tensor:
    """Bound pass contraction ``||h_next - h_prev|| / ||prev_delta|| <= rho_guard``."""
    h_prev_f = h_prev.to(dtype=torch.float64)
    step = h_cand.to(dtype=torch.float64) - h_prev_f
    n_prev = torch.linalg.vector_norm(prev_delta.to(dtype=torch.float64), dim=-1, keepdim=True)
    n_step = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
    max_step = float(rho_guard) * n_prev
    need_damp = n_step > max_step
    damp_scale = torch.where(
        n_prev > _RICCATI_ZERO_NORM_EPS,
        max_step / n_step.clamp_min(_RICCATI_ZERO_NORM_EPS),
        torch.zeros_like(n_step),
    )
    scale = torch.where(need_damp, damp_scale, torch.ones_like(n_step))
    return (h_prev_f + step * scale).to(h_cand.dtype)


class HCPreFoldedWorkspaceEntry(nn.Module):
    """Multi-stream Hyper-Connection workspace entry gate for Qwen4 pass ``p >= 1``."""

    entry_a_t: torch.Tensor
    entry_b_t: torch.Tensor
    gs_eff: torch.Tensor
    gm_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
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
        staged = {
            "norm_s.weight": tensors["workspace_entry.norm_s.weight"].float(),
            "norm_a.weight": tensors["workspace_entry.norm_a.weight"].float(),
            "entry_a_t": tensors["workspace_entry.entry_a"].float().t().contiguous(),
            "entry_b_t": tensors["workspace_entry.entry_b"].float().t().contiguous(),
            "gs_eff": torch.tanh(gs),
            "gm_eff": torch.tanh(gm) if delta_rms_match else gm,
            "rms_flag": torch.tensor([1.0 if delta_rms_match else 0.0], dtype=torch.float32),
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(
        self, staged: Sequence[tuple[torch.Tensor, torch.Tensor]], *, dev: torch.device
    ) -> None:
        _commit_staged_buffers(staged, dev=dev)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=_MATCH_EPS)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        delta_eff = _blend_rms_matched_delta(delta, af, self.hc_count, self.rms_flag)
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta_eff
        return out.to(orig_dtype)


class HCPreFoldedCrossPassMixer(nn.Module):
    """Multi-stream Hyper-Connection cross-pass mixer for Qwen4 Core sublayers."""

    mix_a_t: torch.Tensor
    mix_b_t: torch.Tensor
    g_eff: torch.Tensor
    dk_eff: torch.Tensor
    rms_flag: torch.Tensor

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = _MATCH_EPS) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))
        self.has_mixer_slot = False

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
        delta_rms_match: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        pfx = f"core_steps.{step_idx}.mixer."
        if f"{pfx}gamma" not in tensors:
            # Mixers are sparse (loop_config.mixer_layers); stage absence explicitly.
            return None
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = (
                dk
                + tensors[f"{pfx}dkappa_pass"][pi].float()
                + tensors[f"{pfx}dkappa_rem"][ri].float()
            )
        staged = {
            "norm.weight": tensors[f"{pfx}norm.weight"].float(),
            "mix_a_t": tensors[f"{pfx}mix_a"].float().t().contiguous(),
            "mix_b_t": tensors[f"{pfx}mix_b"].float().t().contiguous(),
            "g_eff": torch.tanh(g) if delta_rms_match else g,
            "dk_eff": torch.tanh(dk) if delta_rms_match else dk,
            "rms_flag": torch.tensor([1.0 if delta_rms_match else 0.0], dtype=torch.float32),
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(
        self, staged: Sequence[tuple[torch.Tensor, torch.Tensor]] | None, *, dev: torch.device
    ) -> None:
        if staged is None:
            self.g_eff.zero_()
            self.dk_eff.zero_()
            self.rms_flag.zero_()
            self.has_mixer_slot = False
            return
        _commit_staged_buffers(staged, dev=dev)
        self.has_mixer_slot = True

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        delta_eff = _blend_rms_matched_delta(delta, xf, self.hc_count, self.rms_flag)
        out = xf + self.dk_eff * xf + self.g_eff * delta_eff
        return out.to(orig_dtype)


def _infer_linear_dims(base: nn.Module) -> tuple[int, int]:
    """Return ``(in_features, out_features)`` for a TP=1 ``LinearBase`` or ``nn.Linear``."""
    if isinstance(base, nn.Linear):
        return int(base.in_features), int(base.out_features)
    from vllm.model_executor.layers.linear import LinearBase

    if isinstance(base, LinearBase):
        return int(base.input_size), int(base.output_size)
    raise TypeError(f"Unsupported LoRA base module: {type(base).__name__}")


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen linear layer with pre-folded slice-targeted LoRA deltas."""

    @staticmethod
    def validate_base_slices(
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> tuple[int, int]:
        if not slices:
            raise ValueError("SlicedLoRALinear requires at least one slice")
        in_dim, out_dim = _infer_linear_dims(base)
        parsed: list[tuple[int, int]] = []
        for start, end, a_t, b_eff_t in slices:
            rng = (int(start), int(end))
            if rng[0] < 0 or rng[0] >= rng[1]:
                raise ValueError(f"Invalid slice range {rng}; expected 0 <= start < end")
            if rng[1] > out_dim:
                raise ValueError(f"Slice range {rng} exceeds base output dimension {out_dim}")
            parsed.append(rng)
            if a_t.ndim != 2 or b_eff_t.ndim != 2:
                raise ValueError(
                    f"LoRA slice tensors for {rng} must be 2D, "
                    f"got {tuple(a_t.shape)} and {tuple(b_eff_t.shape)}"
                )
            if a_t.shape[0] != in_dim:
                raise ValueError(
                    f"Slice input feature mismatch for {rng}: expected {in_dim}, "
                    f"got {tuple(a_t.shape)}"
                )
            if a_t.shape[1] == 0 or a_t.shape[1] != b_eff_t.shape[0]:
                raise ValueError(
                    f"LoRA rank mismatch for {rng}: {tuple(a_t.shape)} vs {tuple(b_eff_t.shape)}"
                )
            width = rng[1] - rng[0]
            if b_eff_t.shape[1] != width:
                raise ValueError(
                    f"Slice output width mismatch for {rng}: expected {width}, "
                    f"got {tuple(b_eff_t.shape)}"
                )

        parsed.sort()
        for prev_rng, cur_rng in zip(parsed, parsed[1:]):
            if prev_rng[1] > cur_rng[0]:
                raise ValueError(f"Overlapping slice ranges {prev_rng} and {cur_rng}")
        return in_dim, out_dim

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        in_dim, out_dim = self.validate_base_slices(base, slices)
        self.base = base
        self.fp32_eval = fp32_eval
        self.requires_unquantized_input = True
        self._ranges: list[tuple[int, int]] = []
        self._rank_offsets: list[tuple[int, int]] = []
        r_cursor = 0

        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            r_i = int(a_t.shape[1])
            self._rank_offsets.append((r_cursor, r_cursor + r_i))
            r_cursor += r_i
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_eff_t.contiguous())

        self._n_slices = len(self._ranges)
        self._range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        self._has_fused = False

        a0 = self.get_buffer("a_t_0")
        active_elems = sum(
            (e - s) * (r1 - r0) for (s, e), (r0, r1) in zip(self._ranges, self._rank_offsets)
        )
        zero_bytes = max(0, r_cursor * out_dim - active_elems) * a0.element_size()
        if zero_bytes <= _MAX_FUSED_ZERO_PAD_BYTES:
            self.register_buffer(
                "_fused_a_t",
                torch.empty((in_dim, r_cursor), dtype=a0.dtype, device=a0.device),
                persistent=False,
            )
            self.register_buffer(
                "_fused_b_t",
                torch.zeros((r_cursor, out_dim), dtype=a0.dtype, device=a0.device),
                persistent=False,
            )
            self._has_fused = True
            self._sync_fused_buffers_()

    @torch.no_grad()
    def _sync_fused_buffers_(self) -> None:
        if not self._has_fused or self._fused_b_t.is_meta:
            return
        self._fused_b_t.zero_()
        for idx, ((s0, s1), (r0, r1)) in enumerate(zip(self._ranges, self._rank_offsets)):
            self._fused_a_t[:, r0:r1].copy_(self.get_buffer(f"a_t_{idx}"))
            self._fused_b_t[r0:r1, s0:s1].copy_(self.get_buffer(f"b_t_{idx}"))

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    @torch.no_grad()
    def zero_slices_(self) -> None:
        """Zero all slice LoRA buffers in-place."""
        for idx in range(self._n_slices):
            self.get_buffer(f"a_t_{idx}").zero_()
            self.get_buffer(f"b_t_{idx}").zero_()
        if self._has_fused:
            self._fused_a_t.zero_()
            self._fused_b_t.zero_()

    def validate_slices(
        self,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        if not allow_partial and len(slices) != self._n_slices:
            raise ValueError(f"Slice count mismatch: {len(slices)} != {self._n_slices}")
        seen: set[tuple[int, int]] = set()
        for start, end, a_t, b_eff_t in slices:
            rng = (int(start), int(end))
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in update_slices_")
            seen.add(rng)
            if rng not in self._range_to_idx:
                raise ValueError(f"Slice range {rng} not in pre-allocated topology {self._ranges}")
            idx = self._range_to_idx[rng]
            buf_a = self.get_buffer(f"a_t_{idx}")
            buf_b = self.get_buffer(f"b_t_{idx}")
            if tuple(buf_a.shape) != tuple(a_t.shape) or tuple(buf_b.shape) != tuple(b_eff_t.shape):
                raise ValueError(
                    f"Slice shape mismatch for range {rng}: "
                    f"expected ({tuple(buf_a.shape)}, {tuple(buf_b.shape)}), "
                    f"got ({tuple(a_t.shape)}, {tuple(b_eff_t.shape)})"
                )

    @torch.no_grad()
    def copy_validated_slices_(
        self,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Copy pre-validated slices into live buffers without re-validating or re-zeroing."""
        for start, end, a_t, b_eff_t in slices:
            idx = self._range_to_idx[(int(start), int(end))]
            buf_a = self.get_buffer(f"a_t_{idx}")
            buf_b = self.get_buffer(f"b_t_{idx}")
            buf_a.copy_(a_t.to(device=buf_a.device, dtype=buf_a.dtype))
            buf_b.copy_(b_eff_t.to(device=buf_b.device, dtype=buf_b.dtype))
        self._sync_fused_buffers_()

    @torch.no_grad()
    def update_slices_(
        self,
        slices: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        self.validate_slices(slices, allow_partial=allow_partial)
        if allow_partial:
            self.zero_slices_()
        self.copy_validated_slices_(slices)

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        out, bias = res if isinstance(res, tuple) else (res, None)
        if out.numel() == 0:
            return res

        if not self.fp32_eval and self._has_fused:
            x2d = x.reshape(-1, x.shape[-1])
            low_rank = torch.mm(x2d, self._fused_a_t.to(x2d.dtype))
            delta = torch.mm(low_rank, self._fused_b_t.to(x2d.dtype)).reshape_as(out)
            out = out + delta
        else:
            out = out.clone()
            for idx in range(self._n_slices):
                start, end = self._ranges[idx]
                a_t = self.get_buffer(f"a_t_{idx}")
                b_t = self.get_buffer(f"b_t_{idx}")
                if self.fp32_eval:
                    delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
                else:
                    delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
                out[..., start:end] = out[..., start:end] + delta
        return (out, bias) if isinstance(res, tuple) else out


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    pass_indices: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.bfloat16,
    max_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load ``(lora_a, lora_b)`` and fold per-pass gating into ``b_eff_t``."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    kp = f"{key_prefix}.pass_delta"
    kr = f"{key_prefix}.rem_delta"
    if ka not in tensors and kb not in tensors and kp not in tensors and kr not in tensors:
        return None
    a = tensors[ka].float()
    b = tensors[kb].float()
    rank = a.shape[0]
    scale = (
        (lora_alpha / float(rank))
        if (rank > 0 and lora_alpha > 0.0)
        else (1.0 if rank > 0 else 0.0)
    )

    gate = torch.ones(rank, dtype=torch.float32)
    if pass_indices is not None:
        p_idx, rem_idx = pass_indices
        ns = tensors[kp].shape[0]
        pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
        gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


@torch.no_grad()
def zero_loop_modules(
    workspace_entries: Sequence[HCPreFoldedWorkspaceEntry],
    cross_pass_mixers: Sequence[Sequence[HCPreFoldedCrossPassMixer]],
    loop_pass_layers: Sequence[Sequence[nn.Module]],
    coda_layers: Sequence[nn.Module],
    *,
    residual_gates: Sequence[ResidualGate] = (),
) -> None:
    """Zero all pre-allocated adapter buffers in-place without mutating module topology."""
    for we in workspace_entries:
        we.gs_eff.zero_()
        we.gm_eff.zero_()
        we.rms_flag.zero_()
    for gm in residual_gates:
        gm.gate.zero_()
    for pass_mixers in cross_pass_mixers:
        for mx in pass_mixers:
            mx.g_eff.zero_()
            mx.dk_eff.zero_()
            mx.rms_flag.zero_()
            mx.has_mixer_slot = False
    for layer_seq in (*loop_pass_layers, coda_layers):
        for lyr in layer_seq:
            for mod in lyr.modules():
                if isinstance(mod, SlicedLoRALinear):
                    mod.zero_slices_()
