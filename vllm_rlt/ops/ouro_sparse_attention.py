"""One-token Ouro decode over borrowed [pages, Hkv, page_size, 2*D] LBNHC KV.

Lengths include the query. Only scores below the live length and positions
below the selected count are defined. Empty rows yield zero attention and -inf LSE.
"""

import math
from typing import NamedTuple

import torch
import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]
from torch import Tensor


class SplitWorkspace:
    """One model stream reuses score and reduction scratch across all layers."""

    def __init__(self, scores, lse, dim, splits):
        self.scores, self.lse, self.splits = scores, lse, splits
        rows, heads, _ = scores.shape
        self.sums = scores.new_empty(rows * heads * splits)
        self.maxima = torch.empty_like(self.sums)
        self.acc = scores.new_empty((self.sums.numel(), dim))


class ReferenceLayer(NamedTuple):
    """Borrowed per-layer views, with slot stride measured in layers."""

    slots: Tensor
    positions: Tensor
    counts: Tensor
    mass: Tensor
    background: Tensor


@triton.jit
def _partials(
    Q,
    KV,
    Table,
    Lengths,
    Positions,
    Counts,
    Scores,
    LSE,
    Acc,
    Maxima,
    Sums,
    scale,
    Slots,
    LAYERS: tl.constexpr,
    PAD_SLOT: tl.constexpr,
    SQ_R: tl.constexpr,
    SQ_H: tl.constexpr,
    SQ_D: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    ST: tl.constexpr,
    SC: tl.constexpr,
    BT_R: tl.constexpr,
    BT_C: tl.constexpr,
    PAGES: tl.constexpr,
    COLS: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    MODE: tl.constexpr,
):
    # MODE is compile-time so stats never loads Q/K, and capture never loads S.
    row = tl.program_id(0)
    split = tl.program_id(1)
    r, h = row // H, row % H
    d = tl.arange(0, D)
    length = tl.minimum(tl.load(Lengths + r), COLS * N)
    slot = tl.load(Slots + r)
    length = tl.where(slot == PAD_SLOT, 0, length)
    ref = slot * LAYERS
    if MODE == "capture":
        end = tl.minimum(length, WIDTH)
    else:
        end = tl.minimum(tl.load(Counts + ref), K)
    if MODE == "stats":
        length = tl.minimum(length, WIDTH)
        lse = tl.load(LSE + row)
        # All-masked rows have -inf LSE. Keep exp(-inf) well defined.
        lse = tl.where(lse == -float("inf"), 0.0, lse)
    else:
        q = tl.load(Q + r * SQ_R + h * SQ_H + d * SQ_D).to(tl.float32)

    acc = tl.full((D,), 0, tl.float32)
    m = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0, tl.float32)
    for start in range(split * TILE, end, TILE * SPLITS):
        idx = start + tl.arange(0, TILE)
        if MODE == "capture":
            pos = idx
        else:
            pos = tl.load(Positions + ((ref * H + h).to(tl.int64) * K + idx), idx < end, -1)
        valid = (idx < end) & (pos >= 0) & (pos < length)
        page = tl.load(Table + r * BT_R + (pos // N) * BT_C, valid, -1)
        valid = valid & (page >= 0) & (page < PAGES)
        base = page.to(tl.int64) * SB + (h // GROUP).to(tl.int64) * SH + (pos % N).to(tl.int64) * ST
        ptr = KV + base[:, None] + d[None, :] * SC
        if MODE == "stats":
            s = tl.load(Scores + row * WIDTH + pos, valid, -float("inf"))
            p = tl.exp(s - lse)
        else:
            keys = tl.load(ptr, valid[:, None], 0).to(tl.float32)
            # Vector reductions, no tensor-core downcast of QK or probabilities.
            s = tl.sum(keys * q[None, :], 1) * scale
            s = tl.where(valid, s, -float("inf"))
            if MODE == "capture":
                tl.store(Scores + row * WIDTH + idx, s, idx < end)
            new_m = tl.maximum(m, tl.max(s, 0))
            safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            alpha = tl.exp(m - safe_m)
            p = tl.exp(s - safe_m)
            acc *= alpha
            total *= alpha
            m = new_m

        values = tl.load(ptr + D * SC, valid[:, None], 0).to(tl.float32)
        total += tl.sum(p, 0)
        acc += tl.sum(p[:, None] * values, 0)

    part = row * SPLITS + split
    tl.store(Acc + part * D + d, acc)
    tl.store(Sums + part, total)
    if MODE != "stats":
        tl.store(Maxima + part, m)


@triton.jit
def _merge(
    Acc,
    Maxima,
    Sums,
    Out,
    LSE,
    Mass,
    Background,
    Ref,
    Slots,
    H: tl.constexpr,
    LAYERS: tl.constexpr,
    PAD_SLOT: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    part = row * SPLITS + split
    d = tl.arange(0, D)
    offset = row * D + d
    if MODE != "capture":
        slot = tl.load(Slots + row // H)
        if MODE == "stats":
            if slot == PAD_SLOT:
                return
        ref_row = slot * LAYERS * H + row % H
    acc = tl.load(Acc + part[:, None] * D + d[None, :])
    sums = tl.load(Sums + part)
    if MODE == "stats":
        ref = tl.load(Ref + offset).to(tl.float32)
        tl.store(Mass + ref_row, tl.sum(sums, 0))
        tl.store(Background + ref_row * D + d, ref - tl.sum(acc, 0))
    else:
        maxima = tl.load(Maxima + part)
        maximum = tl.max(maxima, 0)
        weight = tl.exp(maxima - tl.where(maximum == -float("inf"), 0.0, maximum))
        total = tl.sum(sums * weight, 0)
        denom = tl.where(total > 0, total, 1.0)
        result = tl.sum(acc * weight[:, None], 0) / denom
        if MODE == "capture":
            tl.store(LSE + row, maximum + tl.log(denom))
        else:
            result = tl.load(Background + ref_row * D + d) + tl.load(Mass + ref_row) * result
        tl.store(Out + offset, result)


@triton.jit
def _ordered_key(x):
    bits = x.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    return bits.to(tl.uint32) ^ tl.where(bits < 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)


@triton.jit
def _radix_select(
    Scores,
    Lengths,
    Counts,
    Positions,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYERS: tl.constexpr,
    Slots,
    PAD_SLOT: tl.constexpr,
):
    row = tl.program_id(0)
    r = row // H
    slot = tl.load(Slots + r)
    # Warmup rows may have nonzero lengths and share a read-only pad slot.
    if slot == PAD_SLOT:
        return
    ref = slot * LAYERS
    n = tl.maximum(0, tl.minimum(tl.load(Lengths + r), WIDTH))
    count = tl.minimum(tl.ceil(n * tl.full((), RATIO, tl.float64)).to(tl.int32), K)
    if row % H == 0:
        tl.store(Counts + ref, count)
    if count == 0:
        return
    # One program per head. Rank is one-based within the surviving prefix.
    rank = count
    prefix = tl.full((), 0, tl.uint32)
    mask = tl.full((), 0, tl.uint32)
    bins = tl.arange(0, 256)
    for byte in tl.static_range(4):
        shift = 24 - 8 * byte
        hist = tl.full((256,), 0, tl.int32)
        for start in range(0, n, BLOCK):
            pos = start + tl.arange(0, BLOCK)
            x = tl.load(Scores + row * WIDTH + pos, pos < n, 0)
            key = _ordered_key(x)
            digit = ((key >> shift) & 255).to(tl.int32)
            hist += tl.histogram(255 - digit, 256, mask=(pos < n) & ((key & mask) == prefix))
        inclusive = tl.cumsum(hist, 0)
        winner = (inclusive >= rank) & (inclusive - hist < rank)
        digit_value = tl.sum(tl.where(winner, 255 - bins, 0), 0)
        rank -= tl.sum(tl.where(winner, inclusive - hist, 0), 0)
        prefix = prefix | (digit_value.to(tl.uint32) << shift)
        mask = mask | (tl.full((), 255, tl.uint32) << shift)

    # rank now counts precisely the ties to keep. Only the first rank positions
    # equal to tau fit after all strictly greater keys, including across tiles.
    above = tl.full((), 0, tl.int32)
    tied = count - rank
    for start in range(0, n, BLOCK):
        pos = start + tl.arange(0, BLOCK)
        x = tl.load(Scores + row * WIDTH + pos, pos < n, 0)
        key = _ordered_key(x)
        gt = ((pos < n) & (key > prefix)).to(tl.int32)
        eq = ((pos < n) & (key == prefix)).to(tl.int32)
        dst = tl.where(gt != 0, above + tl.cumsum(gt, 0), tied + tl.cumsum(eq, 0)) - 1
        # Consumers reduce a set. Write directly into the owning token's slot.
        dest = (ref * H + row % H).to(tl.int64) * K
        keep = ((gt | eq) != 0) & (dst >= 0) & (dst < count)
        tl.store(Positions + dest + dst, pos, keep)
        above += tl.sum(gt, 0)
        tied += tl.sum(eq, 0)


def _split_kv(
    mode: str,
    q: Tensor,
    kv: Tensor,
    table: Tensor,
    lengths: Tensor,
    ref: ReferenceLayer,
    workspace: SplitWorkspace,
    scale: float | None,
) -> Tensor:
    rows, heads, dim = q.shape
    pages, hkv, block_size, content = kv.shape
    if not (
        hkv and heads % hkv == 0 and block_size > 0 and block_size % 16 == 0 and content == 2 * dim
    ):
        raise ValueError("expected LBNHC [pages, Hkv, multiple of 16, 2D] and Hq % Hkv == 0")
    if kv.device != q.device or kv.dtype != q.dtype or q.dtype != torch.bfloat16:
        raise ValueError("expected BF16 query and KV on the same device")
    if (
        table.ndim != 2
        or table.shape[0] != rows
        or table.dtype != torch.int32
        or table.device != q.device
    ):
        raise ValueError("expected int32 block table [rows, columns] on the query device")
    for meta in (lengths, ref.slots):
        if (
            meta.shape != (rows,)
            or meta.dtype != torch.int32
            or meta.device != q.device
            or not meta.is_contiguous()
        ):
            raise ValueError("expected contiguous int32 lengths and slots on the query device")
    scores, lse, splits = workspace.scores, workspace.lse, workspace.splits
    width = scores.shape[-1]
    if (
        not 0 < width <= table.shape[1] * block_size
        or scores.shape[0] < rows
        or scores.shape[1] != heads
        or scores.device != q.device
        or workspace.acc.shape[1] != dim
        or dim <= 0
        or dim & (dim - 1)
        or splits <= 0
        or splits & (splits - 1)
    ):
        raise ValueError("incompatible Split-KV workspace or block table capacity")
    layers, pad_slot = ref.counts.stride(0), ref.counts.shape[0] - 1
    acc, maxima, sums = workspace.acc, workspace.maxima, workspace.sums
    _partials[(rows * heads, splits)](
        q,
        kv,
        table,
        lengths,
        ref.positions,
        ref.counts,
        scores,
        lse,
        acc,
        maxima,
        sums,
        scale if scale is not None else 1 / math.sqrt(dim),
        ref.slots,
        layers,
        pad_slot,
        *q.stride(),
        *kv.stride(),
        *table.stride(),
        pages,
        table.shape[1],
        block_size,
        heads,
        heads // hkv,
        dim,
        width,
        ref.positions.shape[-1],
        splits,
        32,
        mode,
    )
    # Stats reads the contiguous BF16 capture output without replacing it.
    out = q if mode == "stats" else q.new_empty(q.shape)
    _merge[(rows * heads,)](
        acc,
        maxima,
        sums,
        out,
        lse,
        ref.mass,
        ref.background,
        q,
        ref.slots,
        heads,
        layers,
        pad_slot,
        dim,
        splits,
        mode,
    )
    return out


def pass2_capture_attention(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    reference: ReferenceLayer,
    workspace: SplitWorkspace,
    *,
    ratio: float,
    scale: float | None = None,
) -> Tensor:
    """Capture dense attention, then retain ceil(length * ratio) positions per head.

    Equal scores prefer earlier positions. Subtract the selected contribution
    from the rounded BF16 output to form the persistent FP32 background.
    """
    args = (kv_cache, block_table, seq_lens, reference, workspace, scale)
    out = _split_kv("capture", q, *args)
    rows, heads, _ = q.shape
    width = workspace.scores.shape[-1]
    _radix_select[(rows * heads,)](
        workspace.scores,
        seq_lens,
        reference.counts,
        reference.positions,
        heads,
        width,
        reference.positions.shape[-1],
        ratio,
        min(4096, max(256, triton.next_power_of_2(width))),
        reference.counts.stride(0),
        reference.slots,
        reference.counts.shape[0] - 1,
        num_warps=8,
    )
    return _split_kv("stats", out, *args)


def sparse_paged_attention(
    q: Tensor,
    kv_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    reference: ReferenceLayer,
    workspace: SplitWorkspace,
    *,
    scale: float | None = None,
) -> Tensor:
    """Compute BF16 background + mass * local attention, even at full retention."""
    return _split_kv("sparse", q, kv_cache, block_table, seq_lens, reference, workspace, scale)
