"""Move Inkling decode state between batch rows and persistent request slots."""

from typing import TypeVar

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _move_field(Dst, Src, lane, src_row, dst_row, column, read, write, src_s, dst_s):
    src = Src + lane * src_s[0] + src_row * src_s[1] + column
    dst = Dst + lane * dst_s[0] + dst_row * dst_s[1] + column
    values = tl.load(src, read, other=0)
    tl.store(dst, values, write)


@triton.jit(do_not_specialize=["live_rows", "width", "src_strides", "dst_strides"])
def _move_decode_state(
    SrcStack,
    SrcPrelude,
    SrcInputs,
    SrcBank,
    DstStack,
    DstPrelude,
    DstInputs,
    DstBank,
    Indices,
    live_rows,
    width,
    src_strides,
    dst_strides,
    hidden: tl.constexpr,
    blocks: tl.constexpr,
    queries: tl.constexpr,
    bank_blocks: tl.constexpr,
    scatter: tl.constexpr,
    tile: tl.constexpr,
):
    field = tl.program_id(1)
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = offset // hidden
    column = offset % hidden
    live = row < live_rows
    index = tl.load(Indices + row, live, other=0)
    if scatter:
        src_row, dst_row = row, index
        write = live
    else:
        src_row, dst_row = index, row
        write = row < width

    if field < blocks:
        _move_field(
            DstStack,
            SrcStack,
            field,
            src_row,
            dst_row,
            column,
            live,
            write,
            src_strides[0],
            dst_strides[0],
        )
    elif field == blocks:
        _move_field(
            DstPrelude,
            SrcPrelude,
            0,
            src_row,
            dst_row,
            column,
            live,
            write,
            src_strides[1],
            dst_strides[1],
        )
    elif field < blocks + 1 + queries:
        _move_field(
            DstInputs,
            SrcInputs,
            field - blocks - 1,
            src_row,
            dst_row,
            column,
            live,
            write,
            src_strides[2],
            dst_strides[2],
        )
    elif bank_blocks:
        _move_field(
            DstBank,
            SrcBank,
            field - blocks - 1 - queries,
            src_row,
            dst_row,
            column,
            live,
            write,
            src_strides[3],
            dst_strides[3],
        )


def _can_fuse(fields, indices):
    return (
        indices.is_cuda
        and indices.is_contiguous()
        and all(tensor is None or tensor.stride(-1) == 1 for tensor in fields)
    )


def _strides(tensor):
    if tensor is None:
        return 0, 0
    if tensor.ndim == 2:
        return 0, tensor.stride(0)
    return tensor.stride(0), tensor.stride(1)


def _launch(source, target, indices, blocks, width, *, scatter):
    stack, _, inputs, bank = source
    queries = 0 if inputs is None else inputs.shape[0]
    bank_blocks = 0 if bank is None else bank.shape[0]
    hidden = stack.shape[-1]
    tile = 1024

    sources = tuple(stack if tensor is None else tensor for tensor in source)
    targets = tuple(target[0] if tensor is None else tensor for tensor in target)
    _move_decode_state[(triton.cdiv(width * hidden, tile), blocks + 1 + queries + bank_blocks)](
        *sources,
        *targets,
        indices,
        indices.numel(),
        width,
        tuple(map(_strides, source)),
        tuple(map(_strides, target)),
        hidden,
        blocks,
        queries,
        bank_blocks,
        scatter,
        tile,
    )


StateInputs = TypeVar("StateInputs", bound=torch.Tensor | None)


def gather_state_rows(
    stack: torch.Tensor,
    prelude: torch.Tensor,
    inputs: StateInputs,
    bank: torch.Tensor | None,
    indices: torch.Tensor,
    blocks: int,
    padded_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, StateInputs, torch.Tensor | None]:
    """Read the live state fields in physical batch order, zeroing padded rows."""
    live = indices.numel()
    width = padded_tokens or live
    source = stack, prelude, inputs, bank
    if live and _can_fuse(source, indices):
        target = tuple(
            None
            if tensor is None
            else tensor.new_empty((*tensor.shape[:-2], width, tensor.shape[-1]))
            for tensor in source
        )
        _launch(source, target, indices, blocks, width, scatter=False)
        return target  # type: ignore[return-value]

    def gather(tensor):
        if tensor is None:
            return None
        rows = tensor.index_select(tensor.ndim - 2, indices)
        return torch.nn.functional.pad(rows, (0, 0, 0, width - live)) if width > live else rows

    return tuple(gather(tensor) for tensor in source)  # type: ignore[return-value]


def store_state_rows(target, source, indices, blocks):
    """Write all live state fields to the request slots in one launch."""
    live = indices.numel()
    if live and _can_fuse((*source, *target), indices):
        _launch(source, target, indices, blocks, live, scatter=True)
        return

    stack, prelude, inputs, bank = source
    dst_stack, dst_prelude, dst_inputs, dst_bank = target
    dst_stack[:blocks].index_copy_(1, indices, stack[:blocks, :live])
    dst_prelude.index_copy_(0, indices, prelude[:live])
    dst_inputs.index_copy_(1, indices, inputs[:, :live])
    if dst_bank is not None:
        dst_bank.index_copy_(1, indices, bank[:, :live])
