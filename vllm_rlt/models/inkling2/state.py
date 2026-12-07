"""Store and route Inkling activations between loop operations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch
from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.worker.loop_execution import LoopStateStore


@dataclass(slots=True)
class _InklingState:
    """Attention inputs and residual stack at a loop handoff."""

    stack: torch.Tensor
    prelude: torch.Tensor
    inputs: torch.Tensor
    bank: torch.Tensor | None
    prelude_blocks: int
    num_blocks: int
    uses_graph_stack: bool = False
    frame: _InklingState | None = None
    frame_start: int = 0
    live_tokens: int | None = None

    def slice_rows(self, start: int, end: int, *, copy: bool = True) -> _InklingState:
        stack = self.stack[:, start:end]
        prelude = self.prelude[start:end]
        inputs = self.inputs[:, start:end]
        bank = None if self.bank is None else self.bank[:, start:end]
        if copy:
            stack, prelude, inputs = stack.clone(), prelude.clone(), inputs.clone()
            bank = None if bank is None else bank.clone()
        return _InklingState(
            stack,
            prelude,
            inputs,
            bank,
            self.prelude_blocks,
            self.num_blocks,
        )

    def store_rows(
        self,
        spans: tuple[LoopSpan, ...],
        store: LoopStateStore,
        *,
        copy: bool = True,
        keep_frame: bool = False,
    ) -> None:
        start = 0
        for span in spans:
            end = start + span.token_count
            row = self.slice_rows(start, end, copy=copy)
            if keep_frame:
                row.frame = self
                row.frame_start = start
            store.setdefault(span.request_id, {})[span.token_start] = row
            start = end
        if keep_frame:
            self.live_tokens = start

    def store_draft_rows(self, spans: tuple[LoopSpan, ...], store: LoopStateStore) -> None:
        if len(spans) == 1:
            self.store_rows(spans, store)
            return
        # The continuing CORE mutates its stack, and graph replay can replace
        # the buffers. One owned snapshot serves all rows of this draft CODA.
        live = sum(span.token_count for span in spans)
        snapshot = self.slice_rows(0, live)
        snapshot.store_rows(spans, store, copy=False, keep_frame=True)

    def select_rows(self, indices: torch.Tensor, padded_tokens: int | None = None) -> _InklingState:
        return _InklingState(
            *gather_state_rows(
                self.stack,
                self.prelude,
                self.inputs,
                self.bank,
                indices,
                self.num_blocks + 1,
                padded_tokens,
            ),
            self.prelude_blocks,
            self.num_blocks,
        )

    @classmethod
    def concatenate(
        cls,
        states: Sequence[_InklingState],
        padded_tokens: int | None = None,
        zero_storage: dict[torch.dtype, torch.Tensor] | None = None,
    ) -> _InklingState:
        first = states[0]
        actual = sum(state.stack.shape[1] for state in states)
        tokens = actual if padded_tokens is None else padded_tokens
        padding = tokens - actual
        if len(states) == 1 and padding == 0:
            first.stack = first.stack.contiguous()
            first.inputs = first.inputs.contiguous()
            if first.bank is not None:
                first.bank = first.bank.contiguous()
            return first

        def join(
            tensors: list[torch.Tensor], dim: int, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            if padding:
                prototype = tensors[0]
                shape = list(prototype.shape)
                shape[dim] = padding
                size = prototype.numel() // prototype.shape[dim] * padding
                assert zero_storage is not None
                zeros = zero_storage.get(prototype.dtype)
                if zeros is None or zeros.numel() < size:
                    capacity = 1 << (size - 1).bit_length()
                    zeros = zero_storage[prototype.dtype] = prototype.new_zeros(capacity)
                tensors.append(zeros[:size].view(shape))
            return torch.cat(tensors, dim=dim, out=out)

        # The graph expects room for later blocks. Only the blocks produced by
        # the previous operation will be read by the next one.
        stack = first.stack.new_empty((first.stack.shape[0], tokens, first.stack.shape[2]))
        live = first.num_blocks + 1
        join([state.stack[:live] for state in states], 1, out=stack[:live])
        return cls(
            stack,
            join([state.prelude for state in states], 0),
            join([state.inputs for state in states], 1),
            # One batch shares a single layout, including whether the bank is present.
            None if first.bank is None else join([state.bank for state in states], 1),  # type: ignore[misc]
            first.prelude_blocks,
            first.num_blocks,
        )


@dataclass(slots=True)
class _InklingStateSlot:
    state: _InklingState
    index: int

    def get_row_state(self, *, copy: bool = True) -> _InklingState:
        return self.state.slice_rows(self.index, self.index + 1, copy=copy)


DecodeStateLayout = tuple[int, int, int, torch.dtype, tuple[int, torch.dtype] | None]
SlotOwners = dict[int, tuple[str, int]]


class _InklingDecodeStatePool:
    """Own decode rows at MRv2 request slots for each intermediate state layout."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.layouts: dict[DecodeStateLayout, tuple[_InklingState, SlotOwners]] = {}

    def store(
        self,
        source: _InklingState,
        spans: tuple[LoopSpan, ...],
        store: LoopStateStore,
        slots: Iterable[int],
        indices: torch.Tensor,
    ) -> None:
        layout = (
            source.prelude_blocks,
            source.num_blocks,
            source.inputs.shape[0],
            source.inputs.dtype,
            None if source.bank is None else (source.bank.shape[0], source.bank.dtype),
        )
        entry = self.layouts.get(layout)
        if entry is None:
            target = _InklingState(
                source.stack.new_empty(
                    (source.stack.shape[0], self.capacity, source.stack.shape[2])
                ),
                source.prelude.new_empty((self.capacity, source.prelude.shape[1])),
                source.inputs.new_empty(
                    (source.inputs.shape[0], self.capacity, source.inputs.shape[2])
                ),
                None
                if source.bank is None
                else source.bank.new_empty(
                    (source.bank.shape[0], self.capacity, source.bank.shape[2])
                ),
                source.prelude_blocks,
                source.num_blocks,
            )
            owners: SlotOwners = {}
            entry = target, owners
            self.layouts[layout] = entry
        target, owners = entry
        for span, slot in zip(spans, slots, strict=True):
            key = (span.request_id, span.token_start)
            old = owners.get(slot)
            if old is not None and old != key:
                positions = store.get(old[0], {})
                existing = positions.get(old[1])
                if isinstance(existing, _InklingStateSlot) and existing.state is target:
                    # An older position can still be live with an async lookahead.
                    positions[old[1]] = target.slice_rows(slot, slot + 1)
            owners[slot] = key
            store.setdefault(span.request_id, {})[span.token_start] = _InklingStateSlot(
                target, slot
            )
        store_state_rows(
            (target.stack, target.prelude, target.inputs, target.bank),
            (source.stack, source.prelude, source.inputs, source.bank),
            indices,
            source.num_blocks + 1,
        )


@dataclass(slots=True)
class _InklingBatchState:
    state: _InklingState
    spans: tuple[LoopSpan, ...]
    store: LoopStateStore
    pool: _InklingDecodeStatePool | None = None
    slots: tuple[int, ...] = ()
    indices: torch.Tensor | None = None

    @torch.inference_mode()
    def unpack(self) -> None:
        # Keep the live stack before replay can overwrite it. Store views in
        # physical batch order, excluding padding rows.
        if self.pool is not None:
            assert self.indices is not None
            self.pool.store(self.state, self.spans, self.store, self.slots, self.indices)
            return
        if self.state.uses_graph_stack:
            stack = torch.empty_like(self.state.stack)
            live = self.state.num_blocks + 1
            stack[:live].copy_(self.state.stack[:live])
            self.state.stack = stack
            self.state.uses_graph_stack = False
        self.state.store_rows(self.spans, self.store, copy=False)


@triton.jit(
    do_not_specialize=[
        "live",
        "first_tokens_stride",
        "first_stream_stride",
        "later_tokens_stride",
        "later_stream_stride",
        "out_stream_stride",
    ]
)
def _pack_core_inputs(
    First,
    Later,
    Routes,
    Weight,
    Out,
    live,
    first_tokens_stride,
    first_stream_stride,
    later_tokens_stride,
    later_stream_stride,
    out_stream_stride,
    norm_stride: tl.constexpr,
    hidden: tl.constexpr,
    eps: tl.constexpr,
    normalize_first: tl.constexpr,
    first_is_full: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    cols = tl.arange(0, tile)
    values = tl.full((tile,), 0, tl.float32)
    if row < live:
        route = tl.load(Routes + row)
        if route >= 0:
            later_src = Later + stream * later_stream_stride + route * later_tokens_stride
            values = tl.load(later_src + cols, cols < hidden, other=0).to(tl.float32)
        else:
            first_row = row if first_is_full else -route - 1
            first_src = First + stream * first_stream_stride + first_row * first_tokens_stride
            values = tl.load(first_src + cols, cols < hidden, other=0).to(tl.float32)
            if normalize_first:
                norm = tl.load(Weight + stream * norm_stride + cols, cols < hidden, other=0)
                inv_rms = rsqrt(tl.div_rn(tl.sum(values * values), hidden) + eps)
                values = (values * inv_rms) * norm
    tl.store(Out + stream * out_stream_stride + row * hidden + cols, values, cols < hidden)


def pack_core_inputs(out, first, later, routes, live, norm, *, normalize_first, first_is_full):
    """Place the first and later pass inputs in the physical batch order."""
    streams, width, hidden = out.shape
    first = out if first is None else first.expand(streams, -1, -1)
    later = out if later is None else later
    tile = triton.next_power_of_2(hidden)
    _pack_core_inputs[(width, streams)](
        first,
        later,
        routes,
        norm.weight,
        out,
        live,
        first.stride(1),
        first.stride(0),
        later.stride(1),
        later.stride(0),
        out.stride(0),
        norm.weight.stride(0) if norm.weight.shape[0] > 1 else 0,
        hidden,
        norm.eps,
        normalize_first,
        first_is_full,
        tile,
        num_warps=min(max(tile // 512, 1), 16),
    )


@dataclass(slots=True)
class CoreRoutes:
    spans: tuple[list[LoopSpan], list[LoopSpan]]
    lengths: tuple[int, int]
    offsets: torch.Tensor


def prepare_routes(spans: Iterable[LoopSpan], device: torch.device) -> CoreRoutes:
    requests: tuple[list[LoopSpan], list[LoopSpan]] = ([], [])
    lengths = [0, 0]
    offsets: list[int] = []
    source = 0
    for span in spans:
        lane = int(span.last_core)
        destination = lengths[lane]
        offsets.extend((source, destination, lane))
        requests[lane].append(span)
        source += span.token_count
        lengths[lane] += span.token_count
    return CoreRoutes(
        requests,
        (lengths[0], lengths[1]),
        async_tensor_h2d(offsets, device=device, dtype=torch.int32),
    )


# Batch row counts and strides only affect offsets and masks. Reuse the
# compiled kernel when traffic changes the split or graph padding.
@triton.jit(
    do_not_specialize=[
        "actual",
        "continuing",
        "continue_width",
        "terminal",
        "src_stack_stride",
        "src_terminal_stride",
        "src_continuation_stride",
    ]
)
def _route_live_rows(
    SourceStack,
    SourcePrelude,
    SourceTerminal,
    SourceContinuation,
    SeqIdx,
    Routes,
    ContinueStack,
    ContinuePrelude,
    ContinueInputs,
    Bank,
    TerminalStack,
    TerminalPrelude,
    TerminalInputs,
    actual: tl.int32,
    continuing: tl.int32,
    continue_width: tl.int32,
    terminal: tl.int32,
    H: tl.constexpr,
    stack_blocks: tl.constexpr,
    prelude_blocks: tl.constexpr,
    completed: tl.constexpr,
    terminal_queries: tl.constexpr,
    previous_queries: tl.constexpr,
    src_stack_stride: tl.int32,
    src_terminal_stride: tl.int32,
    src_continuation_stride: tl.int32,
    tile: tl.constexpr,
):
    x = tl.program_id(0) * tile + tl.arange(0, tile)
    field = tl.program_id(1)
    valid = x < actual * H
    row = x // H
    req = tl.load(SeqIdx + row, valid, other=0)
    start = tl.load(Routes + 3 * req, valid, other=0)
    offset = tl.load(Routes + 3 * req + 1, valid, other=0)
    final = tl.load(Routes + 3 * req + 2, valid, other=0) != 0
    dst = (row - start + offset) * H + x % H
    to_coda = valid & final
    to_core = valid & ~final
    pad_dst = x - actual * H + continuing * H
    pad_core = ~valid & (pad_dst < continue_width * H)

    if field <= completed:
        old = tl.load(SourceStack + field * src_stack_stride + x, valid, other=0)
        tl.store(TerminalStack + field * terminal * H + dst, old, to_coda)
        if field <= prelude_blocks:
            if field == prelude_blocks:
                old = tl.load(SourcePrelude + x, to_core, other=0)
            tl.store(ContinueStack + field * continue_width * H + dst, old, to_core)
            tl.store(ContinueStack + field * continue_width * H + pad_dst, 0, pad_core)
        else:
            bank_block = field - prelude_blocks - 1
            tl.store(Bank + bank_block * continue_width * H + dst, old, to_core)
            tl.store(Bank + bank_block * continue_width * H + pad_dst, 0, pad_core)
    elif field == stack_blocks:
        saved = tl.load(SourcePrelude + x, valid, other=0)
        tl.store(TerminalPrelude + dst, saved, to_coda)
        tl.store(ContinuePrelude + dst, saved, to_core)
        tl.store(ContinuePrelude + pad_dst, 0, pad_core)
    elif field > stack_blocks:
        query = field - stack_blocks - 1
        if query < terminal_queries:
            terminal_value = tl.load(
                SourceTerminal + query * src_terminal_stride + x, to_coda, other=0
            )
            tl.store(TerminalInputs + query * terminal * H + dst, terminal_value, to_coda)
        if previous_queries and query < previous_queries:
            continuation_value = tl.load(
                SourceContinuation + query * src_continuation_stride + x, to_core, other=0
            )
            tl.store(ContinueInputs + query * continue_width * H + dst, continuation_value, to_core)
            tl.store(ContinueInputs + query * continue_width * H + pad_dst, 0, pad_core)


def route_live_rows(state, blocks, inputs, routes, seq_idx, continue_width=None):
    continuing, terminal = routes.lengths
    continue_width = continue_width or continuing
    capacity, _, hidden = state.stack.shape
    previous_inputs = state.inputs if state.bank is not None else None
    previous_queries = previous_inputs.shape[0] if previous_inputs is not None else 0
    cont_stack = state.stack.new_empty((capacity, continue_width, hidden))
    term_stack = state.stack.new_empty((capacity, terminal, hidden))
    cont_prelude = state.prelude.new_empty((continue_width, hidden))
    term_prelude = state.prelude.new_empty((terminal, hidden))
    term_inputs = inputs.new_empty((inputs.shape[0], terminal, hidden))
    cont_inputs = (
        previous_inputs.new_empty((previous_queries, continue_width, hidden))
        if previous_inputs is not None
        else None
    )
    bank = state.stack.new_empty((blocks - state.prelude_blocks, continue_width, hidden))
    tile = 2048
    _route_live_rows[
        (
            triton.cdiv((continue_width + terminal) * hidden, tile),
            capacity + 1 + max(inputs.shape[0], previous_queries),
        )
    ](
        state.stack,
        state.prelude,
        inputs,
        previous_inputs if previous_inputs is not None else inputs,
        seq_idx,
        routes.offsets,
        cont_stack,
        cont_prelude,
        cont_inputs if cont_inputs is not None else term_inputs,
        bank,
        term_stack,
        term_prelude,
        term_inputs,
        continuing + terminal,
        continuing,
        continue_width,
        terminal,
        hidden,
        capacity,
        state.prelude_blocks,
        blocks,
        inputs.shape[0],
        previous_queries,
        state.stack.stride(0),
        inputs.stride(0),
        previous_inputs.stride(0) if previous_inputs is not None else 0,
        tile,
    )
    return cont_stack, cont_prelude, cont_inputs, bank, term_stack, term_prelude, term_inputs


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
