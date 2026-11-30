"""Copy the live rows of a merged CORE to its two continuation layouts."""

from dataclasses import dataclass

import torch
from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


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
    spans: tuple[list, list]
    lengths: tuple[int, int]
    offsets: torch.Tensor


def prepare_routes(spans, device):
    requests = ([], [])
    lengths = [0, 0]
    offsets = []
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
        tuple(lengths),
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
