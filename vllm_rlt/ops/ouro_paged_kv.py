"""Ouro's four-pass, affine G64 INT4 page codec and paged attention."""

import torch
import triton
import triton.language as tl

DIM = 128
HEADS = 16
PASSES = 4
TILE = 64

ELEMENTS = TILE * DIM
BASE_BYTES = 2 * ELEMENTS
PARAM_BYTES = 2 * DIM * 2
BF16_PAGE_BYTES = 2 * HEADS * PASSES * BASE_BYTES
PACKED_PAGE_BYTES = 2 * HEADS * (BASE_BYTES + (PASSES - 1) * (ELEMENTS // 2 + PARAM_BYTES))

_DIM = tl.constexpr(DIM)
_TILE = tl.constexpr(TILE)
_HEADS = tl.constexpr(HEADS)
_PASSES = tl.constexpr(PASSES)
_ELEMENTS = tl.constexpr(ELEMENTS)
_BASE_BYTES = tl.constexpr(BASE_BYTES)
_PARAM_BYTES = tl.constexpr(PARAM_BYTES)


@triton.jit
def _store_quantized(x, payload, params, tok, dim, IS_KEY: tl.constexpr):
    max_code: tl.constexpr = 15
    if IS_KEY:
        minimum = tl.min(x, 0)
        span = tl.max(x, 0) - minimum
        scale = tl.where(span > 0, span / max_code, 1.0)
        code = tl.div_rn(x - minimum[None, :], scale[None, :])
        decoded_min = tl.broadcast_to(minimum.to(tl.float16).to(tl.float32)[None, :], (64, 128))
        decoded_scale = tl.broadcast_to(scale.to(tl.float16).to(tl.float32)[None, :], (64, 128))
    else:
        groups = tl.reshape(x, (64, 2, 64))
        minimum = tl.min(groups, 2)
        span = tl.max(groups, 2) - minimum
        scale = tl.where(span > 0, span / max_code, 1.0)
        code = tl.reshape(tl.div_rn(groups - minimum[:, :, None], scale[:, :, None]), (64, 128))
        decoded_min = tl.reshape(
            tl.broadcast_to(minimum.to(tl.float16).to(tl.float32)[:, :, None], (64, 2, 64)),
            (64, 128),
        )
        decoded_scale = tl.reshape(
            tl.broadcast_to(scale.to(tl.float16).to(tl.float32)[:, :, None], (64, 2, 64)), (64, 128)
        )
        minimum = tl.reshape(minimum, (128,))
        scale = tl.reshape(scale, (128,))
    code = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(code), 0), max_code).to(tl.uint8)
    low, high = tl.split(tl.reshape(code, (64, 64, 2)))
    tl.store(payload + tok[:, None] * 64 + tl.arange(0, 64)[None, :], low | (high << 4))
    tl.store(params + dim, minimum.to(tl.float16))
    tl.store(params + 128 + dim, scale.to(tl.float16))
    return code.to(tl.float32) * decoded_scale + decoded_min


@triton.jit
def _store_partial(destination, query, key, value, valid, dim):
    scores = tl.sum(key * query[None, :], 1) * 0.08838834764831845
    scores = tl.where(valid, scores, -float("inf"))
    maximum = tl.max(scores, 0)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(scores - safe_maximum)
    tl.store(destination + dim, tl.sum(weights[:, None] * value, 0))
    tl.store(destination + 128, maximum)
    tl.store(destination + 129, tl.sum(weights, 0))


@triton.jit
def _merge_partials(partial, output, splits, BLOCK_S: tl.constexpr):
    split = tl.arange(0, BLOCK_S)
    dim = tl.program_id(1) * 16 + tl.arange(0, 16)
    address = partial + split * 130
    maxima = tl.load(address + 128, mask=split < splits, other=-float("inf"))
    mass = tl.load(address + 129, mask=split < splits, other=0.0)
    weight = tl.exp(maxima - tl.max(maxima, 0))
    values = tl.load(address[:, None] + dim[None, :], mask=split[:, None] < splits, other=0.0)
    result = tl.sum(weight[:, None] * values, 0) / tl.sum(weight * mass, 0)
    tl.store(output + dim, result.to(tl.bfloat16))


@triton.jit
def _plane_offset(plane, head):
    plane_bytes: tl.constexpr = _BASE_BYTES + (_PASSES - 1) * (_ELEMENTS // 2 + _PARAM_BYTES)
    return (plane * _HEADS + head) * plane_bytes


@triton.jit
def _pack_residual(
    Page, offset, target, predictor, row, dim, DEPTH: tl.constexpr, KEY: tl.constexpr
):
    payload_bytes: tl.constexpr = _ELEMENTS // 2
    pass_bytes: tl.constexpr = payload_bytes + _PARAM_BYTES
    payload = Page + offset + _BASE_BYTES + (DEPTH - 1) * pass_bytes
    delta = _store_quantized(
        target - predictor,
        payload,
        (payload + payload_bytes).to(tl.pointer_type(tl.float16)),
        row,
        dim,
        KEY,
    )
    return (predictor + delta).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pack_page(
    Dense,
    Page,
    Params,
    Table,
    Rows,
    Blocks,
    Slots,
    TABLE_STRIDE: tl.constexpr,
    MASK: tl.constexpr,
    KEY: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
):
    head = tl.program_id(0)
    item = tl.program_id(1)
    plane = 0 if KEY else 1
    table_row = tl.load(Rows + item).to(tl.int64)
    page = tl.load(Table + table_row * TABLE_STRIDE + tl.load(Blocks + item))
    slot = tl.load(Slots + item).to(tl.int64)
    row = tl.arange(0, _TILE)
    dim = tl.arange(0, _DIM)
    idx = row[:, None] * _DIM + dim[None, :]
    dense = Dense + slot * (2 * _HEADS * _PASSES * _ELEMENTS)
    dense += (plane * _HEADS + head) * _PASSES * _ELEMENTS
    offset = page.to(tl.int64) * PAGE_STRIDE + _plane_offset(plane, head)
    previous = tl.load(dense + idx).to(tl.float32)
    tl.store(Page + offset // 2 + idx, previous.to(tl.bfloat16))
    for depth in tl.static_range(1, _PASSES):
        target = tl.load(dense + depth * _ELEMENTS + idx).to(tl.float32)
        predictor = 0.0 if (MASK >> depth) & 1 else previous
        previous = _pack_residual(Params, offset, target, predictor, row, dim, depth, KEY)


@triton.jit
def _reconstruct_pass(
    Page,
    offset,
    previous,
    row,
    dim,
    DEPTH: tl.constexpr,
    KEY: tl.constexpr,
    MASK: tl.constexpr,
):
    payload_bytes: tl.constexpr = _ELEMENTS // 2
    pass_bytes: tl.constexpr = payload_bytes + _PARAM_BYTES
    address = offset + _BASE_BYTES + (DEPTH - 1) * pass_bytes
    payload = tl.load(Page + address + row[:, None] * (_DIM // 2) + dim[None, :] // 2)
    code = ((payload >> ((dim[None, :] % 2) * 4)) & 15).to(tl.float32)
    param = dim[None, :] if KEY else row[:, None] * 2 + dim[None, :] // 64
    statistics = (Page + address + payload_bytes).to(tl.pointer_type(tl.float16))
    low = tl.load(statistics + param).to(tl.float32)
    scale = tl.load(statistics + _DIM + param).to(tl.float32)
    values = code * scale + low
    if not (MASK >> DEPTH) & 1:
        values = previous + values
    return values.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _decode_history(
    Page,
    offset,
    row,
    dim,
    FIRST: tl.constexpr,
    DEPTH: tl.constexpr,
    KEY: tl.constexpr,
    MASK: tl.constexpr,
):
    if FIRST == 0:
        raw = Page.to(tl.pointer_type(tl.bfloat16))
        result = tl.load(raw + offset // 2 + row[:, None] * _DIM + dim[None, :]).to(tl.float32)
    else:
        result = tl.full((_TILE, _DIM), 0, tl.float32)
    for depth in tl.static_range(max(FIRST, 1), DEPTH + 1):
        result = _reconstruct_pass(Page, offset, result, row, dim, depth, KEY, MASK)
    return result


@triton.jit
def _read_pages(
    Page,
    Table,
    Out,
    PAGE_STRIDE: tl.constexpr,
    OUT_PLANE_STRIDE: tl.constexpr,
    OUT_HEAD_STRIDE: tl.constexpr,
    DEPTH: tl.constexpr,
    FIRST: tl.constexpr,
    MASK: tl.constexpr,
):
    head = tl.program_id(0)
    block = tl.program_id(1)
    plane = tl.program_id(2)
    page = tl.load(Table + block).to(tl.int64)
    row = tl.arange(0, _TILE)
    dim = tl.arange(0, _DIM)
    out = Out + plane * OUT_PLANE_STRIDE + head * OUT_HEAD_STRIDE + block * _ELEMENTS
    offset = page * PAGE_STRIDE + _plane_offset(plane, head)
    if plane == 0:
        result = _decode_history(Page, offset, row, dim, FIRST, DEPTH, True, MASK)
    else:
        result = _decode_history(Page, offset, row, dim, FIRST, DEPTH, False, MASK)
    tl.store(out + row[:, None] * _DIM + dim[None, :], result.to(tl.bfloat16))


def write_pages(dest, table, rows, blocks, staging, slots, mask):
    """Pack staged tails[slots] into the pages at table[rows, blocks]."""
    for key in (True, False):
        _pack_page[(HEADS, rows.numel())](
            staging,
            dest.view(torch.bfloat16),
            dest,
            table,
            rows,
            blocks,
            slots,
            table.stride(0),
            mask,
            key,
            dest.stride(0),
            enable_fp_fusion=False,
        )


def read_pages(source, table, blocks, depth, mask, *, out=None):
    """Reconstruct one pass of every page in the table as [K/V, head, token, dim]."""
    if out is None:
        out = torch.empty(
            (2, HEADS, blocks * TILE, DIM), device=source.device, dtype=torch.bfloat16
        )
    if blocks:
        first = max((i for i in range(1, depth + 1) if mask & (1 << i)), default=0)
        _read_pages[(HEADS, blocks, 2)](
            source,
            table,
            out,
            source.stride(0),
            out.stride(0),
            out.stride(1),
            depth,
            first,
            mask,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _pack_prefill_pass(
    Dense,
    Page,
    Table,
    start_block,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
    DEPTH: tl.constexpr,
    KEY: tl.constexpr,
    MASK: tl.constexpr,
):
    head = tl.program_id(0)
    block = tl.program_id(1)
    page = tl.load(Table + start_block + block).to(tl.int64)
    row = tl.arange(0, _TILE)
    dim = tl.arange(0, _DIM)
    plane = 0 if KEY else 1
    offset = page * PAGE_STRIDE + _plane_offset(plane, head)
    dense = Dense + head * HEAD_STRIDE + (block * _TILE + row[:, None]) * TOKEN_STRIDE
    target = tl.load(dense + dim[None, :]).to(tl.float32)
    if DEPTH == 0:
        raw = Page.to(tl.pointer_type(tl.bfloat16))
        tl.store(raw + offset // 2 + row[:, None] * _DIM + dim[None, :], target.to(tl.bfloat16))
    else:
        predictor = (
            0.0
            if (MASK >> DEPTH) & 1
            else _decode_history(Page, offset, row, dim, FIRST, DEPTH - 1, KEY, MASK)
        )
        _pack_residual(Page, offset, target, predictor, row, dim, DEPTH, KEY)


def write_prefill_pages(dest, table_row, start_block, blocks, key, value, depth, mask):
    """Write one pass of complete pages from BF16 planes starting at start_block."""
    first = max((i for i in range(1, depth) if mask & (1 << i)), default=0)
    for is_key, plane in ((True, key), (False, value)):
        _pack_prefill_pass[(HEADS, blocks)](
            plane,
            dest,
            table_row,
            start_block,
            plane.stride(0),
            plane.stride(1),
            dest.stride(0),
            first,
            depth,
            is_key,
            mask,
            enable_fp_fusion=False,
        )


@triton.jit
def _load_history(
    Page,
    page,
    head,
    row,
    dim,
    PAGE_STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
    DEPTH: tl.constexpr,
    MASK: tl.constexpr,
):
    address = page * PAGE_STRIDE
    key = _decode_history(
        Page, address + _plane_offset(0, head), row, dim, FIRST, DEPTH, True, MASK
    )
    value = _decode_history(
        Page, address + _plane_offset(1, head), row, dim, FIRST, DEPTH, False, MASK
    )
    return key, value


@triton.jit
def _append_tail(Tail, Input, head, position, row, dim):
    current = tl.load(Input + head * _DIM + dim).to(tl.float32)
    history = tl.load(
        Tail + row[:, None] * _DIM + dim[None, :], row[:, None] < position, other=0
    ).to(tl.float32)
    tl.store(Tail + position * _DIM + dim, current.to(tl.bfloat16))
    return tl.where(row[:, None] == position, current[None, :], history)


@triton.jit
def _paged_decode_tiles(
    Query,
    Key,
    Value,
    Page,
    Table,
    Pending,
    Partial,
    Slots,
    Positions,
    TableRows,
    QUERY_STRIDE: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PARTIAL_ROW_STRIDE: tl.constexpr,
    PARTIAL_HEAD_STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
    DEPTH: tl.constexpr,
    MASK: tl.constexpr,
    ROW_MAP: tl.constexpr,
):
    head = tl.program_id(0)
    block = tl.program_id(1)
    # Row offsets into the decode workspace can exceed int32 at long contexts.
    request = tl.program_id(2).to(tl.int64)
    token = tl.load(Positions + request)
    blocks, position = token // _TILE, token % _TILE
    if block > blocks:
        return
    row = tl.arange(0, _TILE)
    dim = tl.arange(0, _DIM)
    query = tl.load(Query + request * QUERY_STRIDE + head * _DIM + dim).to(tl.float32)
    if block < blocks:
        table_row = tl.load(TableRows + request).to(tl.int64) if ROW_MAP else request
        page = tl.load(Table + table_row * TABLE_STRIDE + block).to(tl.int64)
        key, value = _load_history(Page, page, head, row, dim, PAGE_STRIDE, FIRST, DEPTH, MASK)
    else:
        slot = tl.load(Slots + request).to(tl.int64)
        tail = Pending + (slot * 2 * _HEADS * _PASSES + head * _PASSES + DEPTH) * _ELEMENTS
        key = _append_tail(tail, Key + request * KEY_STRIDE, head, position, row, dim)
        value = _append_tail(
            tail + _HEADS * _PASSES * _ELEMENTS,
            Value + request * VALUE_STRIDE,
            head,
            position,
            row,
            dim,
        )
    destination = Partial + request * PARTIAL_ROW_STRIDE + head * PARTIAL_HEAD_STRIDE
    _store_partial(
        destination + block * (_DIM + 2),
        query,
        key,
        value,
        (block < blocks) | (row <= position),
        dim,
    )


@triton.jit
def _merge_paged_decode(
    Partial,
    Out,
    Positions,
    ROW_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    request = tl.program_id(2).to(tl.int64)
    head = tl.program_id(0)
    splits = tl.load(Positions + request) // _TILE + 1
    source = Partial + request * ROW_STRIDE + head * HEAD_STRIDE
    _merge_partials(source, Out + (request * _HEADS + head) * _DIM, splits, BLOCK_S)


def paged_decode(
    query,
    key,
    value,
    cache,
    table,
    pending,
    partial,
    slots,
    positions,
    splits,
    depth,
    mask,
    *,
    table_rows=None,
):
    """Append one token per request and attend directly to pages and BF16 tails.

    Q/K/V are [request, head * dim] with contiguous head channels. Pending is
    [slot, K/V, head, pass, token, dim]. Partial is [request, head, split,
    dim + 2]. Splits is the largest number of pages among the active requests.
    Table_rows maps each request to its block-table row when the batch mixes in
    prefill spans.
    """
    batch = query.shape[0]
    first = max((i for i in range(1, depth + 1) if mask & (1 << i)), default=0)
    out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    _paged_decode_tiles[(HEADS, splits, batch)](
        query,
        key,
        value,
        cache,
        table,
        pending,
        partial,
        slots,
        positions,
        slots if table_rows is None else table_rows,
        query.stride(0),
        key.stride(0),
        value.stride(0),
        table.stride(0),
        cache.stride(0),
        partial.stride(0),
        partial.stride(1),
        first,
        depth,
        mask,
        table_rows is not None,
        enable_fp_fusion=False,
    )
    _merge_paged_decode[(HEADS, DIM // 16, batch)](
        partial,
        out,
        positions,
        partial.stride(0),
        partial.stride(1),
        triton.next_power_of_2(splits),
    )
    return out


@triton.jit
def _prefill_accumulate(query, key, value, maximum, normalizer, result, valid):
    scores = tl.dot(query, tl.trans(key)) * (1.4426950408889634 / _DIM**0.5)
    scores = tl.where(valid, scores, float("-inf"))
    next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
    previous_weight = tl.exp2(maximum - next_maximum)
    weights = tl.exp2(scores - next_maximum[:, None])
    normalizer = normalizer * previous_weight + tl.sum(weights, axis=1)
    result = tl.dot(weights.to(tl.bfloat16), value, result * previous_weight[:, None])
    return next_maximum, normalizer, result


@triton.jit
def _prefill_tail(Tail, Input, start, count, query_row, row, dim, INPUT_STRIDE: tl.constexpr):
    tail_index = row[:, None] * _DIM + dim[None, :]
    current_row = row - start
    old = tl.load(Tail + tail_index, row[:, None] < start, other=0)
    current = tl.load(
        Input + current_row[:, None] * INPUT_STRIDE + dim[None, :],
        (current_row[:, None] >= 0) & (current_row[:, None] < count),
        other=0,
    )
    # Every query tile reads this chunk from Input. Each writes only its own rows.
    own = tl.load(
        Input + query_row[:, None] * INPUT_STRIDE + dim[None, :],
        query_row[:, None] < count,
        other=0,
    )
    tl.store(
        Tail + (start + query_row[:, None]) * _DIM + dim[None, :],
        own,
        query_row[:, None] < count,
    )
    return tl.where(row[:, None] < start, old, current)


@triton.jit
def _paged_prefill(
    Query,
    Key,
    Value,
    Page,
    Table,
    Pending,
    Out,
    blocks,
    start,
    count,
    QUERY_STRIDE: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    FIRST: tl.constexpr,
    DEPTH: tl.constexpr,
    MASK: tl.constexpr,
    QUERY_TILE: tl.constexpr,
):
    head = tl.program_id(0)
    query_row = tl.program_id(1) * QUERY_TILE + tl.arange(0, QUERY_TILE)
    row = tl.arange(0, _TILE)
    dim = tl.arange(0, _DIM)
    channels = head * _DIM + dim[None, :]
    valid_query = query_row[:, None] < count
    query = tl.load(Query + query_row[:, None] * QUERY_STRIDE + channels, valid_query, other=0)
    maximum = tl.full((QUERY_TILE,), float("-inf"), tl.float32)
    normalizer = tl.full((QUERY_TILE,), 0, tl.float32)
    result = tl.full((QUERY_TILE, _DIM), 0, tl.float32)
    for block in range(blocks):
        page = tl.load(Table + block).to(tl.int64)
        key, value = _load_history(Page, page, head, row, dim, PAGE_STRIDE, FIRST, DEPTH, MASK)
        maximum, normalizer, result = _prefill_accumulate(
            query, key.to(tl.bfloat16), value.to(tl.bfloat16), maximum, normalizer, result, True
        )
    tail = Pending + (head * _PASSES + DEPTH) * _ELEMENTS
    key = _prefill_tail(tail, Key + head * _DIM, start, count, query_row, row, dim, KEY_STRIDE)
    value = _prefill_tail(
        tail + _HEADS * _PASSES * _ELEMENTS,
        Value + head * _DIM,
        start,
        count,
        query_row,
        row,
        dim,
        VALUE_STRIDE,
    )
    _, normalizer, result = _prefill_accumulate(
        query, key, value, maximum, normalizer, result, row[None, :] <= start + query_row[:, None]
    )
    tl.store(
        Out + query_row[:, None] * _HEADS * _DIM + channels,
        result / normalizer[:, None],
        valid_query,
    )


def paged_prefill(query, key, value, cache, table, pending, blocks, start, depth, mask):
    """Attend directly to sealed pages and append a chunk that fits in one BF16 tail."""
    count = query.shape[0]
    query_tile = 32
    first = max((i for i in range(1, depth + 1) if mask & (1 << i)), default=0)
    out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    _paged_prefill[(HEADS, triton.cdiv(count, query_tile))](
        query,
        key,
        value,
        cache,
        table,
        pending,
        out,
        blocks,
        start,
        count,
        query.stride(0),
        key.stride(0),
        value.stride(0),
        cache.stride(0),
        first,
        depth,
        mask,
        query_tile,
        num_stages=3,
        enable_fp_fusion=False,
    )
    return out
