"""Route attention requests to the KV pages allocated for each loop pass."""

from dataclasses import dataclass, replace

import torch
from vllm.triton_utils import tl, triton


@dataclass(frozen=True)
class _PagedView:
    cache: torch.Tensor
    first_pages: tuple[int, ...]

    @classmethod
    def from_passes(cls, caches):
        if caches[0].ndim != 4:
            return None
        return cls.from_page_major(caches)

    @classmethod
    def from_page_major(cls, caches):
        first, *rest = caches
        if not first.ndim or not first.numel() or first.stride(0) <= 0:
            return None
        storage = first.untyped_storage().data_ptr()
        if any(
            cache.shape != first.shape
            or cache.stride() != first.stride()
            or cache.dtype != first.dtype
            or cache.untyped_storage().data_ptr() != storage
            for cache in rest
        ):
            return None
        offsets = tuple(cache.storage_offset() for cache in (first, *rest))
        start = min(offsets)
        stride = first.stride(0)
        if any((offset - start) % stride for offset in offsets):
            return None
        first_pages = tuple((offset - start) // stride for offset in offsets)
        pages = max(first_pages) + first.shape[0]
        if pages >= 2**31:
            return None
        # Each pass keeps its allocated blocks. The view only re-expresses
        # the addresses of those blocks relative to its first page.
        view = first.as_strided((pages, *first.shape[1:]), first.stride(), start)
        return cls(view, first_pages)


@triton.jit
def _route_pages(
    Depths,
    QueryStarts,
    Table,
    Slots,
    tables,
    mappings,
    source_strides: tl.constexpr,
    source_widths: tl.constexpr,
    bases: tl.constexpr,
    block_size: tl.constexpr,
    columns: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    x = tl.program_id(1) * tile + tl.arange(0, tile)
    depth = tl.load(Depths + row)
    start = tl.load(QueryStarts + row)
    end = tl.load(QueryStarts + row + 1)
    for i in tl.static_range(len(bases)):
        if depth == i:
            page = tl.load(
                tables[i] + row * source_strides[i] + x,
                x < source_widths[i],
                other=0,
            )
            page = tl.where(page >= 0, page + bases[i], page)
            tl.store(Table + row * columns + x, page, x < columns)
            slot = tl.load(mappings[i] + start + x, start + x < end, other=-1)
            slot = tl.where(slot >= 0, slot + bases[i] * block_size, slot)
            tl.store(Slots + start + x, slot, start + x < end)


def route_kv_pages(view, entries, depths, query_starts, tokens, max_query, *, padded=False):
    tables = tuple(entry.block_table for entry in entries)
    slots = tuple(entry.slot_mapping for entry in entries)
    requests = min(depths.numel(), *(t.shape[0] for t in tables), query_starts.numel() - 1)
    columns = max(table.shape[1] for table in tables)
    table = tables[0].new_empty((requests, columns))
    mapping = slots[0].new_empty(tokens)
    if padded or requests < depths.numel():
        mapping.fill_(-1)
    if requests > 0:
        tile = 128
        _route_pages[(requests, triton.cdiv(max(columns, max_query), tile))](
            depths,
            query_starts,
            table,
            mapping,
            tables,
            slots,
            tuple(table.stride(0) for table in tables),
            tuple(table.shape[1] for table in tables),
            view.first_pages,
            view.cache.shape[2],
            columns,
            tile,
        )
    return replace(entries[0], block_table=table, slot_mapping=mapping)


@triton.jit
def _backfill_kv_pages(
    LayerPtrs,
    BaseSlots,
    Depths,
    Exited,
    bases: tl.constexpr,
    block_size: tl.constexpr,
    stride_blk: tl.int64,
    stride_head: tl.int64,
    stride_tok: tl.int64,
    content: tl.constexpr,
    col_tile: tl.constexpr,
    elem_bytes: tl.constexpr,
    scalar_depth: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(Exited + row) == 0:
        return
    slot = tl.load(BaseSlots + row).to(tl.int64)
    if slot < 0:
        return
    depth = Depths if scalar_depth else tl.load(Depths + row)
    layer_idx = tl.program_id(1)
    head = tl.program_id(2).to(tl.int64)

    raw_ptr = tl.load(LayerPtrs + layer_idx)
    if elem_bytes == 2:
        layer_ptr = raw_ptr.to(tl.pointer_type(tl.uint16))
    elif elem_bytes == 4:
        layer_ptr = raw_ptr.to(tl.pointer_type(tl.uint32))
    else:
        layer_ptr = raw_ptr.to(tl.pointer_type(tl.uint8))

    base_blk = slot // block_size
    tok_off = slot % block_size
    cols = tl.arange(0, col_tile)
    mask = cols < content
    inner_off = head * stride_head + tok_off * stride_tok + cols.to(tl.int64)

    src_base = tl.zeros((), dtype=tl.int64)
    for i in tl.static_range(len(bases)):
        src_base = tl.where(depth == i, tl.full((), bases[i], dtype=tl.int64), src_base)
    vec = tl.load(layer_ptr + (base_blk + src_base) * stride_blk + inner_off, mask=mask)
    for target_d in tl.static_range(1, len(bases)):
        if depth < target_d:
            tl.store(
                layer_ptr
                + (base_blk + tl.full((), bases[target_d], dtype=tl.int64)) * stride_blk
                + inner_off,
                vec,
                mask=mask,
            )


def backfill_kv_pages(layer_ptrs, view, base_slots, depths, exited):
    """Copy already-written early-exiting KV entries into all skipped higher-depth caches."""
    cache = view.cache
    content = cache.shape[3]
    scalar_depth = not isinstance(depths, torch.Tensor)
    _backfill_kv_pages[(exited.numel(), layer_ptrs.numel(), cache.shape[1])](
        layer_ptrs,
        base_slots,
        int(depths) if scalar_depth else depths,
        exited,
        view.first_pages,
        cache.shape[2],
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        content,
        triton.next_power_of_2(content),
        cache.element_size(),
        scalar_depth,
    )
