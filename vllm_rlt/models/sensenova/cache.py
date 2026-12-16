"""Route mixed-depth SenseNova rows to the existing full attention and GDN pages."""

from dataclasses import dataclass, replace

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.worker.kv_cache_view import _PagedView


def _hybrid_view(caches):
    """Route by page offsets while preserving each GDN plane's original strides."""
    first = caches[0]
    if first.ndim < 2 or not first.numel() or first.stride(0) <= 0:
        return None
    if any(t.shape != first.shape or t.stride() != first.stride() for t in caches[1:]):
        return None
    if first.ndim == 4:
        return _PagedView.from_passes(caches)
    # Only the leading page axis is shared across GDN and attention layouts.
    # Give the common four-dimensional view one element per physical page.
    starts = [t.as_strided((t.size(0), 1, 1, 1), (t.stride(0), 1, 1, 1)) for t in caches]
    pages = _PagedView.from_passes(starts)
    if pages is None:
        return None
    view = pages.cache.as_strided((pages.cache.size(0), *first.shape[1:]), first.stride())
    return replace(pages, cache=view)


@triton.jit
def _route_core_pages(
    Depths,
    Starts,
    Table,
    Slots,
    OutTable,
    OutSlots,
    bases,
    table_stride: tl.constexpr,
    columns: tl.constexpr,
    block_size: tl.constexpr,
    use_slots: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    offset = tl.program_id(1) * tile + tl.arange(0, tile)
    # Bases are shared by all physical layers in this cache group.
    base = tl.load(bases + tl.load(Depths + row))
    if tl.program_id(1) * tile < columns:
        ids = tl.load(Table + row * table_stride + offset, offset < columns, other=0)
        ids = tl.where(ids > 0, ids + base, ids)
        tl.store(OutTable + row * columns + offset, ids, offset < columns)
    if use_slots:
        begin = tl.load(Starts + row)
        end = tl.load(Starts + row + 1)
        slots = tl.load(Slots + begin + offset, begin + offset < end, other=-1)
        slots = tl.where(slots >= 0, slots + base.to(tl.int64) * block_size, slots)
        tl.store(OutSlots + begin + offset, slots, begin + offset < end)


@dataclass(frozen=True)
class _GroupRoute:
    bases: torch.Tensor
    block_size: int
    uses_slot_mapping: bool


class SenseNovaPackedCache:
    def __init__(self, owners, groups, cache_config):
        self.layers = {}
        names_by_group: dict[int, set[str]] = {}
        bases_by_group: dict[int, tuple[int, ...]] = {}
        device_by_group = {}
        group_ids = {
            name: index
            for index, group in enumerate(cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        for passes in owners:
            if len({group_ids[name] for name, _ in passes}) != 1:
                raise ValueError("Core visits have different KV cache groups")
            name = passes[0][0]
            group_id = group_ids[name]
            caches = [owner.kv_cache for _, owner in passes]
            mamba = isinstance(caches[0], tuple)
            planes = zip(*caches, strict=True) if mamba else (caches,)
            views = [_hybrid_view(plane) for plane in planes]
            if not views or any(view is None for view in views):
                raise ValueError("Core cache pages cannot form a shared view")
            bases = views[0].first_pages
            pages = views[0].cache.shape[0] - max(bases)
            bases_in_order = sorted(bases)
            if any(view.first_pages != bases for view in views) or any(
                right < left + pages for left, right in zip(bases_in_order, bases_in_order[1:])
            ):
                raise ValueError("Core cache state planes require matching, disjoint page ranges")
            if bases_by_group.setdefault(group_id, bases) != bases:
                raise ValueError("Core layers in one cache group must share page offsets")
            device_by_group[group_id] = views[0].cache.device
            names_by_group.setdefault(group_id, set()).add(name)
            self.layers[name] = tuple(view.cache for view in views) if mamba else views[0].cache

        self.groups = []
        self.routes = {}
        for group_id, group in enumerate(groups):
            names = names_by_group.get(group_id, ())
            selected = []
            for entry in group:
                active = [name for name in entry.layer_names if name in names]
                if active:
                    selected.append(replace(entry, layer_names=active))
            self.groups.append(selected)
            if selected:
                config = cache_config.kv_cache_groups[group_id]
                if any(
                    entry.kernel_block_size not in (None, config.block_size) for entry in selected
                ):
                    raise ValueError(
                        "Packed Core requires the same KV manager and kernel block size"
                    )
                self.routes[group_id] = _GroupRoute(
                    torch.tensor(
                        bases_by_group[group_id],
                        dtype=torch.int32,
                        device=device_by_group[group_id],
                    ),
                    selected[0].kernel_block_size or config.block_size,
                    config.uses_slot_mapping,
                )

    def route(self, spans, batch, tables, slots):
        depths = async_tensor_h2d(
            [span.depth for span in spans], dtype=torch.int32, device=slots.device
        )
        # Mixed groups run eagerly and have one query row for each span.
        routed_tables = list(tables)
        routed_slots = list(slots)
        for index, route in self.routes.items():
            table = tables[index]
            columns = table.size(1)
            new_table = table.new_empty((batch.num_reqs, columns))
            routed_tables[index] = new_table
            if route.uses_slot_mapping:
                routed_slots[index] = slots[index].new_empty(batch.num_tokens)
            tile = 128
            width = (
                max(columns, max(span.token_count for span in spans))
                if route.uses_slot_mapping
                else columns
            )
            _route_core_pages[(batch.num_reqs, triton.cdiv(width, tile))](
                depths,
                batch.query_start_loc,
                table,
                slots[index],
                new_table,
                routed_slots[index],
                route.bases,
                table.stride(0),
                columns,
                route.block_size,
                route.uses_slot_mapping,
                tile,
            )
        return tuple(routed_tables), tuple(routed_slots)
