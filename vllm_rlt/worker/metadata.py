"""Phase-independent KV metadata contracts and host layout calculation.

The builder resolves addresses and attention layout without allocating tensors or
launching device work. Storage, transfers and completion belong to the callers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from vllm_rlt.attention import AttentionMetadataValues, AttentionRows, plan_attention_metadata
from vllm_rlt.attention.metadata import assemble_attention_metadata

if TYPE_CHECKING:
    from vllm_rlt.core.kv_cache_manager import KVCacheManager, _Allocation
    from vllm_rlt.request import StateSpan


@dataclass(frozen=True)
class PackedKVRange:
    allocation: _Allocation
    depth: int
    start: int
    end: int


@dataclass(frozen=True, eq=False)
class KVMetadata:
    """Phase-independent KV inputs borrowed for one traversal.

    Token positions and write addresses describe actual query rows; padding has
    no write address. Packed query boundaries describe layout, not request stage.
    Host rows and allocation identities are captured independently of caller
    lists. Device tensors are private, read-only inputs to the cache operations.
    """

    owner: KVCacheManager
    rows: tuple[tuple[_Allocation, int, int], ...]
    allocations: tuple[tuple[str, _Allocation], ...]
    position_ids: torch.Tensor
    write_blocks: torch.Tensor
    write_offsets: torch.Tensor
    block_tables: torch.Tensor
    context_lengths: torch.Tensor
    writable: bool
    depth_ids: torch.Tensor | None = None
    cu_seqlens_q: torch.Tensor | None = None
    max_seqlen_q: int = 1
    packed_ranges: tuple[PackedKVRange, ...] | None = None


@dataclass(frozen=True, eq=False)
class DeviceKVMetadata:
    """Stream-ordered speculative metadata with device-owned positions.

    Prepared by MetadataBuilder and checked against cache ownership; it contains borrowed allocation
    identities and read-only tensor metadata, never a manager reference. Tensor
    storage and completion events belong to the runner.

    The caller reserves all pages before submission and retains allocations until
    the final GPU reader completes. Unlike KVMetadata, this descriptor does
    not claim that CPU written-position bookkeeping describes in-flight GPU positions.
    """

    allocations: tuple[tuple[str, _Allocation], ...]
    position_ids: torch.Tensor
    write_blocks: torch.Tensor
    write_offsets: torch.Tensor
    block_tables: torch.Tensor
    context_lengths: torch.Tensor
    # Inactive pipeline slots must not overwrite any live KV address.
    write_mask: torch.Tensor | None = None
    depth_ids: torch.Tensor | None = None
    # The device-owned path currently uses independent single-query rows.
    # These layout fields also let recurrent graphs stage the same contract.
    cu_seqlens_q: torch.Tensor | None = None
    max_seqlen_q: int = 1


@dataclass(frozen=True, eq=False, kw_only=True)
class MixedRecurrentKVMetadata(DeviceKVMetadata):
    """Speculative single-query rows followed by host-planned prompt ranges."""

    decode_rows: int
    prompt: KVMetadata


@dataclass(frozen=True)
class KVLayout:
    """Host values for one depth assignment, independent of destination storage.

    Lists shared between depth assignments are borrowed read-only. This is the
    calculation result, before a storage owner fills or uploads tensor buffers.
    """

    owner: KVCacheManager
    rows: tuple[tuple[_Allocation, int, int], ...]
    allocations: tuple[tuple[str, _Allocation], ...]
    positions: list[int]
    write_blocks: list[int]
    write_offsets: list[int]
    attention: AttentionMetadataValues
    writable: bool
    depths: list[int] | None = None
    packed_ranges: tuple[PackedKVRange, ...] | None = None

    def row_depths(self) -> list[int]:
        if self.depths is not None:
            return self.depths
        return [depth for _, depth, _ in self.rows]


def _packed_ranges(rows, cumulative):
    if cumulative is None:
        return None
    return tuple(
        PackedKVRange(*rows[start], rows[end - 1][2] + 1)
        for start, end in zip(cumulative, cumulative[1:])
    )


class MetadataBuilder:
    def __init__(self, cache):
        self.cache = cache

    def join_recurrent(self, decode, prompt):
        """Join device-owned decode addresses and packed prompt addresses on-stream."""
        decode_rows = len(decode.position_ids)
        prompt_rows = len(prompt.rows)
        decode_width = decode.block_tables.shape[1]
        prompt_width = prompt.block_tables.shape[1]
        tables = decode.block_tables.new_zeros(
            (decode_rows + len(prompt.context_lengths), max(decode_width, prompt_width))
        )
        tables[:decode_rows, :decode_width].copy_(decode.block_tables)
        tables[decode_rows:, :prompt_width].copy_(prompt.block_tables)
        cu_seqlens = torch.cat(
            (
                torch.arange(decode_rows, device=tables.device, dtype=torch.int32),
                prompt.cu_seqlens_q + decode_rows,
            )
        )
        mask = torch.cat((decode.write_mask, decode.write_mask.new_ones(prompt_rows)))
        depth_ids = None
        if decode.depth_ids is not None or prompt.depth_ids is not None:
            decode_depths = (
                decode.depth_ids
                if decode.depth_ids is not None
                else decode.position_ids.new_zeros(decode_rows)
            )
            prompt_depths = (
                prompt.depth_ids[:prompt_rows]
                if prompt.depth_ids is not None
                else decode.position_ids.new_tensor([d for _, d, _ in prompt.rows])
            )
            depth_ids = torch.cat((decode_depths, prompt_depths))
        return MixedRecurrentKVMetadata(
            allocations=decode.allocations + prompt.allocations,
            position_ids=torch.cat((decode.position_ids, prompt.position_ids[:prompt_rows])),
            write_blocks=torch.cat((decode.write_blocks, prompt.write_blocks)),
            write_offsets=torch.cat((decode.write_offsets, prompt.write_offsets)),
            block_tables=tables,
            context_lengths=torch.cat((decode.context_lengths, prompt.context_lengths)),
            write_mask=mask,
            depth_ids=depth_ids,
            cu_seqlens_q=cu_seqlens,
            max_seqlen_q=prompt.max_seqlen_q,
            decode_rows=decode_rows,
            prompt=prompt,
        )

    def prepare_device(
        self,
        *,
        allocations,
        position_ids,
        write_blocks,
        write_offsets,
        block_tables,
        context_lengths,
        write_mask=None,
        depth_ids=None,
    ) -> DeviceKVMetadata:
        """Borrow stream-ordered metadata without reading device positions on CPU.

        The runner reserves the upper bound and retains these allocation objects
        until GPU completion. This does not advance host written-position state.
        Allocation identity also rejects descriptors from another cache manager.
        """
        batch = DeviceKVMetadata(
            allocations=tuple(allocations),
            position_ids=position_ids,
            write_blocks=write_blocks,
            write_offsets=write_offsets,
            block_tables=block_tables,
            context_lengths=context_lengths,
            write_mask=write_mask,
            depth_ids=depth_ids,
        )
        if write_mask is not None and (
            write_mask.shape != position_ids.shape
            or write_mask.dtype != torch.bool
            or write_mask.device != self.cache.device
        ):
            raise ValueError("write_mask must be bool [rows] on the cache device")
        if depth_ids is not None and (
            depth_ids.shape != position_ids.shape
            or depth_ids.dtype != torch.int64
            or depth_ids.device != self.cache.device
        ):
            raise ValueError("depth_ids must be int64 [rows] on the cache device")
        self.cache._require_live_batch(batch)
        rows = len(position_ids)
        for name, tensor, dtype in (
            ("position_ids", position_ids, torch.int64),
            ("write_blocks", write_blocks, torch.int64),
            ("write_offsets", write_offsets, torch.int64),
            ("context_lengths", context_lengths, torch.int32),
        ):
            if (
                tensor.shape != (rows,)
                or tensor.dtype != dtype
                or tensor.device != self.cache.device
            ):
                raise ValueError(
                    f"{name} must have shape [rows] and use {dtype} on {self.cache.device}"
                )
        if (
            not allocations
            or block_tables.ndim != 2
            or block_tables.shape[0] != rows
            or block_tables.shape[1] == 0
            or block_tables.dtype != torch.int32
            or block_tables.device != self.cache.device
            or not block_tables.is_contiguous()
        ):
            raise ValueError("device block tables must be contiguous int32 [rows, pages]")
        return batch

    def _write_addresses(self, rows, *, offsets=None, for_write=True):
        """Resolve physical addresses and reject aliased writes across query rows."""
        cache = self.cache
        blocks = [
            allocation.block_tables[cache._plane(depth)][position // cache.block_size]
            for allocation, depth, position in rows
        ]
        if offsets is None:
            offsets = [position % cache.block_size for _, _, position in rows]
        if for_write and len(set(zip(blocks, offsets))) != len(rows):
            raise ValueError("duplicate KV write addresses for request/depth/position rows")
        return blocks, offsets

    def resolve_rows(self, ids, depths, positions):
        """Validate host-known rows for device routing without building host tables."""
        rows = tuple(self.cache._validate_rows(ids, depths, positions))
        self._write_addresses(rows)
        return rows

    def build_packed(
        self, spans: Sequence[StateSpan], loop_offsets: Sequence[int], *, for_write=True
    ) -> tuple[KVLayout, ...]:
        """Plan packed ranges once and resolve physical pages for each core visit."""
        cache = self.cache
        if not loop_offsets:
            raise ValueError("at least one depth assignment is required")
        if cache.layout != "last_exited" or not cache.attention_capabilities.packed_prefill:
            raise ValueError("packed queries require a compatible attention backend and KV layout")
        allocations, seen, ranges = {}, set(), []
        cumulative = [0]
        previous = None
        for span in spans:
            request_id = span.request.request_id
            allocation = allocations.get(request_id)
            if allocation is None:
                allocation = allocations[request_id] = cache._get_allocation(request_id)
            start, end = span.token_start, span.token_start + span.token_count
            if end <= start:
                raise ValueError("packed queries require nonempty ranges")
            cache._validate_depth(span.depth)
            cache._validate_position(allocation, start)
            cache._validate_position(allocation, end - 1)
            key = (request_id, span.depth)
            if key == previous:
                if start != ranges[-1].end:
                    raise ValueError("packed prefill positions must be contiguous")
                ranges[-1] = replace(ranges[-1], end=end)
                cumulative[-1] += span.token_count
            else:
                if key in seen:
                    raise ValueError("packed prefill request/depth must form one sequence")
                seen.add(key)
                ranges.append(PackedKVRange(allocation, span.depth, start, end))
                cumulative.append(cumulative[-1] + span.token_count)
            previous = key

        block_size = cache.block_size
        positions = [position for seq in ranges for position in range(seq.start, seq.end)]
        offsets = [position % block_size for position in positions]
        lengths = [seq.end for seq in ranges]
        max_query = max((seq.end - seq.start for seq in ranges), default=1)
        owners = tuple(allocations.items())
        layouts = []
        for offset in loop_offsets:
            depth_ranges, tables, blocks = [], [], []
            for seq in ranges:
                depth = seq.depth + offset
                cache._validate_depth(depth)
                depth_ranges.append(replace(seq, depth=depth) if offset else seq)
                table = seq.allocation.block_tables[cache._plane(depth)]
                tables.append(table)
                for page in range(seq.start // block_size, (seq.end - 1) // block_size + 1):
                    start = max(seq.start, page * block_size)
                    end = min(seq.end, (page + 1) * block_size)
                    blocks.extend([table[page]] * (end - start))
            if for_write and len(set(zip(blocks, offsets))) != len(positions):
                raise ValueError("duplicate KV write addresses for request/depth/position rows")
            rows = tuple(
                (seq.allocation, seq.depth, position)
                for seq in depth_ranges
                for position in range(seq.start, seq.end)
            )
            depths = [seq.depth for seq in depth_ranges for _ in range(seq.end - seq.start)]
            layouts.append(
                KVLayout(
                    owner=cache,
                    rows=rows,
                    allocations=owners,
                    positions=positions,
                    write_blocks=blocks,
                    write_offsets=offsets,
                    attention=assemble_attention_metadata(
                        tables,
                        lengths,
                        block_size=block_size,
                        cu_seqlens_q=cumulative,
                        max_seqlen_q=max_query,
                    ),
                    writable=for_write,
                    depths=depths,
                    packed_ranges=tuple(depth_ranges),
                )
            )
        return tuple(layouts)

    def build(
        self,
        request_ids: Sequence[str],
        depth_sets: Sequence[Sequence[int]],
        positions: Sequence[int] | torch.Tensor,
        *,
        packed=False,
        for_write=True,
    ) -> tuple[KVLayout, ...]:
        """Calculate all requested depth layouts without selecting a storage path."""
        cache = self.cache
        if not depth_sets:
            raise ValueError("at least one depth assignment is required")
        if packed and (
            cache.layout != "last_exited" or not cache.attention_capabilities.packed_prefill
        ):
            raise ValueError("packed queries require a compatible attention backend and KV layout")
        first = tuple(cache._validate_rows(request_ids, depth_sets[0], positions))
        row_sets = [first]
        for depths in depth_sets[1:]:
            if len(depths) != len(first):
                raise ValueError("request_ids, depths, and positions must have equal lengths")
            for depth in depths:
                cache._validate_depth(depth)
            row_sets.append(
                tuple(
                    (allocation, int(depth), position)
                    for (allocation, _, position), depth in zip(first, depths)
                )
            )
        positions = [p for _, _, p in first]
        offsets = [p % cache.block_size for p in positions]
        allocations = tuple(dict(zip(request_ids, (a for a, _, _ in first))).items())
        layouts = []
        for rows in row_sets:
            blocks, _ = self._write_addresses(rows, offsets=offsets, for_write=for_write)
            attention = plan_attention_metadata(
                AttentionRows(
                    block_tables=[a.block_tables[cache._plane(d)] for a, d, _ in rows],
                    positions=positions,
                    sequence_keys=[(id(a), d) for a, d, _ in rows] if packed else None,
                ),
                block_size=cache.block_size,
                packed_prefill=packed,
            )
            layouts.append(
                KVLayout(
                    owner=cache,
                    rows=rows,
                    allocations=allocations,
                    positions=positions,
                    write_blocks=blocks,
                    write_offsets=offsets,
                    attention=attention,
                    writable=for_write,
                    depths=[d for _, d, _ in rows],
                    packed_ranges=_packed_ranges(rows, attention.cu_seqlens_q),
                )
            )
        return tuple(layouts)

    @staticmethod
    def select_rows(layout, rows, *, packed=False):
        """Select host rows of a built layout, in the given order, before staging.

        ``rows`` indexes ``layout.rows``. Positions, write addresses and
        allocation identities are taken from the layout, so the selection
        describes exactly the rows a caller selects from the matching hidden
        tensor. Attention values are re-planned for the selection: a subset may
        need a narrower table, and packed queries need their own sequence
        boundaries (selected rows of one request/depth must stay contiguous).
        The result is a new layout; the source and its shared lists are not
        modified. An empty selection returns ``None``.
        """
        if not rows:
            return None
        owner = layout.owner
        if packed and (
            owner.layout != "last_exited" or not owner.attention_capabilities.packed_prefill
        ):
            raise ValueError("packed queries require a compatible attention backend and KV layout")
        selected = tuple(layout.rows[row] for row in rows)
        positions = [layout.positions[row] for row in rows]
        names = {id(allocation): name for name, allocation in layout.allocations}
        allocations = {}
        for allocation, _, _ in selected:
            allocations.setdefault(names[id(allocation)], allocation)
        attention = plan_attention_metadata(
            AttentionRows(
                block_tables=[a.block_tables[owner._plane(d)] for a, d, _ in selected],
                positions=positions,
                sequence_keys=[(id(a), d) for a, d, _ in selected] if packed else None,
            ),
            block_size=owner.block_size,
            packed_prefill=packed,
        )
        return KVLayout(
            owner=owner,
            rows=selected,
            allocations=tuple(allocations.items()),
            positions=positions,
            write_blocks=[layout.write_blocks[row] for row in rows],
            write_offsets=[layout.write_offsets[row] for row in rows],
            attention=attention,
            writable=layout.writable,
            depths=[d for _, d, _ in selected],
            packed_ranges=_packed_ranges(selected, attention.cu_seqlens_q),
        )

    @staticmethod
    def bind(metadata, storage):
        """Bind a host-planned layout to its uploaded typed storage."""

        def view(tensor):
            return storage[tensor.dtype].as_strided(
                tensor.shape, tensor.stride(), tensor.storage_offset()
            )

        return replace(
            metadata,
            position_ids=view(metadata.position_ids),
            write_blocks=view(metadata.write_blocks),
            write_offsets=view(metadata.write_offsets),
            block_tables=view(metadata.block_tables),
            context_lengths=view(metadata.context_lengths),
            depth_ids=(None if metadata.depth_ids is None else view(metadata.depth_ids)),
            cu_seqlens_q=(None if metadata.cu_seqlens_q is None else view(metadata.cu_seqlens_q)),
        )

    @staticmethod
    def slice_rows(metadata, start, end):
        """Select contiguous single-query rows, e.g. a dependent coda subset."""
        if metadata.cu_seqlens_q is not None:
            raise ValueError("packed query boundaries must be rebuilt when selecting rows")
        return replace(
            metadata,
            rows=metadata.rows[start:end],
            position_ids=metadata.position_ids[start:end],
            write_blocks=metadata.write_blocks[start:end],
            write_offsets=metadata.write_offsets[start:end],
            block_tables=metadata.block_tables[start:end],
            context_lengths=metadata.context_lengths[start:end],
            depth_ids=(None if metadata.depth_ids is None else metadata.depth_ids[start:end]),
        )

    @staticmethod
    def without_padding(metadata):
        if metadata.cu_seqlens_q is not None:
            return metadata
        count = len(metadata.rows)
        return replace(
            metadata,
            position_ids=metadata.position_ids[:count],
            block_tables=metadata.block_tables[:count],
            context_lengths=metadata.context_lengths[:count],
            depth_ids=(None if metadata.depth_ids is None else metadata.depth_ids[:count]),
        )

    @staticmethod
    def prepare_shared_rows(
        base,
        spans,
        positions,
        *,
        position_ids,
        write_blocks,
        write_offsets,
        context_lengths,
        loop_count,
        depth_ids=None,
    ):
        """Reuse one shared-plane table across token groups and loop assignments."""
        count = len(spans)
        rows = tuple(
            (base.rows[row][0], span.depth, positions[row]) for row, span in enumerate(spans)
        )
        metadata = replace(
            base,
            rows=rows,
            allocations=base.allocations[:count],
            position_ids=position_ids,
            write_blocks=write_blocks,
            write_offsets=write_offsets,
            block_tables=base.block_tables[: len(position_ids)],
            context_lengths=context_lengths,
        )
        return tuple(
            replace(
                metadata,
                rows=tuple((a, depth + offset, pos) for a, depth, pos in rows),
                depth_ids=(None if depth_ids is None else depth_ids[offset]),
            )
            for offset in range(loop_count)
        )
