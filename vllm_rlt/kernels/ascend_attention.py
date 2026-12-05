# SPDX-License-Identifier: Apache-2.0
"""Ascend SDPA and packed TND attention over the runtime's paged KV cache."""

import weakref
from collections import OrderedDict
from itertools import accumulate

import torch
from torch.nn import functional as F


def _attend(query, key, value, mask=None, *, is_causal=False):
    # Match HF's BNSD inputs. A bool mask lets Torch-NPU dispatch fused SDPA
    # for cached chunks and variable-length decode on supported hardware.
    groups = query.shape[1] // key.shape[1]
    if groups != 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        attn_mask=mask,
        is_causal=is_causal,
    )


def _flat_kv_rows(keys, values):
    blocks, block_size, heads, head_dim = keys.shape
    block_stride, *row_strides = keys.stride()
    row_width = heads * head_dim
    if (
        not blocks
        or not row_width
        or values.shape != keys.shape
        or values.stride() != keys.stride()
        or tuple(row_strides) != (row_width, head_dim, 1)
        or block_stride < block_size * row_width
        or block_stride % row_width
    ):
        return None
    rows_per_block = block_stride // row_width
    # The view starts at this layer's storage offset. Include the gaps between
    # its pages, then gather only rows belonging to the selected layer.
    shape = ((blocks - 1) * rows_per_block + block_size, heads, head_dim)
    return (
        keys.as_strided(shape, row_strides),
        values.as_strided(shape, row_strides),
        rows_per_block,
    )


def _prefill_geometry(rows):
    """Detect a regular grid of equal-length, complete prompt traversals."""
    if not rows or rows[0][2] != 0:
        return None
    width = rows[-1][2] + 1
    size, remainder = divmod(len(rows), width)
    if size < 1 or width < 2 or remainder:
        return None
    groups = [(id(alloc), depth) for alloc, depth, _ in rows[::width]]
    if len(set(groups)) != size or any(
        ((id(alloc), depth), pos) != (groups[i // width], i % width)
        for i, (alloc, depth, pos) in enumerate(rows)
    ):
        return None
    return size, width


class AscendAttention:
    """Batch compatible queries; borrow only validated host metadata."""

    def __init__(self):
        self._metadata = None
        self._groups = None
        self._geometry = None
        self._write_slots = None
        self._ragged_plan = None
        self._signature = None
        self._direct_decode = False
        self._decode_plan = None
        # Read-only layouts may be shared across recurrent depths. Addresses
        # stay local to each descriptor, and tensors never cross stream keys.
        self._layouts = OrderedDict()
        self._layout_bytes = 0
        self._layout_limit = 64 * 1024 * 1024
        self.layout_reuses = 0
        self.sdpa_calls = 0
        self.batched_prefill_calls = 0
        self.ragged_calls = 0
        self.fallback_calls = 0
        self.continuation_calls = 0

    @staticmethod
    def _stream_key(device):
        if device.type == "npu":
            # Raw npu_stream resolves an ACL handle and drains the task queue.
            # Cache identity only needs the logical, device-scoped stream ID.
            return torch.npu.current_stream(device).stream_id
        if device.type == "cuda":
            return torch.cuda.current_stream(device).cuda_stream
        return None

    def _layout(self, key, build):
        cached = self._layouts.get(key)
        if cached is not None:
            self._layouts.move_to_end(key)
            self.layout_reuses += 1
            return cached[0]
        tensors = build()
        size = sum(t.numel() * t.element_size() for t in tensors if t is not None)
        if size <= self._layout_limit:
            while self._layouts and self._layout_bytes + size > self._layout_limit:
                _, (_, old_size) = self._layouts.popitem(last=False)
                self._layout_bytes -= old_size
            # Bound Python entries too: many tiny short-context plans are common.
            if len(self._layouts) == 8:
                _, (_, old_size) = self._layouts.popitem(last=False)
                self._layout_bytes -= old_size
            self._layouts[key] = (tensors, size)
            self._layout_bytes += size
        return tensors

    def _prepare_decode(self, q, keys, batch, flat_rows, stream):
        lengths = tuple(position + 1 for _, _, position in batch.rows)
        maximum = max(lengths)
        block_size = keys.shape[-3]

        def build():
            positions = torch.arange(maximum, device=q.device)
            valid = None
            if min(lengths) != maximum:
                valid = positions[None, :] < torch.tensor(lengths, device=q.device)[:, None]
            return positions // block_size, positions % block_size, valid

        pages, offsets, valid = self._layout(
            ("decode", q.device, stream, block_size, lengths), build
        )
        rows = len(lengths)
        tables = batch.block_tables
        if len(tables) != rows:
            tables = tables[:rows]
        blocks = tables[:, pages].to(torch.int64)
        flat_keys, _, rows_per_block = flat_rows
        slots = (blocks * rows_per_block + offsets).clamp(0, flat_keys.shape[0] - 1)
        if valid is not None:
            # Avoid reading unwritten bytes in masked columns. Position zero is
            # initialized whenever the cache's prefix check admits this row.
            slots = torch.where(valid, slots, slots[:, :1])
        mask = valid[:, None, None, :] if valid is not None else None
        self._decode_plan = (slots.reshape(-1), mask, rows, maximum)

    def _decode(self, q, keys, values, flat_rows):
        slots, mask, rows, maximum = self._decode_plan
        flat_keys, flat_values, _ = flat_rows
        kv_heads, head_dim = keys.shape[-2:]
        key = flat_keys.index_select(0, slots).reshape(rows, maximum, kv_heads, head_dim)
        value = flat_values.index_select(0, slots).reshape(rows, maximum, kv_heads, head_dim)
        # Real rows form an identity prefix. Avoid gathering Q and scattering
        # the result on every layer.
        query = q if len(q) == rows else q[:rows]
        query = query.reshape(rows, q.shape[1], 1, head_dim)
        self.sdpa_calls += 1
        output = _attend(query, key.transpose(1, 2), value.transpose(1, 2), mask).squeeze(2)
        if len(q) == rows:
            return output
        result = torch.zeros_like(q)
        result[:rows].copy_(output)
        return result

    def _plan(self, sequence_keys, lengths, device, *, packed=False):
        grouped = {}
        for row, (key, length) in enumerate(zip(sequence_keys, lengths, strict=True)):
            if length:
                grouped.setdefault(key, []).append(row)
        planned = []
        for sequence, rows in enumerate(grouped.values()):
            maximum = max(lengths[row] for row in rows)
            indices = torch.tensor(rows, dtype=torch.long, device=device)
            positions = torch.arange(maximum, device=device)
            group_lengths = [lengths[row] for row in rows]
            initial = group_lengths == list(range(1, maximum + 1))
            row_lengths = torch.tensor(group_lengths, device=device)
            mask = (
                positions[None, :] < row_lengths[:, None] if not initial and len(rows) > 1 else None
            )
            # Packed table rows follow sequence order. Query indices still
            # address the flattened Q and output tensors.
            table_row = sequence if packed else rows[0]
            planned.append((table_row, indices, positions, mask, initial, row_lengths))
        return planned

    def _forward(self, q, keys, values, tables, groups, *, flat_rows=None, result=None):
        if result is None:
            result = torch.zeros_like(q)
        block_size = keys.shape[-3]
        self.sdpa_calls += len(groups)
        for table_row, indices, positions, mask, initial, _lengths in groups:
            blocks = tables[table_row, positions // block_size]
            offsets = positions % block_size
            if flat_rows is None:
                k, v = keys[blocks, offsets], values[blocks, offsets]
            else:
                flat_keys, flat_values, rows_per_block = flat_rows
                slots = blocks.to(torch.int64) * rows_per_block + offsets
                slots = slots.clamp(0, flat_keys.shape[0] - 1)
                k, v = flat_keys.index_select(0, slots), flat_values.index_select(0, slots)
            query = q.index_select(0, indices).transpose(0, 1).unsqueeze(0)
            key = k.transpose(0, 1).unsqueeze(0)
            value = v.transpose(0, 1).unsqueeze(0)
            output = (
                _attend(query, key, value, mask, is_causal=initial and indices.numel() > 1)
                .squeeze(0)
                .transpose(0, 1)
            )
            result.index_copy_(0, indices, output)
        return result

    def _batched_prefill(self, q, keys, values, batch, flat_rows, geometry):
        size, width = geometry
        flat_keys, flat_values, rows_per_block = flat_rows
        kv_heads, head_dim = keys.shape[-2:]
        if self._write_slots is None:
            self._write_slots = (
                batch.write_blocks.to(torch.int64) * rows_per_block
                + batch.write_offsets.to(torch.int64)
            ).clamp(0, flat_keys.shape[0] - 1)
        slots = self._write_slots
        key = (
            flat_keys.index_select(0, slots)
            .reshape(size, width, kv_heads, head_dim)
            .transpose(1, 2)
        )
        value = (
            flat_values.index_select(0, slots)
            .reshape(size, width, kv_heads, head_dim)
            .transpose(1, 2)
        )
        query = q.reshape(size, width, q.shape[1], head_dim).transpose(1, 2)
        self.sdpa_calls += 1
        return _attend(query, key, value, is_causal=True).transpose(1, 2).reshape_as(q)

    def _ragged_decode(self, q, keys, values, tables, groups, flat_rows, result):
        """One attention call for independent single-row decode groups."""
        flat_keys, flat_values, rows_per_block = flat_rows
        block_size, kv_heads, head_dim = keys.shape[-3:]
        if self._ragged_plan is None:
            indices = torch.cat([group[1] for group in groups])
            lengths = torch.cat([group[5] for group in groups])
            maximum = max(group[2].numel() for group in groups)
            positions = torch.arange(maximum, device=q.device)
            pages = positions // block_size
            offsets = positions % block_size
            table_rows = torch.tensor([group[0] for group in groups], device=q.device)
            row_tables = tables.index_select(0, table_rows)
            blocks = row_tables[:, pages].to(torch.int64)
            slots = (blocks * rows_per_block + offsets.to(torch.int64)).clamp(
                0, flat_keys.shape[0] - 1
            )
            rows = indices.numel()
            valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
            slots = torch.where(valid, slots, slots[:, :1])
            self._ragged_plan = (indices, maximum, valid[:, None, None, :], slots, rows)
        indices, maximum, mask, slots, rows = self._ragged_plan
        key = flat_keys.index_select(0, slots.reshape(-1)).reshape(
            rows, maximum, kv_heads, head_dim
        )
        value = flat_values.index_select(0, slots.reshape(-1)).reshape(
            rows, maximum, kv_heads, head_dim
        )
        query = q.index_select(0, indices).reshape(rows, q.shape[1], 1, head_dim)
        self.sdpa_calls += 1
        output = _attend(query, key.transpose(1, 2), value.transpose(1, 2), mask).squeeze(2)
        result.index_copy_(0, indices, output)
        return result

    def __call__(self, q, keys, values, tables, lengths):
        groups = self._plan([tuple(row) for row in tables.tolist()], lengths.tolist(), q.device)
        return self._forward(q, keys, values, tables, groups)

    def attend_metadata(self, q, keys, values, batch):
        packed = batch.cu_seqlens_q is not None
        flat_rows = _flat_kv_rows(keys, values)
        stream = self._stream_key(q.device)
        signature = (q.device, q.dtype, q.shape, keys.shape, keys.stride(), values.stride(), stream)
        if self._metadata is None or self._metadata() is not batch or self._signature != signature:
            # Failed preparation must not leave the previous descriptor key
            # pointing at partially replaced groups/addresses.
            self._metadata = None
            self._signature = None
            self._geometry = _prefill_geometry(batch.rows) if len(q) == len(batch.rows) else None
            self._write_slots = None
            self._ragged_plan = None
            self._decode_plan = None
            self._direct_decode = (
                flat_rows is not None
                and len(batch.rows) >= 2
                and all(position > 0 for _, _, position in batch.rows)
                and len({(id(a), depth) for a, depth, _ in batch.rows}) == len(batch.rows)
            )
            self._groups = None
            if self._direct_decode:
                self._prepare_decode(q, keys, batch, flat_rows, stream)
            elif flat_rows is None or self._geometry is None:
                self._groups = self._plan(
                    [(id(allocation), depth) for allocation, depth, _ in batch.rows],
                    [position + 1 for _, _, position in batch.rows],
                    q.device,
                    packed=packed,
                )
            self._metadata = weakref.ref(batch)
            self._signature = signature
        if self._direct_decode:
            self.ragged_calls += 1
            return self._decode(q, keys, values, flat_rows)
        if flat_rows is None:
            self.fallback_calls += 1
            return self._forward(q, keys, values, batch.block_tables, self._groups)
        if self._geometry is not None:
            self.batched_prefill_calls += 1
            return self._batched_prefill(q, keys, values, batch, flat_rows, self._geometry)
        ragged, remaining = [], []
        for group in self._groups:
            if not group[4] and group[1].numel() == 1:
                ragged.append(group)
            else:
                remaining.append(group)
        # A single row gains nothing from batching but pays extra plan construction.
        if len(ragged) < 2:
            remaining.extend(ragged)
            ragged = []
        result = self._forward(q, keys, values, batch.block_tables, remaining, flat_rows=flat_rows)
        if ragged:
            self.ragged_calls += 1
            result = self._ragged_decode(
                q, keys, values, batch.block_tables, ragged, flat_rows, result
            )
        return result


class AscendPagedPrefill:
    """Run one paged TND attention for a mixed or nonzero-start prefill batch."""

    def __init__(self, fused_attention):
        self.fused_attention = fused_attention
        self.calls = 0
        self.plans = 0
        self._batch = None
        self._stream = None
        self._mask = None
        self._page_bases = None

    def __call__(self, q, keys, values, layer, batch):
        ranges = batch.packed_ranges
        if (
            not ranges
            # A later cold chunk also has start > 0. Only route a single range
            # after this allocation actually borrowed a prefix at admission.
            or (
                len(ranges) == 1
                and not 0 < ranges[0].allocation.reused_prefix_tokens <= ranges[0].start
            )
            or batch.max_seqlen_q <= 1
            or len(q) != len(batch.rows)
            or batch.cu_seqlens_q is None
            or keys.shape[2:] != (16, 16, 128)
            or q.shape[1:] != (16, 128)
            or not keys.is_contiguous()
            or not values.is_contiguous()
            or q.dtype != torch.bfloat16
        ):
            return None

        # Host ranges and the device table describe the same validated traversal.
        # Read the host lengths to avoid synchronizing the NPU on every layer.
        stream = (q.device, AscendAttention._stream_key(q.device))
        if stream != self._stream:
            self._stream = stream
            self._batch = None
            self._mask = None
        layers = keys.size(1)
        if self._batch is None or self._batch() is not batch:
            self._batch = None
            self._page_bases = None
            if not all(seq.start == 0 and seq.end == ranges[0].end for seq in ranges):
                if self._mask is None:
                    # CANN sparse_mode=3 takes a compressed right-aligned causal mask.
                    # Build once on CPU, then upload the same format as the hardware probe.
                    self._mask = (
                        torch.ones(2048, 2048, dtype=torch.bool, device="cpu").triu_(1).to(q.device)
                    )
                self._q_ends = list(accumulate(seq.end - seq.start for seq in ranges))
                self._kv_lengths = [seq.end for seq in ranges]
                table = batch.block_tables
                # Fill padding with a valid page of the same sequence; actual lengths
                # determine visibility. Factor out the layer-independent page stride.
                self._page_bases = torch.where(table < 0, table[:, :1], table) * layers
                self.plans += 1
            self._batch = weakref.ref(batch)
        if self._page_bases is None:
            return None

        # Pool order is [block, model layer, token, KV head, channel]. A view and
        # the mapped page IDs avoid gathering or making a layer slice contiguous.
        key = keys.view(-1, 16, 16 * 128)
        value = values.view_as(key)
        output, _ = self.fused_attention(
            q.contiguous(),
            key,
            value,
            input_layout="TND",
            block_size=16,
            block_table=self._page_bases + layer,
            actual_seq_lengths=self._q_ends,
            actual_seq_lengths_kv=self._kv_lengths,
            num_heads=16,
            num_key_value_heads=16,
            scale=128**-0.5,
            sparse_mode=3,
            inner_precise=0,
            atten_mask=self._mask,
        )
        self.calls += 1
        return output
