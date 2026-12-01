"""Store Inkling activations by token span or by a reusable MRv2 decode slot."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.models.inkling_state_io import gather_state_rows, store_state_rows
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
    move_rows: bool = False

    @torch.inference_mode()
    def unpack(self) -> None:
        # Use the physical order of the preceding op and exclude padding rows.
        if self.pool is None:
            if self.move_rows and self.state.uses_graph_stack:
                stack = torch.empty_like(self.state.stack)
                live = self.state.num_blocks + 1
                stack[:live].copy_(self.state.stack[:live])
                self.state.stack = stack
                self.state.uses_graph_stack = False
            self.state.store_rows(self.spans, self.store, copy=not self.move_rows)
        else:
            assert self.indices is not None
            self.pool.store(self.state, self.spans, self.store, self.slots, self.indices)
