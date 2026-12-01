"""Reserve entry KV and undo provisional allocations for the loop scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.request import RequestStatus

from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.state import _RequestState, _SpanProgress


@dataclass(slots=True)
class EntryCheckpoint:
    """Undo an entry that fails to make a conditional dispatch legal."""

    state: _RequestState
    status: RequestStatus
    computed: int
    chunk: int
    ready_dispatch: int | None
    newly_allocated: tuple[list[int], ...] | None
    group_lengths: list[tuple[int, int, int]]

    @classmethod
    def before(cls, kv: KVCacheManager, state: _RequestState) -> EntryCheckpoint:
        req = state.request
        lengths = [
            (
                len(m.req_to_blocks.get(req.request_id, ())),
                len(m.new_block_ids),
                len(m._pending_cow_copies),
            )
            for m in kv.coordinator.single_type_managers
        ]
        return cls(
            state,
            req.status,
            req.num_computed_tokens,
            state.next_chunk_id,
            state.ready_dispatch,
            state.newly_allocated,
            lengths,
        )

    def rollback(self, kv: KVCacheManager, work: _SpanProgress) -> None:
        state = self.state
        req = state.request
        # Inkling/Ouro use full and sliding attention tables. Extending a live
        # request appends pages; an admission can also take shared prefix refs.
        # Delayed caching keeps unwritten pages out of the prefix cache.
        if self.status != RequestStatus.RUNNING:
            kv.free(req)
        for manager, (size, zeros, copies) in zip(
            kv.coordinator.single_type_managers, self.group_lengths, strict=True
        ):
            if self.status == RequestStatus.RUNNING:
                table = manager.req_to_blocks[req.request_id]
                kv.block_pool.free_blocks(reversed(table[size:]))
                del table[size:]
            del manager.new_block_ids[zeros:]
            for endpoints in manager._pending_cow_copies[copies:]:
                kv.block_pool.free_blocks(endpoints)
            del manager._pending_cow_copies[copies:]
        del state.spans[work.start]
        req.status, req.num_computed_tokens = self.status, self.computed
        state.next_chunk_id, state.ready_dispatch = self.chunk, self.ready_dispatch
        state.newly_allocated = self.newly_allocated


def entry_start(kv: KVCacheManager, state: _RequestState) -> tuple[int, KVCacheBlocks, int]:
    """Resolve the next absolute token position, including any reusable prefix."""
    request = state.request
    start = request.num_computed_tokens
    hit_blocks, hit_count = kv.empty_kv_cache_blocks, 0
    if state.spans:
        last = next(reversed(state.spans.values()))
        start = last.start + last.token_count
    elif not state.known_to_worker and start == 0:
        hit_blocks, hit_count, _ = kv.get_computed_blocks(request)
    return start + hit_count, hit_blocks, hit_count


def reserve_slots(
    kv: KVCacheManager,
    request: LoopRequest,
    num_tokens: int,
    hit_blocks: KVCacheBlocks,
    hit_count: int,
) -> KVCacheBlocks | None:
    # Publish prefix blocks only after the terminal operation completes.
    return kv.allocate_slots(
        request,
        num_tokens,
        num_new_computed_tokens=hit_count,
        new_computed_blocks=hit_blocks,
        delay_cache_blocks=True,
    )


def commit_reservation(
    state: _RequestState, work: _SpanProgress, blocks: KVCacheBlocks, hit_count: int
) -> None:
    request = state.request
    request.num_computed_tokens += hit_count
    request.status = RequestStatus.RUNNING
    new_blocks = blocks.get_block_ids()
    if state.newly_allocated is not None:
        new_blocks = tuple(
            old + new for old, new in zip(state.newly_allocated, new_blocks, strict=True)
        )
    state.newly_allocated = new_blocks
    state.spans[work.start] = work
    state.ready_dispatch = None
    state.next_chunk_id += 1


def discard_failed_entry(kv: KVCacheManager, state: _RequestState) -> None:
    """Drop empty admission tables while retaining the KV of running requests."""
    if state.request.status != RequestStatus.RUNNING:
        kv.free(state.request)


def reset_preempted_request(state: _RequestState) -> None:
    """Reset progress for KV recomputation after the victim's blocks are freed."""
    request = state.request
    state.known_to_worker = False
    state.ready_dispatch = None
    state.spans.clear()
    state.next_chunk_id = 0
    request.num_computed_tokens = 0
    request.status = RequestStatus.PREEMPTED
    request.num_preemptions += 1
