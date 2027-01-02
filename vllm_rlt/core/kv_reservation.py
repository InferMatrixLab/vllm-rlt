"""Reserve entry KV and undo provisional allocations for the loop scheduler."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.request import RequestStatus

from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.state import _RequestState, _SpanProgress

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig

_KVCACHE_MANAGER_PARAMS = inspect.signature(KVCacheManager.__init__).parameters


def _sliding_window_retained_tokens(manager: SlidingWindowManager) -> int:
    retained = getattr(manager, "num_retained_tokens", None)
    if retained is not None:
        return int(retained)
    # vLLM 0.34: get_num_skipped_tokens(n) = max(0, n - sliding_window + 1 - extra_retained_tokens)
    return int(
        getattr(manager, "sliding_window") - 1 + getattr(manager, "extra_retained_tokens", 0)
    )


class LoopKVCacheManager(KVCacheManager):
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        block_size: int,
        hash_block_size: int,
        *,
        enable_caching: bool,
        collect_stats: bool,
    ) -> None:
        stats_kwarg: dict[str, Any] = (
            {"collect_stats": collect_stats}
            if "collect_stats" in _KVCACHE_MANAGER_PARAMS
            else {"log_stats": collect_stats}
        )
        super().__init__(
            kv_cache_config,
            max_model_len,
            block_size,
            hash_block_size,
            max_in_flight_tokens=None,
            enable_caching=enable_caching,
            num_hash_lookahead_tokens=0,
            **stats_kwarg,
        )
        managers = self.coordinator.single_type_managers
        self._cached_states = tuple(
            m for m in managers if isinstance(m, MambaManager) and m.enable_caching
        )
        # Only these exact managers use append-only allocation and at most
        # leading sliding-window evictions. Other managers own their policy.
        self._reusable_groups = (
            tuple(
                (m, _sliding_window_retained_tokens(m) if type(m) is SlidingWindowManager else None)
                for m in managers
            )
            if all(type(m) in (FullAttentionManager, SlidingWindowManager) for m in managers)
            else ()
        )

    def needs_prefill_commit(self, work: _SpanProgress) -> bool:
        # Mamba tracks a single pending chunk range per request. Publish its
        # checkpoint or partial state before another allocation replaces it.
        return any(
            m.has_prefill_checkpoint_blocks
            or work.token_start % m.block_size
            or (not work.produces_token and work.token_count % m.block_size)
            for m in self._cached_states
        )

    def can_reuse_slots(self, request: LoopRequest, num_new_tokens: int) -> bool:
        """Check for a no-op allocation with delayed caching and no prefix hits."""
        if not self._reusable_groups or request.status != RequestStatus.RUNNING:
            return False
        request_id = request.request_id
        computed = min(request.num_computed_tokens, self.max_model_len)
        end = min(computed + num_new_tokens, self.max_model_len)
        processed = max(0, computed - request.num_in_flight_tokens)
        null = self.block_pool.null_block
        for manager, retained in self._reusable_groups:
            table = manager.req_to_blocks.get(request_id)
            size = manager.block_size
            if not table or end > len(table) * size or request_id in manager._partial_hit_reqs:
                return False
            if retained is not None:
                skipped = (processed - retained) // size
                # Upstream scans backward from the last skipped block and
                # stops at the first null. Preserve each newly due eviction.
                if skipped > 0 and table[min(skipped, len(table)) - 1] is not null:
                    return False
        return True


@dataclass(slots=True)
class EntryCheckpoint:
    """Undo an entry that fails to make a conditional dispatch legal."""

    state: _RequestState
    status: RequestStatus
    num_computed_tokens: int
    next_chunk_id: int
    ready_since_dispatch: int | None
    new_block_ids: tuple[list[int], ...] | None
    group_lengths: list[tuple[int, int, int]]

    @classmethod
    def capture(cls, kv_cache_manager: KVCacheManager, state: _RequestState) -> EntryCheckpoint:
        req = state.request
        lengths = [
            (
                len(m.req_to_blocks.get(req.request_id, ())),
                len(m.new_block_ids),
                len(m._pending_cow_copies),
            )
            for m in kv_cache_manager.coordinator.single_type_managers
        ]
        return cls(
            state,
            req.status,
            req.num_computed_tokens,
            state.next_chunk_id,
            state.ready_since_dispatch,
            state.new_block_ids,
            lengths,
        )

    def rollback(self, kv_cache_manager: KVCacheManager, work: _SpanProgress) -> None:
        state = self.state
        req = state.request
        # Inkling/Ouro use full and sliding attention tables. Extending a live
        # request appends pages; an admission can also take shared prefix refs.
        # Delayed caching keeps unwritten pages out of the prefix cache.
        if self.status != RequestStatus.RUNNING:
            kv_cache_manager.free(req)
        for manager, (size, zeros, copies) in zip(
            kv_cache_manager.coordinator.single_type_managers, self.group_lengths, strict=True
        ):
            if self.status == RequestStatus.RUNNING:
                table = manager.req_to_blocks[req.request_id]
                kv_cache_manager.block_pool.free_blocks(reversed(table[size:]))
                del table[size:]
            del manager.new_block_ids[zeros:]
            for endpoints in manager._pending_cow_copies[copies:]:
                kv_cache_manager.block_pool.free_blocks(endpoints)
            del manager._pending_cow_copies[copies:]
        del state.spans[work.token_start]
        req.status, req.num_computed_tokens = self.status, self.num_computed_tokens
        state.next_chunk_id, state.ready_since_dispatch = (
            self.next_chunk_id,
            self.ready_since_dispatch,
        )
        state.new_block_ids = self.new_block_ids


def blocks_for_full_request(
    kv_cache_manager: KVCacheManager,
    request: LoopRequest,
    total_computed: int,
    new_computed_blocks: tuple[Sequence[KVCacheBlock], ...] | None = None,
) -> int:
    """Return unallocated KV blocks needed to finish `request` from `total_computed`."""
    full_num_tokens = min(request.num_tokens, kv_cache_manager.max_model_len)
    if total_computed >= full_num_tokens:
        return 0
    return kv_cache_manager.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=full_num_tokens,
        new_computed_blocks=(
            kv_cache_manager.empty_kv_cache_blocks.blocks
            if new_computed_blocks is None
            else new_computed_blocks
        ),
        num_encoder_tokens=0,
        total_computed_tokens=total_computed,
        num_local_computed_tokens=total_computed,
        num_tokens_main_model=full_num_tokens,
        apply_admission_cap=True,
        prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
    )


def reserve_slots(
    kv_cache_manager: KVCacheManager,
    request: LoopRequest,
    num_tokens: int,
    hit_blocks: KVCacheBlocks,
    hit_count: int,
    *,
    full_sequence_must_fit: bool = False,
    reserved_blocks: int = 0,
    num_lookahead_tokens: int = 0,
) -> KVCacheBlocks | None:
    if full_sequence_must_fit and reserved_blocks > 0:
        needed = blocks_for_full_request(
            kv_cache_manager, request, request.num_computed_tokens + hit_count, hit_blocks.blocks
        )
        watermark = (
            kv_cache_manager.watermark_blocks
            if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            else 0
        )
        if needed + watermark + reserved_blocks > kv_cache_manager.block_pool.get_num_free_blocks():
            return None
    # Publish prefix blocks only after the terminal operation completes.
    return kv_cache_manager.allocate_slots(
        request,
        num_tokens,
        num_new_computed_tokens=hit_count,
        new_computed_blocks=hit_blocks,
        num_lookahead_tokens=num_lookahead_tokens,
        delay_cache_blocks=True,
        full_sequence_must_fit=full_sequence_must_fit and not reserved_blocks,
        reserved_blocks=reserved_blocks,
    )


def append_new_block_ids(
    kv_cache_manager: KVCacheManager,
    state: _RequestState,
    blocks: KVCacheBlocks,
) -> None:
    new_blocks = (
        None
        if blocks is kv_cache_manager.empty_kv_cache_blocks
        else blocks.get_block_ids(allow_none=True)
    )
    if new_blocks is not None:
        if state.new_block_ids is not None:
            new_blocks = tuple(
                old + new for old, new in zip(state.new_block_ids, new_blocks, strict=True)
            )
        state.new_block_ids = new_blocks


def commit_reservation(
    kv_cache_manager: KVCacheManager,
    state: _RequestState,
    work: _SpanProgress,
    blocks: KVCacheBlocks,
    hit_count: int,
) -> None:
    request = state.request
    request.num_computed_tokens += hit_count
    request.status = RequestStatus.RUNNING
    append_new_block_ids(kv_cache_manager, state, blocks)
    state.spans[work.token_start] = work
    state.ready_since_dispatch = None
    state.next_chunk_id += 1


def discard_failed_entry(kv_cache_manager: KVCacheManager, state: _RequestState) -> None:
    """Drop empty admission tables while retaining the KV of running requests."""
    if state.request.status != RequestStatus.RUNNING:
        kv_cache_manager.free(state.request)


def reset_preempted_request(state: _RequestState) -> None:
    """Reset progress for KV recomputation after the victim's blocks are freed."""
    request = state.request
    state.ready_since_dispatch = None
    state.spans.clear()
    state.next_chunk_id = 0
    request.num_computed_tokens = 0
    request.status = RequestStatus.PREEMPTED
    request.num_preemptions += 1
