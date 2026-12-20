"""Propose a bounded FIFO prefix without changing the allocator or ready queues."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm_rlt.core.batch_builder import LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyWork
    from vllm_rlt.core.scheduler import LoopScheduler
    from vllm_rlt.core.state import _RequestState


def _blocks(s: LoopScheduler, state: _RequestState, end: int) -> int:
    """Ask the pinned allocator without freeing, reserving, or reclaiming pages."""
    req = state.request
    kv = s._kv_cache_manager
    return kv.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=min(end, s.max_model_len),
        new_computed_blocks=kv.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=req.num_computed_tokens,
        num_local_computed_tokens=req.num_computed_tokens,
        num_tokens_main_model=end,
        apply_admission_cap=False,
        prefill_end=max(req.num_prompt_tokens, req.num_tokens - 1),
    )


def _entry_start(state: _RequestState) -> int:
    tail = next(reversed(state.spans.values()), None)
    return tail.token_start + tail.token_count if tail else state.request.num_computed_tokens


def _future_capacity(item: ReadyWork, ordinary: int, width: int) -> tuple[int, int]:
    """Nominal later chunks and spare positions if this dispatch runs unshared."""
    rest = item.state.request.num_prompt_tokens - _entry_start(item.state) - ordinary
    if rest < 0:
        return 0, 0
    chunks = (rest + width - 1) // width
    return chunks, chunks * width - rest


def share_prefill(builder: LoopBatchBuilder, ordinary: list[ReadyWork]) -> list[ReadyWork] | None:
    """Keep Decode slots and running owners. Only shrink the last Prefill slice."""
    queue = builder.queues.prelude
    if len(queue.prefill) < 2 or builder.queues.aging_candidates(promote_waiter=False):
        return None
    tokens, slots, local = builder.get_decode_reserved_batch_limits(queue.ordered_work)
    budget = min(tokens - local, builder.prefill_capacity)
    if len(ordinary) >= slots or budget < 2:
        return None

    running = 0
    for index, item in enumerate(queue.prefill):
        if item.progress is not None:
            return None
        if item.state.request.status != RequestStatus.RUNNING:
            break
        running += item.token_count
    else:
        return None
    # Do not replace natural admissions, nor bypass a blocked running entry.
    if running < budget or any(w.state.request.status != RequestStatus.RUNNING for w in ordinary):
        return None
    last = next((i for i in reversed(range(len(ordinary))) if ordinary[i].prefill), None)
    if last is None:
        return None
    tail = ordinary[last]
    s = builder.scheduler
    width = min(builder.max_num_tokens, s.prefill_chunk_size)
    chunks, spare = _future_capacity(tail, tail.token_count, width)
    limit = min(budget // 2, tail.token_count - 1, spare)
    if queue.prefill[index].state.request.num_prompt_tokens > limit:
        return None

    kv = s._kv_cache_manager
    room = kv.block_pool.get_num_free_blocks() - kv.watermark_blocks
    for item in ordinary:
        if item is not tail:
            room -= _blocks(s, item.state, _entry_start(item.state) + item.token_count)
    end = _entry_start(tail.state) + tail.token_count
    grant = debit = joined = 0
    # Bound the work and the number of new streams even for tiny prompts.
    count = min(2, slots - len(ordinary))
    for item in queue.prefill[index : index + count]:
        req = item.state.request
        proposed = grant + item.token_count
        if (
            item.progress is not None
            or req.status != RequestStatus.WAITING
            or req.num_computed_tokens
            or item.token_count != req.num_prompt_tokens
            or proposed > limit
        ):
            break
        # Prefill produces token one. Price one subsequent decode per
        # stream and nominal remaining chunk, without reserving future KV.
        debit += min(chunks, max(0, req.max_tokens - 1))
        if proposed + debit > spare:
            break
        room -= _blocks(s, item.state, item.token_count)
        if _blocks(s, tail.state, end - proposed) > room:
            break
        joined += 1
        grant = proposed
    if not grant:
        return None
    shared = ordinary + queue.prefill[index : index + joined]
    shared[last] = replace(tail, token_count=tail.token_count - grant)
    return shared
