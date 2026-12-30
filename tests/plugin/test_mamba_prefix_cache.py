"""CPU scheduler regressions using vLLM's actual Mamba cache manager."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_group_id, get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.scheduler import LoopScheduler


def make_mamba_scheduler(
    *,
    async_scheduling=False,
    async_scheduling_depth=2,
    retention=None,
    attn_block_size=64,
    max_num_seqs=1,
    max_num_batched_tokens=64,
):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            async_scheduling=async_scheduling,
            async_scheduling_depth=async_scheduling_depth,
        ),
        model_config=SimpleNamespace(
            architecture="Inkling2LoopForConditionalGeneration",
            hf_text_config=SimpleNamespace(
                model_type="inkling2_model", num_loop_passes=3, loop_config={"is_varloop": True}
            ),
            max_model_len=256,
            return_sampling_mask=False,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
        lora_config=None,
        speculative_config=None,
        additional_config={},
    )
    attention = AttentionSpec(
        block_size=attn_block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    state = MambaSpec(block_size=64, shapes=((1,),), dtypes=(torch.float16,))
    groups = [
        KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention)}),
        KVCacheGroup.from_layers(
            {"state": MambaManager.layer_config(state, enable_prefix_caching=True)}
        ),
    ]
    cache_config = KVCacheConfig(256, [], groups, prefix_cache_retention_interval=retention)
    scheduler_cls = LoopAsyncScheduler if async_scheduling else LoopScheduler
    scheduler = scheduler_cls(config, cache_config, None, 64, 16)
    coordinator = scheduler._kv_cache_manager.coordinator
    assert coordinator.enable_partial_hash_hits
    return scheduler, coordinator.single_type_managers[1]


def make_seed(name, *, loops=None, max_tokens):
    init_none_hash(sha256)
    return request(
        name,
        loops=loops,
        prompt=list(range(64)),
        block_hasher=get_request_block_hasher(16, sha256),
        max_tokens=max_tokens,
    )


def finish(scheduler, seed):
    while scheduler.has_request(seed.request_id):
        complete(scheduler, scheduler.schedule())


def finish_prefill(scheduler, seed):
    while seed.num_computed_tokens < seed.num_prompt_tokens:
        complete(scheduler, scheduler.schedule())


def publication_ends(publish):
    return [call.args[1] for call in publish.call_args_list]


def cached_pages_at(cache, end):
    return {
        get_group_id(block.block_hash): block
        for block in cache.block_pool.blocks
        if block.block_hash is not None and block.block_hash_num_tokens == end
    }


def test_mamba_release_cannot_join_shallow_state_to_full_depth_attention():
    scheduler, _ = make_mamba_scheduler(retention=0)
    cache = scheduler._kv_cache_manager
    full = make_seed("full", loops=3, max_tokens=66)
    shallow = make_seed("shallow", loops=2, max_tokens=66)
    with patch.object(cache, "cache_blocks", wraps=cache.cache_blocks) as publish:
        scheduler.add_request(full)
        finish_prefill(scheduler, full)
        publish.reset_mock()
        finish(scheduler, full)
        full_decode_ends = publication_ends(publish)
        full_pages = cached_pages_at(cache, 128)
        recurrent = full_pages[1]
        assert recurrent.ref_cnt == 0
        assert cache.block_pool._maybe_evict_cached_block(recurrent)
        assert cached_pages_at(cache, 128).keys() == full_pages.keys() - {1}

        scheduler.add_request(shallow)
        finish_prefill(scheduler, shallow)
        publish.reset_mock()
        finish(scheduler, shallow)
        shallow_decode_ends = publication_ends(publish)
    assert full.num_computed_tokens == shallow.num_computed_tokens == 129
    assert list(full.all_token_ids) == list(shallow.all_token_ids)

    probe = request(
        "reader",
        prompt=[*shallow.all_token_ids, 99],
        block_hasher=get_request_block_hasher(16, sha256),
    )
    blocks, hit, _ = cache.get_computed_blocks(probe)
    matched = [
        [(block.block_hash_num_tokens, block.block_id) for block in group if not block.is_null]
        for group in blocks.blocks
    ]
    after = cached_pages_at(cache, 128)
    full_attention = full_pages.get(0)
    shallow_recurrent = after[1]
    print(
        f"joint_hit={hit} matched_by_group={matched} "
        f"full_attention_at_128={full_attention.block_id if full_attention is not None else None} "
        f"evicted_full_mamba_at_128={recurrent.block_id} "
        f"new_shallow_mamba_at_128={shallow_recurrent.block_id} "
        f"full_decode_calls={len(full_decode_ends)} shallow_decode_calls={len(shallow_decode_ends)}"
    )
    if hit == 128:
        assert blocks.blocks[0][-1] is full_attention
        assert blocks.blocks[1][-1] is shallow_recurrent
    assert hit == shallow.num_prompt_tokens
    assert full_decode_ends == shallow_decode_ends == []


@pytest.mark.parametrize("depth", [2, 3])
def test_mamba_async_decode_does_not_consume_lookahead_range(depth):
    scheduler, mamba = make_mamba_scheduler(async_scheduling=True, async_scheduling_depth=depth)
    cache = scheduler._kv_cache_manager
    seed = make_seed("seed", max_tokens=4)
    scheduler.add_request(seed)
    finish_prefill(scheduler, seed)

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    (span,) = coda.spans
    assert (span.token_start, span.token_end) == (64, 65)
    initial_range = mamba._req_chunk_ranges[seed.request_id]
    assert initial_range == (64, 65)

    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE
    (next_span,) = prelude.spans
    assert (next_span.token_start, next_span.token_end) == (65, 66)
    assert seed.num_computed_tokens == 64
    overwritten_range = mamba._req_chunk_ranges[seed.request_id]
    assert overwritten_range == (64, 66)
    early = scheduler.schedule() if depth == 3 else None
    if early is not None:
        assert early.op is LoopOp.CORE and early.spans[0].token_start == 65
        assert mamba._req_chunk_ranges[seed.request_id] == overwritten_range

    with (
        patch.object(cache, "cache_blocks", wraps=cache.cache_blocks) as publish,
        patch.object(
            mamba, "_record_mid_block_states", wraps=mamba._record_mid_block_states
        ) as record,
    ):
        complete(scheduler, coda)
        assert seed.num_computed_tokens == 65
        consumed = [call.args[1:] for call in record.call_args_list]
        after_coda = mamba._req_chunk_ranges.get(seed.request_id)
        complete(scheduler, prelude)
        if early is not None:
            complete(scheduler, early)
        finish(scheduler, seed)

    decode_ends = publication_ends(publish)
    print(
        f"initial_range={initial_range} overwritten_range={overwritten_range} "
        f"consumed_by_first_coda={consumed} after_first_coda={after_coda} "
        f"decode_ends={decode_ends}"
    )
    assert consumed == []
    assert after_coda == overwritten_range
    assert decode_ends == []


def test_mamba_prefill_replay_keeps_prompt_boundary():
    scheduler, _ = make_mamba_scheduler()
    cache = scheduler._kv_cache_manager
    seed = make_seed("seed", max_tokens=8)
    scheduler.add_request(seed)
    while seed.num_computed_tokens < 66:
        complete(scheduler, scheduler.schedule())
    assert seed.num_tokens == 67
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    scheduler.max_num_scheduled_tokens = scheduler.prefill_chunk_size = 128

    with patch.object(cache, "cache_blocks", wraps=cache.cache_blocks) as publish:
        while seed.num_computed_tokens < 67:
            plan = scheduler.schedule()
            (span,) = plan.spans
            assert span.prefill and span.token_start == 0 and span.token_end == 67
            complete(scheduler, plan)

    assert publication_ends(publish) == [64]


@pytest.mark.parametrize("prompt_len,chunk_size", [(33, 32), (64, 32), (128, 64)])
def test_async_prefill_preserves_mamba_state(prompt_len, chunk_size):
    scheduler, _ = make_mamba_scheduler(
        async_scheduling=True,
        async_scheduling_depth=3,
        attn_block_size=16,
        max_num_batched_tokens=chunk_size,
    )
    cache = scheduler._kv_cache_manager
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    prompt = list(range(prompt_len))
    req = request("seed", prompt=prompt, block_hasher=hasher, max_tokens=3)
    scheduler.add_request(req)
    pending = []
    copied_at = []
    early = set()
    for _ in range(48):
        if not scheduler.has_request("seed"):
            break
        plan = scheduler.schedule()
        if plan.spans:
            (span,) = plan.spans
            if plan.kv_cache_block_copies:
                copied_at.append(span.token_start)
            if span.token_start > req.num_computed_tokens:
                early.add(span.token_start)
        pending.append(plan)
        if len(pending) == 3 or not plan.spans:
            complete(scheduler, pending.pop(0))

    assert req.is_finished()
    if prompt_len == 33:
        # Preserve state at 32 before the next chunk writes to the same page.
        assert copied_at == [32]
    if chunk_size == 64:
        assert {64, 128} <= early
    cache.new_step_starts()
    probe = request("probe", prompt=prompt + [150], block_hasher=hasher, max_tokens=1)
    assert cache.get_computed_blocks(probe)[1] == (32 if prompt_len == 33 else prompt_len)


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_mamba_partial_hit_emits_cow_copies_zeroing_and_clears_step_cache(async_scheduling):
    scheduler, mamba = make_mamba_scheduler(
        async_scheduling=async_scheduling,
        attn_block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=32,
    )
    cache = scheduler._kv_cache_manager
    attn = cache.coordinator.single_type_managers[0]
    free_before = cache.block_pool.get_num_free_blocks()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)

    # First chunk ends at 32 (< mamba block_size 64) on a 33-token prompt, caching a partial
    # Mamba tail block; the subsequent decode triggers a partial-block CoW copy.
    first = request("first", prompt=list(range(33)), block_hasher=hasher, max_tokens=3)
    scheduler.add_request(first)
    zeroed_ids, cow_copies = [], []
    for _ in range(40):
        if not scheduler.has_request(first.request_id):
            break
        plan = scheduler.schedule()
        if plan.total_num_scheduled_tokens == 0:
            break
        if plan.new_block_ids_to_zero:
            zeroed_ids.extend(plan.new_block_ids_to_zero)
        if plan.kv_cache_block_copies:
            cow_copies.extend(plan.kv_cache_block_copies)
        complete(scheduler, plan)

    assert first.is_finished()
    assert zeroed_ids
    assert not attn.new_block_ids
    assert cow_copies
    assert not mamba._pending_cow_copies

    # Next request matches the 32-token cached prefix and must advance without stalling.
    second = request(
        "second",
        prompt=list(range(32)) + list(range(200, 210)),
        block_hasher=hasher,
        max_tokens=2,
    )
    scheduler.add_request(second)
    second_copies = []
    for _ in range(40):
        if not scheduler.has_request(second.request_id):
            break
        plan = scheduler.schedule()
        assert plan.total_num_scheduled_tokens > 0
        if plan.kv_cache_block_copies:
            second_copies.extend(plan.kv_cache_block_copies)
        complete(scheduler, plan)

    assert second.is_finished()
    assert second_copies
    assert not mamba._pending_cow_copies
    assert scheduler.reset_prefix_cache()
    assert cache.block_pool.get_num_free_blocks() == free_before
