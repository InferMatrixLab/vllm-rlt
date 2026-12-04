"""Prefix-aware admission on a four-depth pool, using small CPU KV heads."""

import pytest

from vllm_rlt import SamplingParams, SchedulerConfig
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from vllm_rlt.core.scheduler import Scheduler
from vllm_rlt.request import Request


@pytest.mark.parametrize(
    "cache_on,limit,residents,active_blocks",
    [(False, 4, 4, 4224), (True, 4, 4, 1920), (False, 32, 5, 5280), (True, 32, 15, 5088)],
)
def test_prefix_sharing_under_fixed_capacity(cache_on, limit, residents, active_blocks):
    cache = KVCacheManager(1, 1, 2, 5280, 16, 4, enable_prefix_caching=cache_on)
    shared = list(range(3072))
    if cache_on:
        assert cache.allocate("donor", len(shared))
        cache.mark_imported_prefix("donor", len(shared))
        cache.publish_prefix("donor", shared, len(shared))
        cache.free("donor")
    scheduler = Scheduler(
        SchedulerConfig(max_num_seqs=limit, max_num_batched_tokens=1024, prefill_chunk_size=256),
        cache,
    )
    sample = SamplingParams(max_tokens=128, min_loops=4, max_loops=4)
    for i in range(32):
        scheduler.add_request(Request(str(i), shared + [3072 + i] * 1024, sample))
    batch = scheduler.schedule()
    assert len(cache._allocations) == residents
    assert cache.num_used_blocks == active_blocks
    assert len(batch.requests) == 4 and batch.num_tokens == 1024
    assert {r.token_start for r in batch.requests} == ({3072} if cache_on else {0})
    prefix = cache.lookup_prefix(shared + [3072])
    assert len(prefix) == (192 if cache_on else 0)
    for rid in cache._allocations:
        assert tuple(zip(*cache.plane_block_tables(rid)))[: len(prefix)] == prefix
    for rid in list(scheduler.requests):
        scheduler.abort(rid)
    assert cache.num_used_blocks == 0
    assert all(cache._refs[b] == 1 for page in prefix for b in page)
