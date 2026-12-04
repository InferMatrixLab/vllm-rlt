"""Leaf eviction across the prompt/decode boundary and shared live allocations."""

import torch

from vllm_rlt.core.kv_cache_manager import KVCacheManager


def test_two_generated_chains_share_their_ancestors_after_pressure():
    cache = KVCacheManager(2, 1, 4, 40, 16, 4, enable_prefix_caching=True)
    first = list(range(97))
    second = first[:64] + list(range(200, 233))
    for rid, history, prompt_len in (("old", first, 32), ("branch", second, 80)):
        hit = cache.lookup_prefix(history)
        assert len(hit) == (0 if rid == "old" else 4)
        assert cache.allocate(rid, 97, prefix=hit)
        cache.mark_imported_prefix(rid, 96, start=16 * len(hit))
        cache.publish_prefix(rid, history[:prompt_len], prompt_len)
        cache.publish_generated_prefix(rid, history[:prompt_len], history[prompt_len:])
        cache.publish_generated_prefix(rid, history[:prompt_len], history[prompt_len:])
        cache.free(rid)
    fork = list(cache._prefix_keys(first))[3]
    assert cache._prefix_child_counts[fork] == 2
    assert len(cache._prefixes) == 8
    assert cache.allocate("pressure", 48)
    assert len(cache.lookup_prefix(first)) == 5
    assert len(cache.lookup_prefix(second)) == 6
    assert cache._prefix_child_counts[fork] == 2
    cache.free("pressure")
    assert cache.allocate("drain", 160)
    assert not cache._prefixes and not cache._prefix_parents and not cache._prefix_child_counts
    cache.free("drain")
    assert len(set(cache._free_blocks)) == cache.num_blocks and not any(cache._refs)


def test_evicting_a_live_generated_leaf_preserves_physical_kv():
    cache = KVCacheManager(2, 1, 4, 16, 16, 4, enable_prefix_caching=True)
    history = list(range(33))
    assert cache.allocate("donor", 32)
    allocated = [b for table in cache.plane_block_tables("donor") for b in table]
    cache.key_cache[allocated] = 1
    cache.value_cache[allocated] = 2
    cache.mark_imported_prefix("donor", 32)
    cache.publish_prefix("donor", history[:16], 16)
    cache.publish_generated_prefix("donor", history[:16], history[16:])
    cache.free("donor")
    prefix = cache.lookup_prefix(history)
    assert len(prefix) == 2 and cache.allocate("live", 32, prefix=prefix)
    live = [b for group in prefix for b in group]
    assert cache.allocate("other", 32)
    cache.mark_imported_prefix("other", 32)
    cache.publish_prefix("other", [99] * 32, 32)
    cache.free("other")
    # Cold indexed leaves may themselves have an active owner. Evicting such
    # an entry releases zero physical blocks; reclamation must keep looking.
    assert cache.allocate("pressure", 16)
    assert cache.lookup_prefix(history) == ()
    assert all(cache._refs[b] == 1 for b in live)
    assert not set(live).intersection(b for t in cache.plane_block_tables("pressure") for b in t)
    assert torch.all(cache.key_cache[live] == 1) and torch.all(cache.value_cache[live] == 2)
    assert all(cache.token_written("live", 31, d) for d in range(4))
    cache.free("pressure")
    cache.free("live")
    assert cache.num_used_blocks == 0


def test_trim_and_republish_a_256_page_generated_history():
    pages = 256
    tokens = list(range(pages * 16 + 1))
    cache = KVCacheManager(2, 1, 4, (pages + 1) * 4, 16, 4, enable_prefix_caching=True)
    assert cache.allocate("donor", len(tokens) - 1)
    cache.mark_imported_prefix("donor", len(tokens) - 1)
    cache.publish_prefix("donor", tokens[:31], 31)
    cache.publish_generated_prefix("donor", tokens[:31], tokens[31:])
    cache.free("donor")
    full = cache.lookup_prefix(tokens)
    assert len(full) == pages
    assert cache.allocate("pressure", (pages // 2 + 1) * 16)
    head = cache.lookup_prefix(tokens)
    assert len(cache._prefixes) == pages // 2
    assert head == full[: pages // 2]
    cache.free("pressure")

    # Extend past the half-chain frontier using the same ID and physical pool.
    # The first newly generated page contains both prompt and decode tokens.
    start = len(head) * 16
    assert cache.allocate("donor", len(tokens) - 1, prefix=head)
    cache.mark_imported_prefix("donor", len(tokens) - 1, start=start)
    cache.publish_generated_prefix("donor", tokens[: start + 1], tokens[start + 1 :])
    cache.free("donor")
    assert len(cache.lookup_prefix(tokens)) == pages
    assert len(cache._prefix_parents) == pages - 1
    assert cache.allocate("all", (pages + 1) * 16)
    assert not cache._prefixes and not cache._prefix_used
    cache.free("all")
    assert not any(cache._refs) and len(set(cache._free_blocks)) == cache.num_blocks
