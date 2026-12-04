"""Event and live eviction regressions adapted from HowardYangAI, RLT #190 (fa6e7a4)."""

import hashlib
import struct
import weakref

import pytest

from vllm_rlt.core.kv_cache_manager import KVCacheManager


def test_active_request_republishes_its_prefix_after_leaf_eviction():
    cache = KVCacheManager(1, 1, 4, 10, 2, 1, enable_prefix_caching=True)
    tokens, other = list(range(7)), list(range(100, 107))
    assert cache.allocate("publisher", len(tokens))
    cache.mark_imported_prefix("publisher", len(tokens))
    cache.publish_prefix("publisher", tokens, len(tokens))
    cache.free("publisher")
    assert cache.allocate("source", len(tokens), prefix=cache.lookup_prefix(tokens))
    cache.publish_prefix("source", tokens, len(tokens))
    assert cache.allocate("other", len(other))
    cache.mark_imported_prefix("other", len(other))
    cache.publish_prefix("other", other, len(other))
    cache.free("other")

    # Reaching the evictable pages also removes the older source entries,
    # whose physical pages remain pinned by the live request.
    assert cache.allocate("pressure", 10)
    assert not cache.lookup_prefix(tokens)
    cache.publish_prefix("source", tokens, len(tokens))
    assert len(cache.lookup_prefix(tokens)) == 3
    cache.free("source")
    cache.free("pressure")
    assert cache.num_free_blocks == cache.num_blocks


class PrefixEvent:
    def __init__(self, ready=False):
        self.ready = ready
        self.queries = 0

    def query(self):
        self.queries += 1
        return self.ready

    def synchronize(self):
        raise AssertionError("prefix publication must not wait for an event")


@pytest.mark.parametrize("leased", [False, True])
def test_free_drops_pending_prefix_without_polling_or_waiting(leased):
    cache = KVCacheManager(1, 1, 4, 6, 2, 1, enable_prefix_caching=True)
    tokens = [1, 2, 3, 4, 5]
    events = []
    for request_id in ("request", "other"):
        assert cache.allocate(request_id, len(tokens))
        event = PrefixEvent()
        events.append(event)
        cache.publish_prefix(request_id, tokens, len(tokens), event)
    owner = weakref.ref(cache._get_allocation("request"))
    if leased:
        cache.pin_transfer("request", "transfer")
    cache.free("request")
    if leased:
        assert cache.has_allocation("request")
        assert len(cache._pending_prefixes) == 2
        cache.unpin_transfer("request", "transfer")
    assert owner() is None
    assert not cache.has_allocation("request")
    assert len(cache._pending_prefixes) == 1
    assert set(cache._pending_prefixes) == {"other"}

    assert cache.allocate("request", len(tokens))
    events.append(PrefixEvent())
    cache.publish_prefix("request", tokens, len(tokens), events[-1])
    cache.free("unknown")
    assert len(cache._pending_prefixes) == 2
    cache.free("request")
    cache.free("request")
    assert len(cache._pending_prefixes) == 1
    assert set(cache._pending_prefixes) == {"other"}
    cache.free("other")
    assert not cache._pending_prefixes
    assert all(event.queries == 1 for event in events)
    assert cache.num_free_blocks == cache.num_blocks


def test_completed_prefix_event_publishes_without_pending_storage():
    cache = KVCacheManager(1, 1, 4, 6, 2, 1, enable_prefix_caching=True)
    tokens = [1, 2, 3, 4, 5]
    assert cache.allocate("request", len(tokens))
    cache.mark_imported_prefix("request", len(tokens))

    cache.publish_prefix("request", tokens, len(tokens), PrefixEvent(ready=True))

    assert not cache._pending_prefixes
    assert len(cache.lookup_prefix(tokens)) == 2


def test_pending_prefix_chunks_share_one_prompt_and_do_not_rescan_events():
    count, chunk_size = 8192, 128
    cache = KVCacheManager(1, 1, 4, count // 16, 16, 1, enable_prefix_caching=True)
    tokens = list(range(count))
    assert cache.allocate("request", count)
    cache.mark_imported_prefix("request", count)
    events = []
    for length in range(chunk_size, count + 1, chunk_size):
        event = PrefixEvent()
        events.append(event)
        cache.publish_prefix("request", tokens, length, event)

    assert len(cache._pending_prefixes) == 1
    pending = cache._pending_prefixes["request"]
    snapshot = pending.owner.prefix_snapshot
    assert snapshot == tokens
    assert len(snapshot) == count
    assert len(pending.events) == len(events)
    assert all(event.queries == 1 for event in events)
    assert not cache._prefixes

    cache.poll_prefixes()
    assert cache._pending_prefixes["request"].owner.prefix_snapshot is snapshot
    assert all(event.queries == 2 for event in events)
    for event in events:
        event.ready = True
    cache.poll_prefixes()
    assert not cache._pending_prefixes
    assert len(cache.lookup_prefix(tokens)) == (count - 1) // cache.block_size


def test_pending_prefix_waits_for_all_events_and_keeps_the_largest_frontier():
    cache = KVCacheManager(1, 1, 4, 8, 2, 1, enable_prefix_caching=True)
    tokens = list(range(9))
    assert cache.allocate("request", len(tokens))
    cache.mark_imported_prefix("request", len(tokens))
    earlier, later = PrefixEvent(), PrefixEvent()
    cache.publish_prefix("request", tokens, 4, earlier)
    cache.publish_prefix("request", tokens, 8, later)
    # A completed submission with a smaller frontier must not discard either
    # outstanding writer or the larger prefix awaiting publication.
    cache.publish_prefix("request", tokens, 2, PrefixEvent(ready=True))
    later.ready = True
    cache.poll_prefixes()
    assert not cache._prefixes
    assert cache._pending_prefixes["request"].length == 8
    assert cache._pending_prefixes["request"].events == [earlier]

    earlier.ready = True
    cache.poll_prefixes()
    assert not cache._pending_prefixes
    assert len(cache.lookup_prefix(tokens)) == 4


def test_pending_prefix_does_not_publish_a_replaced_allocation():
    cache = KVCacheManager(1, 1, 4, 6, 2, 1, enable_prefix_caching=True)
    old_tokens, new_tokens = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
    assert cache.allocate("request", len(old_tokens))
    cache.mark_imported_prefix("request", len(old_tokens))
    old_event = PrefixEvent()
    cache.publish_prefix("request", old_tokens, len(old_tokens), old_event)
    cache.free("request")
    assert cache.allocate("request", len(new_tokens))
    cache.mark_imported_prefix("request", len(new_tokens))
    new_event = PrefixEvent()
    cache.publish_prefix("request", new_tokens, len(new_tokens), new_event)

    old_event.ready = True
    cache.poll_prefixes()
    assert not cache._prefixes
    assert len(cache._pending_prefixes) == 1
    assert cache._pending_prefixes["request"].owner.prefix_snapshot == new_tokens
    new_event.ready = True
    cache.poll_prefixes()
    assert len(cache.lookup_prefix(new_tokens)) == 2
    assert not cache.lookup_prefix(old_tokens)


@pytest.mark.parametrize(("block", "chunk", "length"), [(16, 128, 8192), (4, 3, 19), (8, 11, 33)])
def test_hashes_match_full_chain_and_confirmed_chunks_are_skipped(
    monkeypatch, block, chunk, length
):
    # #190's count regression, using the full donor tail and an independent encoding oracle.
    cache = KVCacheManager(2, 1, 4, (length // block + 1) * 4, block, 4, enable_prefix_caching=True)
    tokens = list(range(length))
    assert cache.allocate("r", length)
    cache.mark_imported_prefix("r", length)
    expected = []
    parent = b""
    for pos in range(0, length - block + 1, block):
        parent = hashlib.sha256(
            parent + struct.pack(f"<{block}q", *tokens[pos : pos + block])
        ).digest()
        expected.append(parent)
    calls = 0
    sha = hashlib.sha256

    def counted(data):
        nonlocal calls
        calls += 1
        return sha(data)

    monkeypatch.setattr(hashlib, "sha256", counted)
    for end in [*range(chunk, length, chunk), length, length]:
        cache.publish_prefix("r", tokens, end, PrefixEvent(ready=True))
        assert calls == end // block
        assert list(cache._prefixes) == expected[:calls]
    assert len(cache.lookup_prefix(tokens)) == (length - 1) // block


def test_generated_extension_waits_for_pending_prompt_and_excludes_last_sample():
    cache = KVCacheManager(2, 1, 4, 16, 4, 2, enable_prefix_caching=True)
    prompt, generated = list(range(5)), list(range(5, 16))
    expected = list(cache._prefix_keys(prompt + generated[:-1]))
    assert cache.allocate("r", 16)
    cache.mark_imported_prefix("r", 16)
    event = PrefixEvent()
    cache.publish_prefix("r", prompt, 5, event)
    cache.publish_generated_prefix("r", prompt, generated)
    prompt[0] = generated[0] = -1
    assert not cache._prefixes
    event.ready = True
    cache.poll_prefixes()
    assert list(cache._prefixes) == expected
    assert list(cache._prefix_parents.items()) == list(zip(expected[1:], expected[:-1]))


def test_truncation_discards_history_from_another_publishers_physical_pages():
    cache = KVCacheManager(1, 1, 4, 16, 2, 1, enable_prefix_caching=True)
    tokens = list(range(6))
    for rid in ("first", "second"):
        assert cache.allocate(rid, 6)
        cache.mark_imported_prefix(rid, 6)
        cache.publish_prefix(rid, tokens, 6)
    # The first owner published this identical history. The second has private writable pages.
    cache.truncate_suffix("second", 3)
    cache.mark_imported_prefix("second", 6, start=3)
    branch = tokens[:3] + [10, 11, 12]
    cache.publish_prefix("second", branch, 6)
    assert len(cache.lookup_prefix(branch + [0])) == 3
    assert len(cache.lookup_prefix(tokens + [0])) == 3


def test_cache_off_does_not_allocate_hash_or_event_state(monkeypatch):
    cache = KVCacheManager(1, 1, 4, 8, 2, 1, enable_prefix_caching=False)
    assert cache.allocate("r", 8)
    cache.mark_imported_prefix("r", 8)
    monkeypatch.setattr(hashlib, "sha256", lambda *_: pytest.fail("SHA called with cache OFF"))
    event = PrefixEvent()
    cache.publish_prefix("r", [1, 2, 3], 3, event)
    cache.publish_generated_prefix("r", [1, 2, 3], [4, 5, 6])
    assert not cache.lookup_prefix([1, 2, 3])
    assert event.queries == 0 and not cache._pending_prefixes
    assert cache._allocations["r"].prefix_keys is cache._allocations["r"].prefix_snapshot is None
    cache.free("r")
    assert not any(cache._refs)
