import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.fixture
def make_block_hasher():
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    return lambda block_size: get_request_block_hasher(block_size, sha256)


@pytest.fixture
def block_hasher(make_block_hasher):
    return make_block_hasher(4)


@pytest.fixture
def published_ends(monkeypatch):
    def record(scheduler):
        kv_cache = scheduler._kv_cache_manager
        publish = kv_cache.cache_blocks
        ends = []

        def cache_blocks(request, end):
            ends.append(end)
            publish(request, end)

        monkeypatch.setattr(kv_cache, "cache_blocks", cache_blocks)
        return ends

    return record


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("kwargs", "max_safe_tokens"),
    [({}, 12), ({"loops": 2}, 3), ({"threshold": 0.5}, 4)],
    ids=["full", "fixed_short", "adaptive"],
)
def test_ouro_publishes_only_contiguous_full_depth_decode_kv(
    scheduler_factory, block_hasher, async_scheduling, kwargs, max_safe_tokens
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(ouro=True, prefix=True, async_scheduling=async_scheduling)
    seed = request("seed", prompt=[11, 12, 13], block_hasher=block_hasher, max_tokens=9, **kwargs)
    scheduler.add_request(seed)
    kv_cache = scheduler._kv_cache_manager
    while scheduler.has_request(seed.request_id):
        plan = scheduler.schedule()
        (span,) = plan.spans
        assert plan.op is LoopOp.CORE
        if "threshold" in kwargs and span.token_start == 4 and span.depth == 1:
            scheduler.update_from_output(
                plan,
                LoopModelRunnerOutput(
                    req_ids=[seed.request_id], sampled_token_ids=[[42]], exit_depths=(1,)
                ),
            )
        else:
            complete(scheduler, plan)
        probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=block_hasher)
        assert (
            kv_cache.get_computed_blocks(probe)[1]
            == min(seed.num_computed_tokens, max_safe_tokens) // 4 * 4
        )

    assert seed.num_tokens == 12 and seed.num_computed_tokens == 11


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("shared_kv", [False, True], ids=["per-pass", "shared"])
@pytest.mark.parametrize("loops", [3, 2], ids=["full", "shallow"])
def test_inkling_publishes_after_target_coda(
    scheduler_factory, block_hasher, async_scheduling, shared_kv, loops
):
    scheduler = scheduler_factory(
        prefix=True, async_scheduling=async_scheduling, shared_kv=shared_kv, sliding_window=5
    )
    seed = request("seed", loops, prompt=list(range(1, 7)), block_hasher=block_hasher, max_tokens=5)
    scheduler.add_request(seed)
    kv_cache = scheduler._kv_cache_manager
    expected = 4
    while scheduler.has_request(seed.request_id):
        plan = scheduler.schedule()
        (span,) = plan.spans
        complete(scheduler, plan)
        if plan.op is LoopOp.CODA and not span.prefill and loops == 3:
            expected = span.token_end // 4 * 4
        probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=block_hasher)
        assert kv_cache.get_computed_blocks(probe)[1] == (
            expected if seed.num_computed_tokens else 0
        )


def test_inkling_decode_publishes_only_at_scheduler_block_boundaries(
    scheduler_factory, make_block_hasher, published_ends
):
    scheduler = scheduler_factory(
        prefix=True,
        max_model_len=256,
        max_num_batched_tokens=64,
        block_size=64,
        sliding_window=4,
        sliding_window_block_size=16,
    )
    seed = request(
        "seed",
        prompt=list(range(128)),
        block_hasher=make_block_hasher(16),
        max_tokens=66,
    )
    ends = published_ends(scheduler)
    scheduler.add_request(seed)
    while seed.num_computed_tokens < seed.num_prompt_tokens:
        complete(scheduler, scheduler.schedule())
    ends.clear()
    while scheduler.has_request(seed.request_id):
        complete(scheduler, scheduler.schedule())

    assert seed.num_computed_tokens == 193
    assert ends == [192]


def test_ouro_decode_publishes_only_at_hash_block_boundaries(
    scheduler_factory, block_hasher, published_ends
):
    scheduler = scheduler_factory(ouro=True, prefix=True)
    seed = request("seed", prompt=[11, 12, 13], block_hasher=block_hasher, max_tokens=13)
    ends = published_ends(scheduler)
    scheduler.add_request(seed)
    while scheduler.has_request(seed.request_id):
        complete(scheduler, scheduler.schedule())

    assert ends == [3, 4, 8, 12]


@pytest.mark.parametrize(
    ("target_tokens", "stop_token_ids", "published"),
    [([43], None, 8), ([7, 43], [7], 8), ([7, 8, 43], None, 10)],
    ids=["reject-two", "stop-before-end", "accept-all"],
)
def test_speculative_publication_uses_committed_end(
    scheduler_factory, block_hasher, published_ends, target_tokens, stop_token_ids, published
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(
        prefix=True, speculate=True, additional_config={"rlt_speculative_tokens": 2}
    )
    seed = request(
        "seed",
        prompt=list(range(1, 8)),
        block_hasher=block_hasher,
        max_tokens=8,
        stop_token_ids=stop_token_ids,
    )
    kv_cache = scheduler._kv_cache_manager
    ends = published_ends(scheduler)
    scheduler.add_request(seed)
    while True:
        plan = scheduler.schedule()
        (span,) = plan.spans
        if plan.op is LoopOp.CODA and span.verifies_block:
            break
        complete(scheduler, plan)
    assert ends == [7]
    scheduler.update_from_output(
        plan, LoopModelRunnerOutput(req_ids=["seed"], sampled_token_ids=[target_tokens])
    )
    assert ends == [7, published]
    probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=block_hasher)
    assert kv_cache.get_computed_blocks(probe)[1] == 8


@pytest.mark.parametrize("ouro", [False, True], ids=["inkling", "ouro"])
def test_republish_generated_kv_during_prefill_replay(scheduler_factory, block_hasher, ouro):
    scheduler = scheduler_factory(ouro=ouro, prefix=True)
    seed = request("seed", prompt=[11, 12, 13], block_hasher=block_hasher, max_tokens=10)
    scheduler.add_request(seed)
    while seed.num_tokens < 9:
        complete(scheduler, scheduler.schedule())
    assert seed.num_computed_tokens == 8
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=block_hasher)
    kv_cache = scheduler._kv_cache_manager
    assert kv_cache.get_computed_blocks(probe)[1] == 0
    while seed.num_computed_tokens < 9:
        plan = scheduler.schedule()
        (span,) = plan.spans
        assert span.prefill and span.token_start == 0 and span.token_end == 9
        complete(scheduler, plan)
    assert kv_cache.get_computed_blocks(probe)[1] == 8
