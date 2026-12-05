import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("decode_policy", ["full", "fixed_short", "adaptive"])
def test_ouro_publishes_only_contiguous_full_depth_decode_kv(
    scheduler_factory, async_scheduling, decode_policy
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    from vllm_rlt.core.output import LoopModelRunnerOutput

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(ouro=True, prefix=True, async_scheduling=async_scheduling)
    kwargs = {
        "full": {},
        "fixed_short": {"loops": 2},
        "adaptive": {"threshold": 0.5},
    }[decode_policy]
    seed = request("seed", prompt=[11, 12, 13], block_hasher=hasher, max_tokens=9, **kwargs)
    scheduler.add_request(seed)
    kv_cache = scheduler._kv_cache_manager

    while scheduler.has_request(seed.request_id):
        plan = scheduler.schedule()
        (span,) = plan.spans
        assert plan.op is LoopOp.CORE
        # In the adaptive case, complete the block ending at 4 at full depth,
        # exit early at position 4, then return to full depth for the rest.
        if decode_policy == "adaptive" and span.token_start == 4 and span.depth == 1:
            scheduler.update_from_output(
                plan,
                LoopModelRunnerOutput(
                    req_ids=[seed.request_id], sampled_token_ids=[[42]], exit_depths=(1,)
                ),
            )
        else:
            complete(scheduler, plan)
        probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=hasher)
        hit = kv_cache.get_computed_blocks(probe)[1]
        max_safe_tokens = {"full": 12, "fixed_short": 3, "adaptive": 4}[decode_policy]
        assert hit == min(seed.num_computed_tokens, max_safe_tokens) // 4 * 4

    assert seed.num_tokens == 12 and seed.num_computed_tokens == 11
    # The final sampled token would fill a block but was never forwarded.
    probe = request("after_finish", prompt=[*seed.all_token_ids, 99], block_hasher=hasher)
    scheduler.add_request(probe)
    plan = scheduler.schedule()
    assert (
        plan.scheduled_new_reqs[0].num_computed_tokens
        == min(seed.num_computed_tokens, max_safe_tokens) // 4 * 4
    )


def test_ouro_republishes_full_depth_generated_kv_during_prefill_replay(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(ouro=True, prefix=True)
    seed = request("seed", prompt=[11, 12, 13], block_hasher=hasher, max_tokens=10)
    scheduler.add_request(seed)
    while seed.num_tokens < 9:
        complete(scheduler, scheduler.schedule())
    assert seed.num_computed_tokens == 8
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    probe = request("reader", prompt=[*seed.all_token_ids, 99], block_hasher=hasher)
    kv_cache = scheduler._kv_cache_manager
    assert kv_cache.get_computed_blocks(probe)[1] == 0
    for _ in range(4):
        plan = scheduler.schedule()
        (span,) = plan.spans
        assert span.prefill and span.token_start == 0 and span.token_end == 9
        complete(scheduler, plan)
    assert kv_cache.get_computed_blocks(probe)[1] == 8
