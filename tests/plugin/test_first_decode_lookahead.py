"""Exercise first Decode against the actual async scheduler and KV allocator."""

import pytest

from tests.plugin._scheduler_helpers import CODA, CORE, PRE, aborted, complete, request
from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

FLAG = "rlt_inkling_scheduling"


def pending_coda(scheduler, req):
    scheduler.add_request(req)
    for _ in range(64):
        plan = scheduler.schedule()
        if plan.op is CODA and any(span.sample for span in plan.spans):
            return plan
        complete(scheduler, plan)
    pytest.fail("Prefill did not reach its final sampling Coda")


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("length", [3, 16, 17])
def test_first_decode_waits_for_commit_before_core(scheduler_config_factory, tp, length):
    config, kv = scheduler_config_factory(
        async_scheduling=True,
        additional_config={FLAG: "lookahead"},
        max_num_batched_tokens=8,
        sliding_window=8,
    )
    config.parallel_config.tensor_parallel_size = tp
    config.max_concurrent_batches = 2
    config.max_in_flight_tokens = 16
    s = LoopAsyncScheduler(config, kv, None, 4, None)
    pool = s._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    req = request("a", prompt=list(range(length)), max_tokens=2)
    coda = pending_coda(s, req)
    start = coda.spans[0].token_start
    assert start == req.num_computed_tokens == (length - 1) // 8 * 8
    pre = s.schedule()
    assert pre.op is PRE and pre.num_scheduled_tokens == {"a": 1}
    (span,) = pre.spans
    assert not span.prefill and span.token_start == length and span.input_token is None
    assert pre.scheduled_cached_reqs.num_computed_tokens == [length]
    assert not pre.scheduled_cached_reqs.new_token_ids
    if length % 4 == 0:
        assert pre.scheduled_cached_reqs.new_block_ids[0][0]
    assert not req.output_token_ids and req.num_computed_tokens == start
    assert req.num_output_placeholders == 1
    assert s._request_states["a"].spans[length].awaiting_commit_at == start
    assert not s.schedule().spans
    assert complete(s, coda)[0].outputs[0].new_token_ids == [42]
    assert req.num_output_placeholders == 0 and req.num_computed_tokens == length
    complete(s, pre)
    for depth in range(3):
        core = s.schedule()
        assert core.op is CORE and core.spans[0].depth == depth
        complete(s, core)
    assert complete(s, s.schedule(), token=73)[0].outputs[0].new_token_ids == [73]
    assert not s.has_request("a") and not req.num_output_placeholders
    assert pool.get_num_free_blocks() == free


@pytest.mark.parametrize("enabled", [False, True])
def test_final_chunk_can_join_competing_prefill(scheduler_config_factory, enabled):
    config, kv = scheduler_config_factory(
        async_scheduling=True,
        additional_config={} if enabled else {FLAG: "legacy"},
        max_num_batched_tokens=8,
    )
    config.parallel_config.tensor_parallel_size = 2
    config.max_in_flight_tokens = 16
    s = LoopAsyncScheduler(config, kv, None, 4, None)
    req = request("a", prompt=[1] * 16)
    coda = pending_coda(s, req)
    s.add_request(request("b", prompt=[2] * 16))
    plan = s.schedule()
    expected = {"a": 1, "b": 7} if enabled else {"b": 8}
    assert plan.op is PRE and plan.num_scheduled_tokens == expected
    assert req.num_output_placeholders == 1 and not req.output_token_ids
    complete(s, coda)
    complete(s, plan)
    s.finish_requests(None, aborted())
    assert not s._request_states


@pytest.mark.parametrize("outcome", ["abort", "eos", "stop"])
def test_terminal_chunk_owns_kv_until_both_receipts(scheduler_factory, outcome):
    s = scheduler_factory(True, prefill_lookahead=True, additional_config={FLAG: "lookahead"})
    pool = s._kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    req = request("a", prompt=[3] * 17, stop_token_ids=[42] if outcome == "stop" else [])
    if outcome == "eos":
        req.sampling_params.update_from_generation_config({}, eos_token_id=42)
    coda = pending_coda(s, req)
    pre = s.schedule()
    assert pre.op is PRE and pre.spans[0].token_start == 17
    if outcome == "abort":
        s.finish_requests("a", aborted())
    complete(s, coda)
    assert list(req.output_token_ids) == ([] if outcome == "abort" else [42])
    assert s.has_request("a") and pool.get_num_free_blocks() < free
    assert not complete(s, pre)
    assert not s.has_request("a") and not req.num_output_placeholders
    assert pool.get_num_free_blocks() == free


def test_first_decode_option_validation():
    assert LoopRuntimeConfig.from_additional_config({}).inkling_scheduling is None
    assert (
        LoopRuntimeConfig.from_additional_config({FLAG: "default"}).inkling_scheduling == "legacy"
    )
    with pytest.raises(ValueError, match=FLAG):
        LoopRuntimeConfig.from_additional_config({FLAG: "true"})


@pytest.mark.parametrize("case", ["sync", "shared_kv", "speculate", "priority", "prefix", "ouro"])
def test_unsupported_policy_falls_back_unless_explicit(scheduler_factory, case):
    def build(options):
        return scheduler_factory(
            case != "sync",
            prefill_lookahead=True,
            additional_config=options,
            shared_kv=case == "shared_kv",
            speculate=case == "speculate",
            ouro=case == "ouro",
            prefix=case == "prefix",
            policy="priority" if case == "priority" else "fcfs",
        )

    s = build({})
    assert not s._first_decode_lookahead
    assert s._running_first == s._core_fcfs == (case == "ouro")
    for mode in ["lookahead", "running_first", "shared_prefill"]:
        with pytest.raises(ValueError, match=FLAG):
            build({FLAG: mode})


@pytest.mark.parametrize(
    "case", ["qwen", "dory", "unknown", "transfer", "lora", "pp", "dp", "cp", "ubatch"]
)
def test_auto_preserves_other_execution_paths(scheduler_config_factory, case):
    from types import SimpleNamespace

    config, kv = scheduler_config_factory(async_scheduling=True)
    if case == "qwen":
        config.model_config.architectures = ["LoopedQwen3_5ForCausalLM"]
        config.model_config.hf_text_config = SimpleNamespace(model_type="qwen3_5")
    elif case == "dory":
        config.model_config.hf_text_config = SimpleNamespace(
            model_type="dory", n_recurrent_loops=3, n_input_layers=2, n_output_layers=2
        )
    elif case == "unknown":
        config.model_config.hf_text_config.model_type = "inkling_unverified"
    elif case == "transfer":
        config.kv_transfer_config = object()
    elif case == "lora":
        config.lora_config = object()
    elif case == "pp":
        config.parallel_config.pipeline_parallel_size = 2
    elif case == "dp":
        config.parallel_config.data_parallel_size = 2
    elif case == "cp":
        config.parallel_config.decode_context_parallel_size = 2
    else:
        config.parallel_config.use_ubatching = True
    scheduler = LoopAsyncScheduler(config, kv, None, 4, None)
    assert not scheduler._running_first
    assert not scheduler._first_decode_lookahead


@pytest.mark.parametrize("case", ["length", "context", "shallow", "preempted", "kv"])
def test_optional_first_decode_falls_back_to_receipt(scheduler_factory, case):
    s = scheduler_factory(
        True,
        prefill_lookahead=True,
        additional_config={FLAG: "lookahead"},
        max_model_len=17 if case == "context" else 64,
        max_num_batched_tokens=8,
    )
    req = request(
        "a",
        prompt=[1] * 16,
        loops=1 if case == "shallow" else 3,
        max_tokens=1 if case == "length" else 2,
    )
    if case == "preempted":
        req.num_preemptions = 1
    coda = pending_coda(s, req)
    pool = s._kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks()) if case == "kv" else []
    try:
        assert not s.schedule().spans
        assert req.num_output_placeholders == 1 and not req.output_token_ids
        assert req.num_preemptions == int(case == "preempted")
    finally:
        pool.free_blocks(held)
    complete(s, coda)
    assert not req.num_output_placeholders
    if case == "kv":
        assert s.schedule().op is PRE


@pytest.mark.parametrize("mode", ["lookahead", "running_first", "shared_prefill"])
def test_reduced_depth_peer_keeps_first_decode_together(scheduler_factory, mode):
    s = scheduler_factory(
        True,
        prefill_lookahead=True,
        additional_config={FLAG: mode},
        max_num_batched_tokens=64,
        max_num_seqs=8,
    )
    ids = ["a", "b", "c", "d", "e"]
    for name, depth, length in zip(ids, [1, 2, 3, 1, 3], [3, 4, 7, 27, 15], strict=True):
        s.add_request(request(name, prompt=[1] * length, loops=depth, max_tokens=3))
    for _ in range(5):
        plan = s.schedule()
        if plan.op is CODA:
            break
        complete(s, plan)
    assert plan.op is CODA and len(plan.spans) == 5
    assert not s.schedule().spans
    complete(s, plan)
    first = s.schedule()
    assert first.op is PRE and first.num_scheduled_tokens == dict.fromkeys(ids, 1)
    complete(s, first)
    s.finish_requests(None, aborted())
    assert not s._request_states
