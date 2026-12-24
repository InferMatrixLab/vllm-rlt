"""Real native control plane and cache allocator. Only worker replies are simulated."""

import json
from types import SimpleNamespace

import pytest
from vllm.config import KVTransferConfig
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_nixl import InklingNixlScheduler, compatible_pages


def config_for(factory, role, *, tp=2, **kwargs):
    config, cache = factory(sliding_window=5, **kwargs)
    config.model_config.hf_text_config.loop_core_layers = range(1, 4)
    config.model_config.enforce_eager = True
    config.model_config.enable_sleep_mode = False
    config.model_config.dtype = "torch.bfloat16"
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.cache_config.block_size = 4
    config.cache_config.enable_extensible_kv_cache = False
    parallel = config.parallel_config
    parallel.tensor_parallel_size = parallel.world_size = tp
    parallel.data_parallel_size = parallel.pipeline_parallel_size = 1
    parallel.data_parallel_index = 0
    config.num_hash_lookahead_tokens = config.num_reprefillable_tokens = 0
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_buffer_device="cuda",
        kv_role=role,
    )
    return config, cache


@pytest.fixture
def pair(scheduler_config_factory):
    def make(role):
        config, cache = config_for(scheduler_config_factory, role)
        return InklingNixlScheduler(config, cache, None, 4, 4)

    p, d = make("kv_producer"), make("kv_consumer")
    yield p, d
    p.shutdown()
    d.shutdown()


def acknowledge(scheduler, **fields):
    return scheduler.update_from_output(
        LoopSchedulerOutput.make_empty(),
        ModelRunnerOutput(
            req_ids=[], sampled_token_ids=[], kv_connector_output=KVConnectorOutput(**fields)
        ),
    )


def export(pair, rid="source", length=13):
    p, _ = pair
    prompt = list(range(1, length + 1))
    req = request(rid, prompt=prompt, max_tokens=1)
    req.kv_transfer_params = {"do_remote_decode": True}
    p.add_request(req)
    for _ in range(80):
        out = complete(p, p.schedule(), 42)
        if req.is_finished():
            break
        assert not out and not p._sending
    assert req.is_finished() and p.has_request(rid)
    result = out[0].outputs[0]
    assert result.new_token_ids == [42]
    assert p.schedule().kv_connector_metadata.reqs_to_send
    # The proxy forwards the JSON object exactly once.
    params = json.loads(json.dumps(result.kv_transfer_params))
    assert params["remote_num_tokens"] == len(prompt)
    return prompt + [42], params


def prepare(pair, length=13):
    _, d = pair
    tokens, params = export(pair, length=length)
    dest = request("dest", prompt=tokens)
    dest.kv_transfer_params = params
    d.add_request(dest)
    return dest


@pytest.mark.parametrize("length", [1, 3, 4, 5, 12, 16, 17, 32, 33, 49])
def test_chunk_and_page_boundaries(pair, length):
    p, d = pair
    req = prepare(pair, length)
    step = d.schedule()
    read = step.kv_connector_metadata.reqs_to_recv["dest"]
    blocks = d._kv_cache_manager.get_block_ids("dest")
    assert len(blocks[0]) == length // 4 + 1
    assert read.local_block_ids[0] == blocks[0][: (length + 3) // 4]
    assert not d.schedule().spans
    assert "source" in p.schedule().finished_req_ids
    assert p._kv_cache_manager.get_block_ids("source")[0]
    acknowledge(d, finished_recving={"dest"})
    assert req.status == RequestStatus.WAITING
    first = d.schedule()
    assert first.scheduled_new_reqs[0].req_id == "dest"
    assert first.scheduled_new_reqs[0].block_ids == blocks
    assert first.spans[0].token_start == length
    assert req.prefill_stats.num_external_cached_tokens == length
    assert req.prefill_stats.num_local_cached_tokens == 0
    acknowledge(p, finished_sending={"source"})
    assert not p.has_request("source")
    assert "source" not in p.schedule().finished_req_ids


@pytest.mark.parametrize(
    "field,value",
    [
        ("tp_size", 4),
        ("pp_size", 2),
        ("dcp_size", 2),
        ("transfer_mode", "push"),
        ("remote_host", ""),
        ("remote_port", 0),
        ("remote_registration_generation", None),
        ("remote_blocks_expiry_time", float("nan")),
        ("remote_lease_extension", 0),
        ("remote_block_ids", [[1], [1]]),
        ("rlt_num_blocks", 1),
        ("rlt_layout", "wrong"),
        ("rlt_handoff", "wrong"),
        ("remote_registration_generation", 9),
        ("remote_request_id", "another-request"),
        ("remote_num_tokens", 14),
        ("do_remote_prefill", False),
    ],
)
def test_bad_params_rejected_before_heartbeat_or_allocation(pair, field, value):
    _, d = pair
    tokens, params = export(pair)
    req = request("bad", prompt=tokens)
    req.kv_transfer_params = {**params, field: value}
    d.add_request(req)
    assert not d.has_request("bad") and not d._receives
    assert not d._native_scheduler._heartbeat_req_engine
    assert acknowledge(d)[0].outputs[0].error.code == "validation_error"


def test_native_prefill_proxy_accepts_null_routing_fields(pair):
    p, _ = pair
    req = request("prefill", prompt=[1, 2], max_tokens=1)
    req.kv_transfer_params = dict(
        do_remote_decode=True,
        do_remote_prefill=False,
        remote_engine_id=None,
        remote_block_ids=None,
        remote_host=None,
        remote_port=None,
    )
    p.add_request(req)
    assert p.has_request("prefill")


def test_swapping_valid_source_page_ids_rejected(pair):
    _, d = pair
    tokens, params = export(pair)
    req = request("swapped", prompt=tokens)
    pages = next(ids for ids in params["remote_block_ids"] if len(ids) >= 2)
    pages[-1], pages[-2] = pages[-2], pages[-1]
    req.kv_transfer_params = params
    d.add_request(req)
    assert not d.has_request("swapped")
    assert not d._native_scheduler._heartbeat_req_engine


def test_duplicate_or_wrong_history(pair):
    _, d = pair
    tokens, params = export(pair)
    for name, prompt in (
        ("original", tokens),
        ("duplicate", tokens),
        ("wrong", tokens[:-1] + [99]),
    ):
        req = request(name, prompt=prompt)
        req.kv_transfer_params = dict(params)
        d.add_request(req)
    assert set(d._receives) == {"original"}
    assert not d.has_request("wrong") and not d.has_request("duplicate")


def test_preallocation_abort_uses_native_cleanup(pair):
    p, d = pair
    req = prepare(pair)
    d.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    assert not d._receives and not d.has_request(req.request_id)
    control = d.schedule()
    cleanup = control.kv_connector_metadata.reqs_to_recv[req.request_id]
    assert not cleanup.local_block_ids and not cleanup.awaiting_kvs
    assert not d._native_scheduler._heartbeat_req_engine
    assert p.has_request("source")
    acknowledge(p, finished_sending={"source"})
    assert not p.has_request("source")


def test_control_steps_export_zero_work_to_the_profiler(pair):
    from vllm.v1.core.sched.output import IterationDetails

    p, d = pair
    prepare(pair)
    # export() consumed P's first announcement. Poll the still-leased transfer.
    p.schedule()
    for control in (p.schedule(), d.schedule()):
        assert control.kv_connector_metadata is not None
        assert not control.spans and not control.total_num_scheduled_tokens
        assert control.iteration_details == IterationDetails()

    acknowledge(d, finished_recving={"dest"})
    first = d.schedule()
    # The producer-sampled token is the only uncached prompt token on D.
    assert first.iteration_details.num_prefill_requests == 1
    assert first.iteration_details.num_prefill_tokens == 1


def test_abort_before_sample_does_not_export(pair):
    p, _ = pair
    req = request("early", prompt=list(range(20)), max_tokens=1)
    req.kv_transfer_params = {"do_remote_decode": True}
    p.add_request(req)
    plan = p.schedule()
    while not plan.spans:
        plan = p.schedule()
    p.finish_requests("early", RequestStatus.FINISHED_ABORTED)
    complete(p, plan)
    assert not p._sending and not p.has_request("early")
    assert not any(p._kv_cache_manager.get_block_ids("early"))


@pytest.mark.parametrize("degree,depth", [(1, 1), (2, 2), (4, 4)])
def test_depth_and_tp_derived_from_configuration(scheduler_config_factory, degree, depth):
    def make(role, capacity):
        cfg, cache = config_for(
            scheduler_config_factory, role, tp=degree, num_loops=depth, num_kv_blocks=capacity
        )
        return InklingNixlScheduler(cfg, cache, None, 4, 4)

    p, d = make("kv_producer", 35), make("kv_consumer", 48)
    try:
        req = prepare((p, d))
        assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
        acknowledge(d, finished_recving={"dest"})
        assert req.num_computed_tokens == 13
        depths = []
        for _ in range(depth + 2):
            plan = d.schedule()
            if plan.op.value == "core":
                depths.append(plan.spans[0].depth)
            complete(d, plan)
        assert depths == list(range(depth))
        assert req.num_computed_tokens == 14
        bad = request("bad", loops=depth + 1 if depth == 1 else depth - 1, max_tokens=1)
        bad.kv_transfer_params = {"do_remote_decode": True}
        p.add_request(bad)
        assert not p.has_request("bad")
    finally:
        p.shutdown()
        d.shutdown()


@pytest.mark.parametrize("outcome", ["success", "failure", "invalid", "abort", "timeout"])
def test_native_pull_lifecycle(pair, outcome):
    p, d = pair
    req = prepare(pair)
    control = d.schedule()
    meta = control.kv_connector_metadata.reqs_to_recv["dest"]
    assert meta.awaiting_kvs and len(meta.local_block_ids) == 2
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not d.schedule().spans and req.num_computed_tokens == 0
    if outcome == "abort":
        d.finish_requests("dest", RequestStatus.FINISHED_ABORTED)
    if outcome == "timeout":
        # First timeout surfaces the request error. A true lost completion
        # is fail-stop on the second deadline (tested separately).
        import time

        d._receives["dest"].deadline = time.monotonic() - 0.01
        d.schedule()
    if outcome == "invalid":
        acknowledge(d, invalid_block_ids={next(iter(d._receives["dest"].pages))})
    assert d.has_request("dest") and d._kv_cache_manager.get_block_ids("dest")[0]
    acknowledge(
        d, finished_recving={"dest"}, failed_recving={"dest"} if outcome == "failure" else set()
    )
    if outcome == "success":
        assert req.num_computed_tokens == 13
        plan = d.schedule()
        assert plan.spans[0].token_start == 13
        complete(d, plan)
    else:
        assert not d.has_request("dest")
        assert not any(d._kv_cache_manager.get_block_ids("dest"))
    acknowledge(p, finished_sending={"source"})
    assert not p.has_request("source")


def test_missing_completion_never_recycles_pages(pair):
    _, d = pair
    prepare(pair)
    d.schedule()
    d._receives["dest"].deadline = 0
    with pytest.raises(RuntimeError, match="quiesce"):
        d.schedule()
    assert d._kv_cache_manager.get_block_ids("dest")[0]


def test_validates_every_live_page():
    groups = [
        SimpleNamespace(block_size=8, sliding_window_reach=0),
        SimpleNamespace(block_size=4, sliding_window_reach=3),
    ]
    assert compatible_pages(groups, 17, [[4, 7, 3], [5, 8]], [[1, 2, 9], [0, 6, 2]])
    assert not compatible_pages(groups, 17, [[4, 7, 3], [5, 8]], [[1, 2, 9], [0, 2]])
    assert not compatible_pages(groups, 17, [[4, 7], [5, 8]], [[1, 2, 9], [6, 2]])


def test_rank_failure_waits_for_sibling_and_releases_once(pair):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    _, d = pair
    prepare(pair)
    d.schedule()
    aggregate = KVOutputAggregator.from_connector(d.connector, 2)

    def tick(finished, failed):
        outputs = [
            ModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                kv_connector_output=KVConnectorOutput(
                    finished_recving={"dest"} if rank == finished else None,
                    failed_recving={"dest"} if failed and rank == finished else set(),
                ),
            )
            for rank in (0, 1)
        ]
        reply = aggregate.aggregate(outputs)
        d.update_from_output(LoopSchedulerOutput.make_empty(), reply)

    tick(1, True)
    assert d.has_request("dest") and not d.schedule().spans
    tick(0, False)
    assert not d.has_request("dest") and not any(d._kv_cache_manager.get_block_ids("dest"))


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_native_rank_mapping(degree):
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import compute_tp_mapping
    from vllm.v1.kv_cache_interface import AttentionSpec

    for rank in range(degree):
        topology = TransferTopology(rank, degree, 64, "D", False, False, 8, [])
        mapping = compute_tp_mapping(topology, degree, (AttentionSpec,) * 12)
        assert mapping.source_ranks_per_group == ((rank,),) * 12
        assert mapping.local_consumers == 1


def test_native_transfer_metrics_reported_by_scheduler(scheduler_config_factory):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import NixlKVConnectorStats

    cfg, kv = config_for(scheduler_config_factory, "kv_consumer")
    d = InklingNixlScheduler(cfg, kv, None, 4, 4, collect_stats=True)
    try:
        report = NixlKVConnectorStats()
        report.record_transfer(
            SimpleNamespace(xferDuration=5000, postDuration=1000, totalBytes=512, descCount=4)
        )
        outputs = acknowledge(d, kv_connector_stats=report)
        assert outputs[0].scheduler_stats.kv_connector_stats == report.to_dict()
    finally:
        d.shutdown()


def test_empty_control_step_runs_connector_once_without_forward():
    from unittest.mock import Mock

    from vllm_rlt.worker.model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner._transfer = Mock()
    step = LoopSchedulerOutput.make_empty()
    step.kv_connector_metadata = object()
    assert runner.execute_model(step) is runner._transfer.no_forward.return_value
    runner._transfer.no_forward.assert_called_once_with(step)
    step.total_num_scheduled_tokens = 1
    with pytest.raises(RuntimeError, match="isolated"):
        runner.execute_model(step)


@pytest.mark.parametrize(
    "fault", ["none", "same_group", "offset", "stride", "storage", "bounds", "missing", "dtype"]
)
def test_registered_pages_follow_the_native_plan(fault):
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_rlt.models.inkling2.pd import validate_inkling_pages

    text = SimpleNamespace(num_hidden_layers=1, loop_core_layers=range(1))
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=4, dtype=torch.bfloat16)
    groups = []
    tensors = []
    blocks = 3
    page = spec.page_size_bytes
    for kind in ("attn", "conv_state"):
        names = [f"model.layers.0.{kind}{suffix}" for suffix in ("", ".pass1", ".pass2")]
        groups.append(
            KVCacheGroup(
                dict.fromkeys(names, spec),
                FullAttentionManager.layer_config(spec).manager_config,
                4,
            )
        )
        tensors.append(KVCacheTensor(3 * blocks * page, names, blocks * page, page))
    plan = KVCacheConfig(blocks, tensors, groups, kv_cache_layout="LBNHC")
    device = torch.device("cpu")
    pages = allocate_kv_cache(plan, device, KVCacheLayout.LBNHC)
    name, peer, _ = groups[0].layer_names
    view = pages[name]
    assert view.data_ptr() == pages[groups[1].layer_names[0]].data_ptr()
    if fault == "none":
        validate_inkling_pages(text, SimpleNamespace(num_loops=3), plan, pages, device)
        return
    if fault == "same_group":
        pages[name] = pages[peer]
    elif fault == "offset":
        pages[name] = view.as_strided(view.shape, view.stride(), 1)
    elif fault == "stride":
        pages[name] = view.as_strided(view.shape, (1, *view.stride()[1:]))
    elif fault == "storage":
        pages[name] = view.clone()
    elif fault == "bounds":
        # The logical values still fit, but a READ of the last padded page
        # would extend past the allocation registered with NIXL.
        from dataclasses import replace

        group = groups[0]
        group.kv_cache_specs.update(
            dict.fromkeys(group.layer_names, replace(spec, page_size_padded=page + 16))
        )
    elif fault == "missing":
        del pages[peer]
    elif fault == "dtype":
        pages[name] = view.view(torch.float16)
    with pytest.raises(ValueError, match="geometry|backing plan|incomplete"):
        validate_inkling_pages(text, SimpleNamespace(num_loops=3), plan, pages, device)


@pytest.mark.parametrize(
    "bad", ["sleep", "prefix", "shared", "async", "extensible", "backoff", "role"]
)
def test_unsupported_configuration_fails_closed(scheduler_config_factory, bad):
    config, cache = config_for(
        scheduler_config_factory,
        "kv_producer",
        prefix=bad == "prefix",
        shared_kv=bad == "shared",
        async_scheduling=bad == "async",
    )
    config.model_config.enable_sleep_mode = bad == "sleep"
    config.cache_config.enable_extensible_kv_cache = bad == "extensible"
    config.num_reprefillable_tokens = int(bad == "backoff")
    if bad == "role":
        config.kv_transfer_config.kv_role = "kv_both"
    with pytest.raises(ValueError, match="Inkling"):
        InklingNixlScheduler(config, cache, None, 4, 4)


def test_waiting_for_kv_heartbeat_and_no_partial_read(pair, monkeypatch):
    p, d = pair
    req = prepare(pair)
    with monkeypatch.context() as m:
        m.setattr(d._kv_cache_manager, "allocate_slots", lambda *a, **kw: None)
        meta = d.schedule().kv_connector_metadata
        assert not meta.reqs_to_recv
        assert req.kv_transfer_params["remote_engine_id"] in meta.heartbeat_by_engine
        assert not d.schedule().spans
    assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    acknowledge(d, finished_recving={"dest"})
    assert not d._native_scheduler._heartbeat_req_engine
    acknowledge(p, finished_sending={"source"})


def test_repeated_cancellation_and_page_reuse(pair):
    p, d = pair
    initial = [s._kv_cache_manager.block_pool.get_num_free_blocks() for s in pair]
    seen = set()
    reused = False
    for step in range(20):
        ids, params = export(pair, f"src-{step}", length=16 + step % 2)
        req = request(f"dst-{step}", prompt=ids, max_tokens=1)
        req.kv_transfer_params = params
        d.add_request(req)
        rid = req.request_id
        plan = d.schedule()
        assert plan.kv_connector_metadata.reqs_to_recv[rid].awaiting_kvs
        pages = d._receives[rid].pages
        reused |= bool(seen.intersection(pages))
        seen.update(pages)
        if step % 2 == 0:
            d.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
            assert d.has_request(rid)
        acknowledge(d, finished_recving={rid})
        acknowledge(p, finished_sending={f"src-{step}"})
        if step % 2:
            for _ in range(5):
                complete(d, d.schedule())
            assert req.is_finished()
        assert not d.has_request(rid) and not p._sending
        assert initial == [s._kv_cache_manager.block_pool.get_num_free_blocks() for s in pair]
    assert reused


@pytest.mark.parametrize("count", [1, 4])
def test_proxy_forwards_native_transfer_params(pair, monkeypatch, count):
    import asyncio
    from pathlib import Path

    import httpx
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    from vllm_rlt.core.request import LoopRequest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/inkling_pd"))
    from proxy import generate

    p, d = pair
    tokens, params = export(pair)
    calls = []

    def handler(post):
        call = CompletionRequest.model_validate_json(post.content)
        req = LoopRequest(
            request_id="api",
            prompt_token_ids=call.prompt,
            sampling_params=call.to_sampling_params(call.max_tokens),
            pooling_params=None,
        )
        calls.append(post.url.host)
        if call.stream:
            if count == 1:
                assert req.kv_transfer_params is None
                assert call.prompt == tokens[:-1]
            else:
                assert req.kv_transfer_params == params
                assert call.prompt == tokens and call.max_tokens == count - 1
                d.add_request(req)
                assert d.schedule().kv_connector_metadata.reqs_to_recv["api"].awaiting_kvs
            # JSON permits literal Unicode line separators. Only SSE framing ends the event.
            choice = {"text": "x\u0085\u2028\u2029y", "token_ids": [42] * call.max_tokens}
            data = json.dumps({"choices": [choice]}, ensure_ascii=False)
            return httpx.Response(200, text=f"data: {data}\n\ndata: [DONE]\n\n")
        assert call.prompt == tokens[:-1] and call.max_tokens == 1
        assert req.kv_transfer_params == {"do_remote_decode": True}
        p._validate_request(req)
        return httpx.Response(
            200,
            json={
                "choices": [{"token_ids": tokens[-1:]}],
                "kv_transfer_params": params,
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return [
                ids async for ids in generate(client, "http://p", "http://d", tokens[:-1], count)
            ]

    assert asyncio.run(run()) == ([[42]] if count == 1 else [[42], [42] * 3])
    assert calls == (["p"] if count == 1 else ["p", "d"])


def test_producer_advances_under_continuous_arrivals(pair):
    p, _ = pair
    for i in range(16):
        req = request(f"p{i}", max_tokens=1)
        req.kv_transfer_params = {"do_remote_decode": True}
        p.add_request(req)
        complete(p, p.schedule())
    # The first request must reach its sample while the input is still busy.
    assert "p0" in p._sending
    assert p.has_request("p0") and p._kv_cache_manager.get_block_ids("p0")[0]


@pytest.mark.parametrize("outcome", ["read", "abort", "no_slot", "timeout"])
def test_ready_decode_gets_a_turn_before_the_next_pull(pair, outcome):
    import time

    p, d = pair
    active = prepare(pair)
    assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    ids, params = export(pair, "later")
    late = request("late", prompt=ids)
    late.kv_transfer_params = params
    d.add_request(late)
    if outcome == "no_slot":
        d.max_num_active_seqs = 1
    if outcome == "timeout":
        d._receives["late"].deadline = time.monotonic() - 0.01
    else:
        turn = d.schedule()
        assert [s.request_id for s in turn.spans] == [active.request_id]
        assert turn.kv_connector_metadata is None
        assert d._receives["late"].pages is None
        complete(d, turn)
        if outcome == "abort":
            d.finish_requests("late", RequestStatus.FINISHED_ABORTED)
    meta = d.schedule().kv_connector_metadata
    if outcome == "no_slot":
        assert params["remote_engine_id"] in meta.heartbeat_by_engine
        assert not meta.reqs_to_recv
        assert d._receives["late"].pages is None
    elif outcome == "read":
        assert meta.reqs_to_recv["late"].awaiting_kvs
        assert d._receives["late"].pages and not late.num_computed_tokens
    else:
        assert not meta.reqs_to_recv["late"].awaiting_kvs
        assert not d.has_request("late")


def test_benchmark_expires_idle_connections_before_vllm(monkeypatch, tmp_path):
    import asyncio
    import sys
    from pathlib import Path

    import httpx

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/inkling_pd"))
    import bench

    async_client = httpx.AsyncClient
    calls = []

    def client(**kwargs):
        # vLLM closes idle connections at five seconds by default.
        assert 0 < kwargs.get("limits", httpx.Limits()).keepalive_expiry < 5
        return async_client(**kwargs)

    async def generate(client, prefill, decode, prompt, count):
        calls.append(decode)
        yield [42] * count

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(bench, "generate", generate)
    args = "bench --prefill http://p --decode http://d --cases 4/2 --concurrency 1".split()
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(tmp_path / "output.jsonl")])
    asyncio.run(bench.main())
    assert calls == [None, "http://d"]
