"""Real native control plane and cache allocator. Only worker replies are simulated."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_handoff import compatible_pages, handoff_key
from vllm_rlt.core.pd_nixl import InklingNixlScheduler


def config_for(factory, role, *, tp=2, max_inflight=None, per_step=None, **kwargs):
    config, cache = factory(sliding_window=5, **kwargs)
    config.model_config.hf_text_config.loop_core_layers = range(1, 4)
    config.model_config.enforce_eager = True
    config.model_config.enable_sleep_mode = False
    config.model_config.dtype = torch.bfloat16
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.scheduler_config.max_num_inflight_kv_loads = max_inflight
    config.scheduler_config.max_async_kv_loads_per_step = per_step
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


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_varloop_checkpoint_text_config(scheduler_config_factory, role):
    config, cache = config_for(scheduler_config_factory, role)
    config.model_config.hf_text_config = Inkling2ModelConfig(
        model_type="inkling2_loop_text",
        loop_config=dict(core_start=1, core_end=4, num_passes=3, gate_rank=1, is_varloop=True),
        loop_num_passes=3,
        loop_share_cache=False,
    )
    scheduler = InklingNixlScheduler(config, cache, None, 4, 4)
    try:
        assert scheduler.layout.num_loops == 3
    finally:
        scheduler.shutdown()


@pytest.fixture
def pair(scheduler_config_factory, request):
    def make(role):
        config, cache = config_for(scheduler_config_factory, role, **getattr(request, "param", {}))
        block_size = math.lcm(*(group.block_size for group in cache.kv_cache_groups))
        return InklingNixlScheduler(config, cache, None, block_size, 4)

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
        assert not out and rid not in p._sending
    assert req.is_finished() and p.has_request(rid)
    result = out[0].outputs[0]
    assert result.new_token_ids == [42]
    assert p.schedule().kv_connector_metadata.reqs_to_send
    # The proxy forwards the JSON object exactly once.
    params = json.loads(json.dumps(result.kv_transfer_params))
    assert params["remote_num_tokens"] == len(prompt)
    return prompt + [42], params


def prepare(pair, length=13, *, rid="dest", max_tokens=3):
    _, d = pair
    source = "source" if rid == "dest" else f"source-{rid}"
    tokens, params = export(pair, source, length)
    dest = request(rid, prompt=tokens, max_tokens=max_tokens)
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
        ("remote_lease_extension", True),
        ("remote_blocks_expiry_time", None),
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


@pytest.mark.parametrize(
    "fault", ["frontier", "missing", "empty", "wrong_id", "bad_pages", "wrong_page"]
)
def test_unpublished_export_is_aborted_before_worker_lease(pair, monkeypatch, fault):
    p, _ = pair
    finish = p.connector.request_finished_all_groups

    def broken(req, blocks):
        held, params = finish(req, blocks)
        if req.request_id == "bad":
            assert held and params
            if fault == "frontier":
                params["remote_num_tokens"] -= 1
            elif fault == "missing":
                del params["remote_host"]
            elif fault == "wrong_id":
                params["remote_request_id"] = "other"
            elif fault == "bad_pages":
                params["remote_block_ids"] = ()
            elif fault == "wrong_page":
                params["remote_block_ids"] = p._kv_cache_manager.get_block_ids("good")
            else:
                params = None
        return held, params

    monkeypatch.setattr(p.connector, "request_finished_all_groups", broken)
    for rid in ("good", "bad"):
        req = request(rid, prompt=[1, 2], max_tokens=1)
        req.kv_transfer_params = {"do_remote_decode": True}
        p.add_request(req)
    for _ in range(15):
        outputs = complete(p, p.schedule(), 42)
        if outputs:
            break
    result = {item.request_id: item for item in outputs[0].outputs}
    assert result["bad"].error.code == "kv_transfer_failed"
    assert result["bad"].kv_transfer_params is None and not result["bad"].new_token_ids
    assert result["good"].kv_transfer_params["remote_request_id"] == "good"
    assert p._sending == {"good"}
    control = p.schedule()
    meta = control.kv_connector_metadata
    assert meta.reqs_not_processed == {"bad"}
    assert set(meta.reqs_to_send) == {"good"}
    assert p.has_request("bad") and any(p._kv_cache_manager.get_block_ids("bad"))
    complete(p, control)
    assert not p.has_request("bad") and not any(p._kv_cache_manager.get_block_ids("bad"))
    assert p.has_request("good") and any(p._kv_cache_manager.get_block_ids("good"))
    acknowledge(p, finished_sending={"good"})
    assert not p.has_request("good")
    assert p.schedule().finished_req_ids == {"bad", "good"}
    assert not p.has_finished_requests()


@pytest.mark.parametrize("pause", [PauseState.PAUSED_NEW, PauseState.PAUSED_ALL])
def test_pause_before_allocation_waits_for_resume(pair, pause):
    _, d = pair
    req = prepare(pair)
    d.set_pause_state(pause)
    step = d.schedule()
    assert not step.spans and step.kv_connector_metadata is None
    assert not d.get_num_unfinished_requests() and not d.has_requests()
    assert not any(d._kv_cache_manager.get_block_ids(req.request_id))
    d.set_pause_state(PauseState.UNPAUSED)
    assert d.has_requests()
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"dest"}


def test_full_pause_drains_read_but_defers_installation(pair):
    _, d = pair
    req = prepare(pair)
    assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    blocks = d._kv_cache_manager.get_block_ids("dest")
    d.set_pause_state(PauseState.PAUSED_ALL)
    assert d.schedule().kv_connector_metadata is not None
    acknowledge(d, finished_recving={"dest"})
    assert req.status == RequestStatus.WAITING
    assert not d.has_requests() and not d.schedule().spans
    d.set_pause_state(PauseState.UNPAUSED)
    assert d.has_requests()
    first = d.schedule()
    assert [r.req_id for r in first.scheduled_new_reqs] == ["dest"]
    assert first.scheduled_new_reqs[0].block_ids == blocks


def test_pause_drains_import_through_first_install_only(pair):
    _, d = pair
    req = prepare(pair, max_tokens=1)
    assert d.schedule().kv_connector_metadata.reqs_to_recv["dest"].awaiting_kvs
    blocks = d._kv_cache_manager.get_block_ids("dest")
    prepare(pair, rid="queued")
    d.set_pause_state(PauseState.PAUSED_NEW)
    assert d.get_num_unfinished_requests() == 1
    assert not d.schedule().kv_connector_metadata.reqs_to_recv
    acknowledge(d, finished_recving={"dest"})
    assert req.status == RequestStatus.WAITING and d.get_num_unfinished_requests() == 1
    first = d.schedule()
    assert [r.req_id for r in first.scheduled_new_reqs] == ["dest"]
    assert first.scheduled_new_reqs[0].block_ids == blocks
    assert first.spans[0].token_start == 13 and first.total_num_scheduled_tokens == 1
    complete(d, first)
    for _ in range(4):
        complete(d, d.schedule())
    assert req.is_finished()
    cleanup = d.schedule()
    assert cleanup.finished_req_ids == {"dest"}
    assert not d.has_requests() and d.has_request("queued")
    d.set_pause_state(PauseState.UNPAUSED)
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"queued"}


def test_export_reclaims_sliding_window_before_send_completion(pair, monkeypatch):
    p, d = pair
    kv = p._kv_cache_manager
    free = kv.block_pool.get_num_free_blocks
    initial = free()
    last = {}
    commit = p._commit_tokens

    def at_last_chunk(req, *args, **kwargs):
        last["free"] = free()
        last["table"] = kv.get_block_ids(req.request_id)
        return commit(req, *args, **kwargs)

    monkeypatch.setattr(p, "_commit_tokens", at_last_chunk)
    req = prepare(pair, 16)
    assert free() == last["free"] + 3
    full, swa = kv.get_block_ids("source")
    assert full == last["table"][0]
    assert swa == [0, 0, 0, last["table"][1][-1]]
    read = d.schedule().kv_connector_metadata.reqs_to_recv[req.request_id]
    assert read.remote.block_ids[0] == full
    assert [b for b in read.remote.block_ids[1] if b] == [swa[-1]]
    assert read.local_block_ids[1] == [d._kv_cache_manager.get_block_ids("dest")[1][3]]
    assert free() == initial - 5 and p.has_request("source")
    acknowledge(p, finished_sending={"source"})
    assert free() == initial


@pytest.mark.parametrize(
    "pair,per_step", [({"per_step": 1}, True), ({"max_inflight": 1}, False)], indirect=["pair"]
)
def test_native_load_limits(pair, per_step):
    _, d = pair
    for rid in ("a", "b", "c"):
        prepare(pair, rid=rid)
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"a"}
    second = d.schedule().kv_connector_metadata.reqs_to_recv
    if per_step:
        assert set(second) == {"b"}
        assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"c"}
    else:
        assert not second
        acknowledge(d, finished_recving={"a"})
        # Force a control turn before normal installation. The completed load
        # still owns a slot until the request is admitted.
        d._dirty = True
        assert not d.schedule().kv_connector_metadata.reqs_to_recv
        first = d.schedule()
        assert [row.req_id for row in first.scheduled_new_reqs] == ["a"]
        complete(d, first)
        assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"b"}


@pytest.mark.parametrize("pair", [{"max_inflight": 1}], indirect=True)
@pytest.mark.parametrize("expire", [False, True])
def test_draining_load_holds_budget_and_checks_deadlines(pair, expire):
    import time

    _, d = pair
    for rid in ("a", "b", "c"):
        prepare(pair, rid=rid)
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"a"}
    if expire:
        d._receives["a"].deadline = time.monotonic() - 0.01
    else:
        d.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    d._receives["c"].deadline = time.monotonic() - 0.01
    cleanup = d.schedule()
    sends = cleanup.kv_connector_metadata.reqs_to_recv
    assert set(sends) == {"c"} and not sends["c"].awaiting_kvs
    errors = complete(d, cleanup)[0].outputs
    assert {err.request_id for err in errors} == ({"a", "c"} if expire else {"c"})
    assert not d.schedule().kv_connector_metadata.reqs_to_recv
    assert d._kv_cache_manager.get_block_ids("a")[0]
    acknowledge(d, finished_recving={"a"})
    assert not d.has_request("a")
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"b"}


@pytest.mark.parametrize("pair", [{"per_step": 1}], indirect=True)
def test_failed_reservation_does_not_spend_load_budget(pair, monkeypatch):
    _, d = pair
    for rid in ("a", "b", "c"):
        prepare(pair, rid=rid)
    allocate = d._kv_cache_manager.allocate_slots

    def reserve(req, *args, **kwargs):
        return None if req.request_id == "a" else allocate(req, *args, **kwargs)

    monkeypatch.setattr(d._kv_cache_manager, "allocate_slots", reserve)
    assert set(d.schedule().kv_connector_metadata.reqs_to_recv) == {"b"}


@pytest.mark.parametrize("abort", [False, True])
def test_installed_decode_cleanup_only_retires_worker_slot(pair, abort, monkeypatch):
    _, d = pair
    req = prepare(pair, max_tokens=1)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    finishes = []
    finish = d.connector.request_finished_all_groups

    def record(request, blocks):
        finishes.append(request.request_id)
        return finish(request, blocks)

    monkeypatch.setattr(d.connector, "request_finished_all_groups", record)
    complete(d, d.schedule())
    if abort:
        d.finish_requests("dest", RequestStatus.FINISHED_ABORTED)
    else:
        for _ in range(4):
            complete(d, d.schedule())
    assert req.is_finished() and finishes == ["dest"]
    cleanup = d.schedule()
    assert cleanup.finished_req_ids == {"dest"}
    assert cleanup.kv_connector_metadata is None and not d.has_requests()


def test_decode_cleanup_preserves_other_abort_notification(pair):
    _, d = pair
    prepare(pair)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    complete(d, d.schedule())
    prepare(pair, rid="early")
    d.finish_requests(["early", "dest"], RequestStatus.FINISHED_ABORTED)
    control = d.schedule()
    assert set(control.kv_connector_metadata.reqs_to_recv) == {"early"}
    assert not control.kv_connector_metadata.reqs_to_recv["early"].awaiting_kvs
    assert d.schedule().finished_req_ids == {"dest"}


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("name", ["NixlConnector", "NixlPullConnector", "NixlPushConnector"])
def test_resolve_native_pull_connector(scheduler_config_factory, role, name):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlPullConnector

    config, cache = config_for(scheduler_config_factory, role)
    config.kv_transfer_config.kv_connector = name
    if name == "NixlPushConnector":
        with pytest.raises(ValueError, match="pull"):
            InklingNixlScheduler(config, cache, None, 4, 4)
        return
    scheduler = InklingNixlScheduler(config, cache, None, 4, 4)
    try:
        assert type(scheduler.connector) is NixlPullConnector
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("preemptions", [0, 1])
def test_external_hit_recorded_once_at_first_admission(pair, monkeypatch, preemptions):
    _, d = pair
    req = prepare(pair)
    d.schedule()
    acknowledge(d, finished_recving={"dest"})
    req.num_preemptions = preemptions
    calls = []

    def record(self, num_prompt_tokens, num_local_cached_tokens, num_external_cached_tokens):
        calls.append((num_prompt_tokens, num_local_cached_tokens, num_external_cached_tokens))

    monkeypatch.setattr(type(req.prefill_stats), "set", record)
    assert d.schedule().scheduled_new_reqs
    assert calls == ([] if preemptions else [(14, 0, 13)])


@pytest.mark.parametrize("pair", [{"sliding_window_block_size": 8}], indirect=True)
@pytest.mark.parametrize("length", [15, 16, 17])
def test_pull_clips_once_per_submission_and_excludes_t0(pair, length, monkeypatch):
    _, d = pair
    req = prepare(pair, length)
    clips = []
    clip = d._native_scheduler.get_exchange_clipped_blocks

    def record(blocks, *args, **kwargs):
        clips.append(blocks)
        return clip(blocks, *args, **kwargs)

    monkeypatch.setattr(d._native_scheduler, "get_exchange_clipped_blocks", record)
    read = d.schedule().kv_connector_metadata.reqs_to_recv[req.request_id]
    assert len(clips) == 1
    tables = d._kv_cache_manager.get_block_ids(req.request_id)
    for ids, table, size in zip(read.local_block_ids, tables, (4, 8), strict=True):
        expected = [b for b in table[: (length + size - 1) // size] if b]
        assert ids == expected
        if length % size == 0:
            assert table[-1] not in ids


def test_hole_in_live_suffix_rejected_before_pull(pair):
    _, d = pair
    tokens, params = export(pair, length=15)
    params["remote_block_ids"][1][-1] = 0
    params["rlt_handoff"] = handoff_key(tokens, params)
    req = request("hole", prompt=tokens)
    req.kv_transfer_params = params
    d.add_request(req)
    step = d.schedule()
    assert not step.kv_connector_metadata.reqs_to_recv["hole"].awaiting_kvs
    assert complete(d, step)[0].outputs[0].error.code == "kv_transfer_failed"
    assert not d.has_request("hole") and not any(d._kv_cache_manager.get_block_ids("hole"))


def test_normal_receipt_never_scans_pending_reads(pair, monkeypatch):
    _, d = pair
    prepare(pair)
    d.schedule()

    class NoScan(dict):
        def values(self):
            pytest.fail("an ordinary receipt must not walk pending READs")

        items = values
        __iter__ = values

    monkeypatch.setattr(d, "_receives", NoScan(d._receives))
    acknowledge(d)
    acknowledge(d, finished_recving={"dest"})
    assert d._request_states["dest"].request.status == RequestStatus.WAITING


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
    assert p.schedule().finished_req_ids == {"source"}
    for control in (p.schedule(), d.schedule()):
        assert control.kv_connector_metadata is not None
        assert not control.spans and not control.total_num_scheduled_tokens
        assert control.iteration_details == IterationDetails()

    acknowledge(d, finished_recving={"dest"})
    first = d.schedule()
    # The producer-sampled token is the only uncached prompt token on D.
    assert first.iteration_details.num_prefill_requests == 1
    assert first.iteration_details.num_prefill_tokens == 1


def test_idle_polls_collect_completions_without_resubmitting_or_skipping_cleanup(pair):
    p, d = pair
    req = prepare(pair)
    read = d.schedule()
    assert read.kv_connector_metadata.reqs_to_recv.keys() == {"dest"}
    complete(d, read)
    release = p.schedule()
    assert release.finished_req_ids == {"source"} and release.kv_connector_metadata is None
    complete(p, release)

    for engine, field, rid in ((p, "finished_sending", "source"), (d, "finished_recving", "dest")):
        for turn in range(4):
            poll = engine.schedule()
            assert poll.has_pending_kv_transfers and not poll.spans
            meta = poll.kv_connector_metadata
            assert meta is not None and not meta.reqs_to_recv and not meta.reqs_to_send
            reply = KVConnectorOutput(**{field: {rid}}) if turn == 3 else None
            engine.update_from_output(
                poll, ModelRunnerOutput(req_ids=[], kv_connector_output=reply)
            )
    assert not p.has_request("source")
    assert req.status == RequestStatus.WAITING and req.num_computed_tokens == 13
    assert d.schedule().scheduled_new_reqs[0].req_id == "dest"


def test_timeout_on_idle_poll_reports_once_and_drains(pair):
    import time

    _, d = pair
    prepare(pair)
    complete(d, d.schedule())
    d._receives["dest"].deadline = time.monotonic() - 0.01
    poll = d.schedule()
    assert poll.kv_connector_metadata is not None and not poll.kv_connector_metadata.reqs_to_recv
    assert complete(d, poll)[0].outputs[0].error.code == "kv_transfer_failed"
    assert d._kv_cache_manager.get_block_ids("dest")[0]
    done = acknowledge(d, finished_recving={"dest"})
    assert not any(v.outputs for v in done.values()) and not d.has_request("dest")
    assert not any(d._kv_cache_manager.get_block_ids("dest"))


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
        acknowledge(d, invalid_block_ids={meta.local_block_ids[0][0]})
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


@pytest.fixture
def control_runner(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu.kv_connector import KVConnector
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner._uva_capacity = 1
    runner._cross_depth_decode = False
    runner._loop_cudagraph_manager = None
    runner.vllm_config = Mock()
    runner.vllm_config.scheduler_config.get_scheduler_cls.return_value = InklingNixlScheduler
    runner.model_state = Mock()
    native = Mock(spec=KVConnector)
    runner.kv_connector = native
    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", lambda self: None)
    runner.initialize_kv_cache()
    runner.model_state.validate_kv_transfer.assert_called_once_with(runner)
    return runner, native


def test_empty_control_step_runs_connector_once_without_forward(control_runner):
    runner, native = control_runner
    step = LoopSchedulerOutput.make_empty()
    step.kv_connector_metadata = object()
    step.has_pending_kv_transfers = True
    assert runner.execute_model(step) is native.no_forward.return_value
    native.no_forward.assert_called_once_with(step)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("total_num_scheduled_tokens", 1),
        ("num_scheduled_tokens", {"a": 1}),
        ("finished_req_ids", {"a"}),
        ("scheduled_new_reqs", [object()]),
        ("preempted_req_ids", {"a"}),
        ("discarded_states", {"a": (1,)}),
        ("new_block_ids_to_zero", [1]),
        ("kv_cache_block_copies", [object()]),
        ("scheduled_spec_decode_tokens", {"a": [2]}),
        ("transfer_replay", "exact"),
        ("scheduled_cached_reqs", None),
    ],
)
def test_control_cannot_swallow_model_updates(control_runner, field, change):
    runner, native = control_runner
    step = LoopSchedulerOutput.make_empty()
    step.kv_connector_metadata = object()
    if field == "scheduled_cached_reqs":
        step.scheduled_cached_reqs.new_block_ids.append(([1],))
    else:
        setattr(step, field, change)
    with pytest.raises(RuntimeError, match="isolated"):
        runner.execute_model(step)
    native.no_forward.assert_not_called()


def test_worker_polls_without_running_connector_per_pass(control_runner):
    from vllm.v1.worker.gpu_worker import Worker

    runner, native = control_runner
    worker = object.__new__(Worker)
    worker.model_runner = runner
    connector = runner.kv_connector
    step = LoopSchedulerOutput.make_empty()
    connector.pre_forward(step)
    connector.finish_forward()
    connector.post_forward(set())
    connector.no_forward(step)
    assert connector.transfer_results_taker() is None
    assert not native.mock_calls
    native.next_poll_time.return_value = 123.0
    assert worker.next_kv_transfer_poll_time() == 123.0
    worker.poll_kv_transfers()
    native.poll.assert_called_once_with()
    connector.reset_capture_state()
    native.reset_capture_state.assert_called_once_with()
    connector.set_disabled(True)
    native.set_disabled.assert_called_once_with(True)


def test_polled_failure_is_taken_once_by_next_control(control_runner, monkeypatch):
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
    from vllm.v1.worker.gpu import kv_connector

    from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector

    # Use the pinned MRv2 queue. Only the device connector and CUDA context are fakes.
    runner, _ = control_runner
    agent = Mock(supports_transfer_polling=True)
    agent.get_block_ids_with_load_errors.return_value = set()
    agent.get_kv_connector_stats.return_value = None
    agent.get_kv_connector_kv_cache_events.return_value = None
    agent.build_connector_worker_meta.return_value = None
    agent.get_transfer_results.side_effect = [
        KVConnectorTransferResults(),
        KVConnectorTransferResults(finished_recving={"r"}, failed_recving={"r"}),
        KVConnectorTransferResults(),
        KVConnectorTransferResults(),
    ]
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", agent)
    monkeypatch.setattr(kv_connector, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(kv_connector, "get_forward_context", lambda: None)
    runner.vllm_config.parallel_config.pipeline_parallel_size = 1
    active = kv_connector.ActiveKVConnector(runner.vllm_config, {})
    runner.kv_connector = TransferOnlyKVConnector(active)
    control = LoopSchedulerOutput.make_empty()
    control.kv_connector_metadata = object()
    control.has_pending_kv_transfers = True
    assert runner.execute_model(control).kv_connector_output is None
    assert runner.kv_connector.next_poll_time() is not None
    runner.kv_connector.poll()
    assert runner.kv_connector.post_forward(set()) is None
    result = runner.execute_model(control).kv_connector_output
    assert result.finished_recving == result.failed_recving == {"r"}
    assert runner.execute_model(control).kv_connector_output is None
    assert agent.start_load_kv.call_count == 3


def test_shutdown_stays_with_native_worker(control_runner, monkeypatch):
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.v1.worker import gpu_worker

    runner, _ = control_runner
    agent = Mock()
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", agent)
    monkeypatch.setattr(gpu_worker, "ensure_ec_transfer_shutdown", None)
    monkeypatch.setattr(gpu_worker, "gc", Mock())
    worker = object.__new__(gpu_worker.Worker)
    worker.model_runner = runner
    runner.shutdown = Mock()
    worker.elastic_ep_executor = Mock()
    worker.profiler = None
    worker.shutdown()
    kv_transfer_state.ensure_kv_transfer_shutdown()
    agent.shutdown.assert_called_once_with()
    assert not kv_transfer_state.has_kv_transfer_group()


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "same_group",
        "offset",
        "stride",
        "storage",
        "bounds",
        "missing",
        "dtype",
        "aliased_name",
        "unknown_layout",
        "missing_layout",
        "noncompact",
        "missing_pass",
        "compressed",
        "unplanned",
        "out_of_range",
        "split_kernel",
        "wrong_kernel",
        "mixed_group",
        "different_capacity",
    ],
)
@pytest.mark.parametrize("order", ["LBNHC", "LBHNC"])
def test_registered_pages_follow_the_native_plan(fault, order):
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_rlt.models.inkling2.pd import validate_inkling_pages

    # Exercise vLLM's actual lookup with noncanonical layer and pass names.
    attn = object.__new__(Inkling2Attention)
    torch.nn.Module.__init__(attn)
    attn.prefix = "stack.alpha.query"
    attn.kv_cache = torch.empty(0)
    attn.pass_caches = [
        SimpleNamespace(prefix=name, kv_cache=torch.empty(0)) for name in ("extra.b", "extra.c")
    ]
    conv = [SimpleNamespace(prefix=f"short/{n}") for n in (7, 11, 13)]
    layer = SimpleNamespace(attn=attn, conv_states=conv)
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=1), loop_core=range(1), layers=[layer]
    )
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=4, dtype=torch.bfloat16)
    groups = []
    tensors = []
    blocks = 3
    page = spec.page_size_bytes
    for names in (["stack.alpha.query", "extra.b", "extra.c"], ["short/7", "short/11", "short/13"]):
        groups.append(
            KVCacheGroup(
                dict.fromkeys(names, spec),
                FullAttentionManager.layer_config(spec).manager_config,
                4,
            )
        )
        tensors.append(KVCacheTensor(3 * blocks * page, names, blocks * page, page))
    plan = KVCacheConfig(blocks, tensors, groups, kv_cache_layout=order)
    device = torch.device("cpu")
    kernel_sizes = [2, 4] if fault in ("split_kernel", "wrong_kernel") else [4, 4]
    pages = allocate_kv_cache(plan, device, KVCacheLayout[order], kernel_sizes)
    name, peer, _ = groups[0].layer_names
    view = pages[name]
    assert view.data_ptr() == pages[groups[1].layer_names[0]].data_ptr()
    if fault in ("none", "split_kernel"):
        validate_inkling_pages(
            model, SimpleNamespace(num_loops=3), plan, pages, device, kernel_sizes
        )
        return
    if fault == "wrong_kernel":
        kernel_sizes = [4, 4]
    elif fault == "mixed_group":
        tensors[0].layers[-1], tensors[1].layers[-1] = tensors[1].layers[-1], tensors[0].layers[-1]
    elif fault == "different_capacity":
        from dataclasses import replace

        tensors[1] = replace(tensors[1], size=tensors[1].size + 1)
    elif fault == "same_group":
        pages[name] = pages[peer]
    elif fault == "offset":
        pages[name] = view.as_strided(view.shape, view.stride(), 1)
    elif fault == "stride":
        pages[name] = view.as_strided(view.shape, (1, *view.stride()[1:]))
    elif fault == "storage":
        pages[name] = view.clone()
    elif fault == "unknown_layout":
        plan.kv_cache_layout = "UNKNOWN"
    elif fault == "missing_layout":
        plan.kv_cache_layout = None
    elif fault == "noncompact":
        plan.kv_cache_layout = "LHBNC"
    elif fault == "aliased_name":
        conv[2].prefix = attn.prefix
    elif fault == "missing_pass":
        attn.pass_caches.pop()
    elif fault == "compressed":
        from dataclasses import replace

        groups[0].kv_cache_specs.update(
            dict.fromkeys(groups[0].layer_names, replace(spec, tokens_per_state=2))
        )
    elif fault == "unplanned":
        conv[0].prefix = "unregistered"
    elif fault == "out_of_range":
        model.loop_core = range(2)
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
    with pytest.raises(
        ValueError, match="geometry|backing plan|incomplete|duplicate|core layers|page layout"
    ):
        validate_inkling_pages(
            model, SimpleNamespace(num_loops=3), plan, pages, device, kernel_sizes
        )


@pytest.mark.parametrize(
    "bad",
    [
        "sleep",
        "prefix",
        "shared",
        "async",
        "extensible",
        "backoff",
        "role",
        "other",
        "untyped_loop_text",
        "dtype",
        "dtype_string",
    ],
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
    if bad == "other":
        config.model_config.hf_text_config.model_type = "other"
    if bad == "untyped_loop_text":
        config.model_config.hf_text_config.model_type = "inkling2_loop_text"
    if bad in ("dtype", "dtype_string"):
        config.model_config.dtype = torch.float16 if bad == "dtype" else "torch.bfloat16"
    if bad == "role":
        config.kv_transfer_config.kv_role = "kv_both"
    with pytest.raises(ValueError, match="Inkling|NIXL"):
        InklingNixlScheduler(config, cache, None, 4, 4)


def test_unexpected_native_prompt_truncation_is_rejected_before_allocation(pair, monkeypatch):
    p, _ = pair
    req = request("truncated", prompt=[1, 2, 3], max_tokens=1)
    req.kv_transfer_params = {"do_remote_decode": True}

    def truncate(request):
        request.num_prompt_tokens -= 1

    monkeypatch.setattr(p.connector, "on_new_request", truncate)
    p.add_request(req)
    assert not p.has_request("truncated")
    step = p.schedule()
    assert not step.spans and step.kv_connector_metadata.reqs_not_processed == {"truncated"}
    assert complete(p, step)[0].outputs[0].error.code == "kv_transfer_failed"
    assert not p.has_finished_requests()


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
        pages = {
            b for ids in plan.kv_connector_metadata.reqs_to_recv[rid].local_block_ids for b in ids
        }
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


@pytest.mark.parametrize("model", [None, "my-inkling"])
@pytest.mark.parametrize("count", [1, 4])
def test_proxy_forwards_native_transfer_params(pair, monkeypatch, count, model):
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
        assert call.model == (model or "inkling")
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
            options = {} if model is None else {"model": model}
            stream = generate(client, "http://p", "http://d", tokens[:-1], count, **options)
            return [ids async for ids in stream]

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
        assert "late" not in d._submitted
        complete(d, turn)
        if outcome == "abort":
            d.finish_requests("late", RequestStatus.FINISHED_ABORTED)
    meta = d.schedule().kv_connector_metadata
    if outcome == "no_slot":
        assert params["remote_engine_id"] in meta.heartbeat_by_engine
        assert not meta.reqs_to_recv
        assert "late" not in d._submitted
    elif outcome == "read":
        assert meta.reqs_to_recv["late"].awaiting_kvs
        assert "late" in d._submitted and not late.num_computed_tokens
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

    async def generate(client, prefill, decode, prompt, count, *, model):
        calls.append((decode, model))
        yield [42] * count

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(bench, "generate", generate)
    args = "bench --prefill http://p --decode http://d --cases 4/2 --concurrency 1".split()
    output = tmp_path / "output.jsonl"
    monkeypatch.setattr(sys, "argv", [*args, "--model", "served-loop", "--output", str(output)])
    asyncio.run(bench.main())
    assert calls == [(None, "served-loop"), ("http://d", "served-loop")]
    assert [json.loads(line)["model"] for line in output.read_text().splitlines()] == [
        "served-loop",
        "served-loop",
    ]
