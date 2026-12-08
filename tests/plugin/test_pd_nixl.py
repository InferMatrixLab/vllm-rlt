"""Native scheduler and metadata, with simulated worker acknowledgements only."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from vllm.config import KVTransferConfig
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_nixl import InklingNixlScheduler, compatible_pages


@pytest.fixture
def pair(tmp_path, monkeypatch, scheduler_config_factory):
    monkeypatch.setenv("RLT_PD_ROOT", str(tmp_path))

    def make(role):
        config, cache = scheduler_config_factory(sliding_window=5, shared_kv=False)
        text = config.model_config.hf_text_config
        text.num_hidden_layers, text.hidden_size, text.loop_core_layers = 24, 2304, range(6, 18)
        config.model_config.enforce_eager = True
        config.model_config.dtype = "torch.bfloat16"
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        config.cache_config.block_size = 4
        parallel = config.parallel_config
        parallel.tensor_parallel_size = parallel.world_size = 2
        parallel.data_parallel_size = parallel.pipeline_parallel_size = 1
        parallel.data_parallel_index = 0
        config.num_hash_lookahead_tokens = config.num_reprefillable_tokens = 0
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="NixlConnector",
            kv_buffer_device="cuda",
            kv_role="kv_producer" if role == "prefill" else "kv_consumer",
        )
        monkeypatch.setenv("RLT_PD_ROLE", role)
        return InklingNixlScheduler(config, cache, None, 4, 4)

    p, d = make("prefill"), make("decode")
    yield p, d, tmp_path
    p.shutdown()
    d.shutdown()


def acknowledge(scheduler, **fields):
    return scheduler.update_from_output(
        LoopSchedulerOutput.make_empty(),
        ModelRunnerOutput(
            req_ids=[], sampled_token_ids=[], kv_connector_output=KVConnectorOutput(**fields)
        ),
    )


def export(pair, rid="source"):
    p, _, root = pair
    ticket = uuid4().hex
    (root / ticket).mkdir()
    prompt = list(range(1, 14))
    req = request(rid, prompt=prompt, max_tokens=1)
    req.sampling_params.extra_args = {"rlt_pd_ticket": ticket}
    p.add_request(req)
    for _ in range(20):
        complete(p, p.schedule(), 42)
        if req.is_finished():
            break
    assert req.is_finished() and p.has_request(rid)
    assert p.schedule().kv_connector_metadata.reqs_to_send
    receipt = next((root / ticket).glob("sample-*"))
    params = json.loads(receipt.read_text())["transfer"]
    assert params["remote_num_tokens"] == len(prompt)
    return ticket, prompt + [42], receipt


def prepare(pair):
    _, d, _ = pair
    ticket, tokens, _ = export(pair)
    dest = request("dest", prompt=tokens)
    dest.sampling_params.extra_args = {"rlt_pd_ticket": ticket}
    d.add_request(dest)
    return dest


def test_unconfirmed_receipt_never_reaches_native_admission(pair):
    from vllm.exceptions import VLLMValidationError

    p, d, _ = pair
    ticket, tokens, path = export(pair)
    original = path.read_text()
    rec = json.loads(original)
    rec["transfer"]["remote_registration_generation"] += 1
    path.write_text(json.dumps(rec))
    req = request("wrong", prompt=tokens)
    req.sampling_params.extra_args = {"rlt_pd_ticket": ticket}
    with pytest.raises(VLLMValidationError):
        d._check_receipt(req, path.parent, tokens)
    assert not d._receives and not d._native_scheduler._reqs_need_recv
    assert req.kv_transfer_params is None
    path.write_text(original)
    dest = request("correct", prompt=tokens)
    dest.sampling_params.extra_args = {"rlt_pd_ticket": ticket}
    d.add_request(dest)
    assert d.schedule().kv_connector_metadata.reqs_to_recv["correct"].awaiting_kvs
    acknowledge(d, finished_recving={"correct"})
    acknowledge(p, finished_sending={"source"})
    assert not p._issuer.live and not d._receives


def test_republished_native_metadata_while_waiting(pair, monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import NixlHandshakePayload

    p, d, _ = pair
    old = prepare(pair)
    native = p._native_scheduler
    generation = native._registration_generation
    # Exercise the real encoder and epoch publisher; this scheduler test has no agents.
    with monkeypatch.context() as m:
        m.setattr(native, "_nixl_handshake_listener_t", object())
        payload = {(0, 0): NixlHandshakePayload("cpu-control", b"new-registration")}
        native.set_xfer_handshake_metadata(payload)
        native.set_xfer_handshake_metadata(payload)
    assert native._registration_generation == generation + 1
    control = d.schedule()
    assert not control.kv_connector_metadata.reqs_to_recv
    assert old.is_finished() and not d._receives and not d.has_request(old.request_id)
    assert not any(d._kv_cache_manager.get_block_ids(old.request_id))
    acknowledge(p, finished_sending={"source"})
    successor = prepare(pair)
    assert d.schedule().kv_connector_metadata.reqs_to_recv[successor.request_id].awaiting_kvs
    acknowledge(d, finished_recving={successor.request_id})
    acknowledge(p, finished_sending={"source"})
    assert not p._issuer.live and not d._receives


@pytest.mark.parametrize("outcome", ["success", "failure", "invalid", "abort", "timeout"])
def test_native_pull_lifecycle(pair, outcome):
    p, d, _ = pair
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
    _, d, _ = pair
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

    _, d, _ = pair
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


@pytest.mark.parametrize("degree", [1, 2])
def test_native_rank_mapping(degree):
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import compute_tp_mapping
    from vllm.v1.kv_cache_interface import AttentionSpec

    for rank in range(degree):
        topology = TransferTopology(rank, degree, 64, "D", False, False, 8, [])
        mapping = compute_tp_mapping(topology, degree, (AttentionSpec,) * 12)
        assert mapping.source_ranks_per_group == ((rank,),) * 12
        assert mapping.local_consumers == 1


def test_empty_control_step_runs_connector_once_without_forward():
    from unittest.mock import Mock

    from vllm_rlt.worker.model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner._inkling_transfer = Mock()
    step = LoopSchedulerOutput.make_empty()
    step.kv_connector_metadata = object()
    assert runner.execute_model(step) is runner._inkling_transfer.no_forward.return_value
    runner._inkling_transfer.no_forward.assert_called_once_with(step)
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

    from vllm_rlt.worker.pd import validate_inkling_pages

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
        validate_inkling_pages(text, plan, pages, device)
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
        validate_inkling_pages(text, plan, pages, device)


def test_native_replay_keeps_the_ticket_and_reads_native_page_counts(tmp_path, monkeypatch):
    from examples.inkling_pd import bench

    calls = []

    def generate(endpoint, prompt, count, params, times, tokens):
        calls.append(dict(params))
        if endpoint == "P":
            path = tmp_path / params["rlt_pd_ticket"] / "sample-history"
            transfer = dict(tp_size=1, remote_num_tokens=len(prompt), remote_block_ids=[[5], [9]])
            path.write_text(json.dumps({"transfer": transfer}))
        times.extend([1.0 if endpoint == "P" else 2.0] * count)
        tokens.extend([11] * count)

    monkeypatch.setattr(bench, "generate", generate)
    result = bench.run_one("P", "D", tmp_path, "pd", [123], 2, 0, backend="nixl", tp=1)
    assert calls[0] == calls[1] == {"rlt_pd_ticket": result["ticket"]}
    assert result["source_group_pages"] == [1, 1]
    assert result["first_p_to_first_d_s"] == 1.0
