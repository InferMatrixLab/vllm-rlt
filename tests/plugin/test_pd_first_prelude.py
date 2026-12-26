"""Decode admission with real native scheduler metadata and simulated READ receipts."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.plugin._scheduler_helpers import complete, request
from tests.plugin.test_pd_decode_graphs import bind_dispatch
from tests.plugin.test_pd_nixl import acknowledge, config_for, export, prepare
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.pd_nixl import InklingNixlScheduler
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager


@pytest.fixture
def first_prelude(scheduler_config_factory):
    p_cfg, p_cache = config_for(scheduler_config_factory, "kv_producer", num_kv_blocks=128)
    cfg, cache = config_for(scheduler_config_factory, "kv_consumer", num_kv_blocks=128)
    cfg.model_config.enforce_eager = False
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_first_prelude_graph"] = True
    p = InklingNixlScheduler(p_cfg, p_cache, None, 4, 4)
    d = InklingNixlScheduler(cfg, cache, None, 4, 4)
    try:
        yield (p, d), cfg
    finally:
        d.shutdown()
        p.shutdown()


def activate(pair):
    p, d = pair
    active = prepare(pair)
    step = d.schedule()
    assert not step.spans and step.kv_connector_metadata.reqs_to_recv
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    for _ in range(d.layout.num_loops + 2):
        complete(d, d.schedule())
    assert active.num_output_tokens == 1
    tokens, info = export(pair, "new")
    late = request("late", prompt=tokens)
    late.kv_transfer_params = info
    d.add_request(late)
    return active, late


@pytest.mark.parametrize("length", [1, 3, 4, 5, 16, 17, 33])
def test_first_replay_installs_only_acknowledged_suffix(first_prelude, length):
    pair, _ = first_prelude
    p, d = pair
    req = prepare(pair, length)
    ctrl = d.schedule()
    assert not ctrl.spans and ctrl.kv_connector_metadata is not None
    assert not d.schedule().spans
    acknowledge(d, finished_recving={"dest"})
    acknowledge(p, finished_sending={"source"})
    plan = d.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert not plan.force_eager
    new = plan.scheduled_new_reqs[0]
    assert new.block_ids == d._kv_cache_manager.get_block_ids("dest")
    assert new.prefill_token_ids == list(req.prompt_token_ids)
    assert new.num_computed_tokens == length
    assert plan.spans[0].prefill and not plan.spans[0].sample
    for _ in range(d.layout.num_loops + 2):
        complete(d, plan, 73)
        plan = d.schedule()
    assert list(req.output_token_ids) == [73]
    assert plan.op is LoopOp.PRELUDE and not plan.spans[0].prefill


def test_first_replay_requires_matching_installation_and_history(first_prelude, monkeypatch):
    pair, cfg = first_prelude
    _, d = pair
    active, late = activate(pair)
    ctrl = d.schedule()
    assert not ctrl.spans
    assert ctrl.kv_connector_metadata.reqs_to_recv.keys() == {"late"}
    acknowledge(d, finished_recving={"late"})
    plan = d.schedule()
    assert {s.request_id for s in plan.spans} == {active.request_id, late.request_id}
    assert not plan.force_eager
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    mgr = LoopCudaGraphManager(cfg, CUDAGraphMode.FULL_DECODE_ONLY)

    for widths, size in (((1, 4), 4), ((1, 2, 4), 2)):
        mgr.full_decode_sizes = widths
        [(step, desc)] = bind_dispatch(mgr, plan)
        assert desc.cg_mode is CUDAGraphMode.FULL and desc.num_tokens == size
        assert {s.request_id for s in step.spans if s.prefill} == {"late"}
    allowed = d._can_replay_dispatch
    new = plan.scheduled_new_reqs[0]
    for change in (
        dict(num_computed_tokens=0),
        dict(num_computed_tokens=new.num_computed_tokens - 1),
        dict(prompt_token_ids=None),
        dict(block_ids=([],)),
        dict(block_ids=([77], [88])),
        dict(
            prompt_token_ids=[*new.prompt_token_ids, 92],
            prefill_token_ids=[*new.prefill_token_ids, 92],
        ),
        dict(
            prompt_token_ids=[*new.prompt_token_ids[:-1], 92],
            prefill_token_ids=[*new.prefill_token_ids[:-1], 92],
        ),
        dict(prefill_token_ids=new.prefill_token_ids[:-1]),
        dict(prefill_token_ids=[*new.prefill_token_ids[:-1], 91]),
        dict(req_id=active.request_id),
    ):
        trial = replace(plan, scheduled_new_reqs=[replace(new, **change)])
        assert not allowed(trial)
    for trial in (
        replace(plan, scheduled_new_reqs=[new, new]),
        replace(plan, scheduled_new_reqs=[]),
        replace(plan, preempted_req_ids={late.request_id}),
        replace(plan, finished_req_ids={late.request_id}),
        replace(plan, op=LoopOp.CORE),
        replace(plan, scheduled_spec_decode_tokens={"late": [17]}),
        replace(plan, kv_connector_metadata=ctrl.kv_connector_metadata),
    ):
        assert not allowed(trial)
    for change in (
        dict(chunk_id=1),
        dict(depth=1),
        dict(explicit_position=True),
        dict(sample=True),
    ):
        spans = tuple(replace(s, **change) if s.prefill else s for s in plan.spans)
        trial = replace(plan, spans=spans)
        assert not allowed(trial)
    # Existing decode rows sharing this Prelude cannot sample either.
    spans = tuple(replace(s, sample=True) if not s.prefill else s for s in plan.spans)
    assert not allowed(replace(plan, spans=spans))
    late.num_preemptions += 1
    assert not allowed(plan)
    late.num_preemptions -= 1
    late.kv_transfer_params["remote_num_tokens"] -= 1
    assert not allowed(plan)


@pytest.mark.parametrize(
    "role,flag", [("kv_consumer", True), ("kv_producer", True), ("kv_consumer", "true")]
)
def test_first_replay_requires_explicit_decode_graph(scheduler_config_factory, role, flag):
    cfg, cache = config_for(scheduler_config_factory, role)
    if role == "kv_producer":
        cfg.model_config.enforce_eager = False
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    cfg.kv_transfer_config.kv_connector_extra_config["rlt_first_prelude_graph"] = flag
    with pytest.raises(ValueError, match="rlt_first_prelude_graph"):
        InklingNixlScheduler(cfg, cache, None, 4, 4)
