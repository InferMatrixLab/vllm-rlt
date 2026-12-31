"""Ouro online routing, reference ownership and graph replay."""

from dataclasses import replace
from types import SimpleNamespace as NS
from typing import Any, cast

import pytest
import torch

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.models.ouro.packed import _OuroState
from vllm_rlt.models.ouro.sparse import OuroSparseReferencePool, validate_sparse_config
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

ONLINE = LoopRuntimeConfig(ouro_sparse_mode="online")


def _pool():
    return OuroSparseReferencePool(4, 3, 4, 128, 97, "cpu", ONLINE)


def _step(depth, names="AB", store=None, graphs=None):
    spans = tuple(LoopSpan(name, 8, 1, depth, last_core=depth == 3) for name in names)
    step = LoopExecution(LoopOp.CORE, spans, store if store is not None else {}, {}, graphs)
    step.ordered_spans = spans
    return step


def test_sparse_options():
    parse = LoopRuntimeConfig.from_additional_config
    defaults = parse(None)
    assert (defaults.ouro_sparse_mode, defaults.ouro_sparse_ratio) == ("off", 0.1)
    validate_sparse_config(None, defaults)
    assert parse({"rlt_ouro_sparse_mode": "online", "rlt_ouro_sparse_ratio": 1}) == replace(
        ONLINE, ouro_sparse_ratio=1.0
    )
    for bad in (True, "0.1", -0.1, 0, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rlt_ouro_sparse_ratio"):
            parse({"rlt_ouro_sparse_ratio": bad})
    with pytest.raises(ValueError, match="rlt_ouro_sparse_mode"):
        parse({"rlt_ouro_sparse_mode": "unknown"})


@pytest.mark.parametrize(
    "field,bad,reason",
    [
        ("enable_prefix_caching", True, "prefix_caching"),
        ("tensor_parallel_size", 2, "tensor_parallel_size"),
        ("dtype", torch.float16, "bfloat16"),
        ("cache_dtype", "fp8", "bfloat16"),
        ("total_ut_steps", 2, "total_ut_steps"),
        ("sliding_window", 64, "full causal"),
        ("backend", "FLASH_ATTN", "TRITON_ATTN"),
        ("kv_cache_layout", "LBHNC", "LBNHC"),
    ],
)
def test_incompatible(field, bad, reason):
    config = NS(
        cache_config=NS(enable_prefix_caching=False, cache_dtype="auto", kv_cache_layout="LBNHC"),
        model_config=NS(dtype=torch.bfloat16, hf_config=NS(total_ut_steps=4, sliding_window=None)),
        parallel_config=NS(tensor_parallel_size=1),
        attention_config=NS(backend="TRITON_ATTN"),
    )
    config.cache_config.get_resolved_kv_cache_layout = lambda: NS(
        name=config.cache_config.kv_cache_layout
    )
    validate_sparse_config(config, ONLINE)
    for group in (
        config.cache_config,
        config.model_config,
        config.parallel_config,
        config.model_config.hf_config,
        config.attention_config,
    ):
        if hasattr(group, field):
            setattr(group, field, bad)
    with pytest.raises(ValueError, match=reason):
        validate_sparse_config(config, ONLINE)


def test_slots_follow_tokens_across_batches_and_ring_wrap():
    pool = _pool()
    a, b, c = (_OuroState(None) for _ in range(3))
    assert pool.prepare(_step(1), [a, b], 4) == 1
    assert pool.ref_slots_gpu.tolist() == [0, 1, 4, 4]
    assert pool.prepare(_step(1, "C"), [c], 1) == 1
    for _ in range(12):
        assert pool.prepare(_step(2, "BCA"), [b, c, a], 4) == 2
        assert pool.ref_slots_gpu.tolist() == [1, 2, 0, 4]
        pool.finish(_step(2, "BCA").spans, [b, c, a], 2)
    assert pool.available == 1
    with pytest.raises(RuntimeError, match="ownership"):
        pool.prepare(_step(1), [_OuroState(None), _OuroState(None)], 2)
    assert pool.available == 1
    pool.finish(_step(3, "BCA").spans, [b, c, a], 2)
    pool.release(a)
    assert pool.available == 4 and a.sparse_slot is b.sparse_slot is c.sparse_slot is None


@pytest.mark.parametrize(
    "changes",
    [
        {"prefill": True},
        {"exit_threshold": 0.5},
        {"block_start": 8},
        {"propose_draft": True},
        {"token_count": 2},
        {"depth": 2},
    ],
)
def test_mixed_capture_and_missing_reference_fall_back(changes):
    pool = _pool()
    a, b = _OuroState(None), _OuroState(None)
    step = _step(1)
    step.ordered_spans = step.spans[:1] + (replace(step.spans[1], **changes),)
    assert pool.prepare(step, [a, b], 2) == 0 and pool.available == 4
    pool.prepare(_step(1, "A"), [a], 1)
    assert pool.prepare(_step(2), [a, b], 2) == 0
    pool.finish(_step(2).spans, [a, b], 0)
    assert pool.prepare(_step(3), [a, b], 2) == 0
    assert pool.available == 4


def test_warmup_stale_and_short_terminal():
    pool = _pool()
    a, b = _OuroState(None), _OuroState(None)
    for depth in (1, 2, 3):
        assert pool.prepare(_step(depth, graphs=NS(warming_up=True)), [a, b], 4)
        assert pool.ref_slots_gpu.tolist() == [4] * 4
        assert pool.available == 4
    pool.prepare(_step(1), [a, b], 2)
    dense = _OuroState(None)
    step = _step(0, "A", {"A": {2: dense, 7: a}})
    pool.prepare(step, None, 1)
    assert step.states_by_request["A"] == {2: dense} and a.sparse_slot is None
    pool.finish((replace(_step(2, "B").spans[0], last_core=True),), [b], 2)
    assert pool.available == 4


def test_packed_dense_replaces_restarted_and_continuing_references():
    from vllm_rlt.models.ouro.packed import OuroPackedDecode

    pool = _pool()
    a, b = _OuroState(None), _OuroState(None)
    pool.prepare(_step(1), [a, b], 2)
    step = _step(0, store={"A": {8: a}, "B": {8: b}})
    step.ordered_spans = (step.spans[0], replace(step.spans[1], depth=2))
    step.prepared_batch = cast(Any, NS(row_keys=[("A", 0), ("B", 1)]))
    packed: Any = NS(
        _owner=NS(sparse_pool=pool),
        _hidden_dtype=lambda: torch.bfloat16,
        _ensure_buffers=lambda *args, **kwargs: None,
        _slot_hidden=True,
        _slot_survival=True,
        _slot_exited=True,
        _max_num_reqs=4,
        _ring=NS(copy=lambda *args: (None, None)),
        _get_layers=lambda: ([], []),
        _execute=lambda *args: (torch.zeros(2, 1), None, None),
    )
    OuroPackedDecode.run(packed, step, torch.arange(2), torch.arange(2))
    assert pool.available == 4 and a.sparse_slot is b.sparse_slot is None


def test_runner_reclaims_finished_preempted_and_discarded():
    from vllm_rlt.worker.model_runner import LoopModelRunner

    pool = _pool()
    states = [_OuroState(None) for _ in range(4)]
    pool.prepare(_step(1, "ABCD"), states, 4)
    runner = NS(
        _ouro_sparse=True,
        model=NS(rlt_release_state=pool.release),
        _loop_input_builder=NS(invalidate_replay_frame_if_needed=lambda _: None),
        _loop_states={k: {8: s} for k, s in zip("ABCD", states, strict=True)},
        _draft_states={},
    )
    output = LoopSchedulerOutput.make_empty()
    output.finished_req_ids = {"A"}
    output.preempted_req_ids = {"B"}
    output.discarded_states = {"C": (8, 9)}
    LoopModelRunner._update_loop_requests(cast(LoopModelRunner, runner), output)
    assert pool.available == 3 and states[3].sparse_slot == 3
    assert all(s.sparse_slot is None for s in states[:3])
    assert runner._loop_states["D"][8] is states[3]


@pytest.mark.parametrize("online", [False, True])
def test_model_dispatch_graph_key_and_terminal_cleanup(online, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.model_executor.models.llama import LlamaForCausalLM

    from vllm_rlt.models.ouro.model import LoopOuroForCausalLM

    variants = []

    def run(key, step, fn, stack, pos, **kwargs):
        variants.append(key)
        return fn(stack, pos), True

    graphs = NS(
        config=NS(lora_config=None),
        mode_for=lambda s: CUDAGraphMode.FULL,
        warming_up=False,
        run=run,
    )

    def init(model, **kwargs):
        torch.nn.Module.__init__(model)
        model.config = config.model_config.hf_config
        model.model = NS(
            layers=[], norm=lambda x, res: (x, None), embed_input_ids=lambda ids: ids[:, None]
        )

    def allocate(*args):
        assert online, "off must not allocate a reference pool"
        return _pool()

    config = NS(
        model_config=NS(hf_config=NS(total_ut_steps=4, hidden_size=1, rope_parameters={})),
        scheduler_config=NS(max_num_seqs=4),
        additional_config={"rlt_ouro_sparse_mode": "online" if online else "off"},
    )
    monkeypatch.setattr(LlamaForCausalLM, "__init__", init)
    monkeypatch.setattr(OuroSparseReferencePool, "for_model", allocate)
    model = LoopOuroForCausalLM(vllm_config=config)
    store: dict = {}
    for depth in range(4):
        token = loop_execution.set(_step(depth, store=store, graphs=graphs))
        try:
            model(torch.arange(2), torch.arange(2))
        finally:
            loop_execution.reset(token)
    assert not any(store.values())
    if online:
        assert variants == [(0, True), (1, False, 1), (2, False, 2), (3, False, 2)]
        assert model.sparse_pool.available == 4
    else:
        assert model.sparse_pool is None
        assert variants == [(0, True), (1, True), (2, True), (3, False)]


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_exactly_one_kv_update_before_attention(monkeypatch, depth):
    from vllm_rlt.models.ouro import model as ouro
    from vllm_rlt.ops import ouro_sparse_attention as op

    calls = []
    kv = torch.empty(3, 1, 64, 256, dtype=torch.bfloat16)
    attn = NS(
        num_heads=4, num_kv_heads=1, head_size=128, head_size_v=128, layer_name="pass", kv_cache=kv
    )
    meta = NS(block_table=None, seq_lens=None)
    monkeypatch.setattr(
        ouro, "get_forward_context", lambda: NS(attn_metadata={"pass": meta}, slot_mapping=None)
    )

    def update(k, v, name):
        assert k.shape == v.shape == (2, 1, 128) and name == "pass"
        calls.append("update")

    def attention(q, cache, *args, **kwargs):
        assert cache is kv
        calls.append("attention")
        return q

    monkeypatch.setattr(ouro, "unified_kv_cache_update", update)
    monkeypatch.setattr(
        op, "pass2_capture_attention" if depth == 1 else "sparse_paged_attention", attention
    )
    x = torch.randn(2, 512)
    layer = NS(
        _get_attention_for_depth=lambda d: attn,
        self_attn=NS(scaling=0.1),
        _project_qkv=lambda *args: (x, x[:, :128], x[:, :128], None),
        _apply_attention_output_and_mlp=lambda y, res: (y, res),
    )
    ouro._OuroDecoderLayer.forward_sparse(
        cast(ouro._OuroDecoderLayer, layer), None, x, None, depth, _pool(), 1
    )
    assert calls == ["update", "attention"]


def test_pool_rejects_invalid_or_aliased_live_slots():
    pool = _pool()
    for slots in ([-1], [pool.pad_slot], [1, 1]):
        with pytest.raises(ValueError, match="slot"):
            pool.stage_slots(slots, 4)
    state = _OuroState(None)
    with pytest.raises(RuntimeError, match="ownership"):
        pool.prepare(_step(1), [state, state], 2)
    with pytest.raises(ValueError, match="batch size"):
        pool.prepare(_step(1, "A"), [state], 0)
    assert pool.available == 4 and state.sparse_slot is None
    assert pool.ref_slots_gpu.tolist() == [pool.pad_slot] * 4


@pytest.mark.parametrize("failure", ["pop", "pack", "stage", "execute", "save"])
def test_failed_step_releases_popped_states(failure):
    from vllm_rlt.models.ouro.model import LoopOuroForCausalLM

    def fail(*args, **kwargs):
        raise RuntimeError(failure)

    model: Any = LoopOuroForCausalLM.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = NS(total_ut_steps=4)
    model.sparse_pool = pool = _pool()
    state = _OuroState(torch.zeros(1, 4))
    depth = 2 if failure in ("pop", "pack") else 1
    if depth == 2:
        pool.prepare(_step(1, "A"), [state], 1)
    if failure == "pack":
        model._pack_hidden_states = fail
    elif failure == "stage":
        pool.stage_slots = fail
    elif failure == "execute":
        model._execute_pass = fail
    elif failure == "save":
        # A malformed output fails splitting after a successful capture.
        model._execute_pass = lambda *a, **kw: ((torch.empty(0, 4), []), False, None)
    step = _step(depth, "AB" if failure == "pop" else "A", {"A": {8: state}})
    token = loop_execution.set(step)
    try:
        with pytest.raises(KeyError if failure == "pop" else RuntimeError):
            model(torch.arange(1), torch.arange(1))
        assert pool.available == 4 and state.sparse_slot is None
    finally:
        loop_execution.reset(token)
