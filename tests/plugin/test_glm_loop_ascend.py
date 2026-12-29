"""CPU contracts for the Ascend GLM adapter. No torch-npu or CUDA GLM imports."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.reference import glm54_ascend as toy
from vllm_rlt.config import AscendPrefillBucket
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution


def rope(positions, frequency, axes, dtype):
    if positions.dim() == 1:
        positions = positions.expand(3, -1)
    angle = positions[axes].T.float() * frequency
    return angle.cos().to(dtype), angle.sin().to(dtype)


class Native(torch.nn.Module):
    """Whole-forward reference independent of span storage and RLT slot resolution."""

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError("native intermediate")
        h = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        for i in self.attention_impls:
            i.position_rope = rope(positions, self.rope_frequency, self.rope_axes, h.dtype)
        p = positions[0] if positions.ndim == 2 else positions
        layout = self.loop_layout
        try:
            h = self._finish_region(*self._run_layers(p, h, None, 0, layout.start), len(p))
            begin = layout.start
            for gate in self.damp_gates:
                end = begin + layout.loop_layers
                region = self._run_layers(p, h.clone(), None, begin, end)
                h = gate(h, self._finish_region(*region, len(p)))
                begin = end
            out, res = self._run_layers(p, h, None, begin, self.end_layer)
            return self._finish_region(self.norm(out, res)[0], None, len(p))
        finally:
            for i in self.attention_impls:
                i.position_rope = None


class NativeState:
    def prepare_inputs_embeds(self, *args):
        return args

    def dummy_inputs_embeds(self, rows):
        return rows

    def prepare_attn(self, batch, mode, tables, mappings, groups, config, **kwargs):
        return {"mode": mode, **kwargs}


@pytest.fixture
def adapter(monkeypatch):
    import vllm_rlt.models.glm_loop as package

    modules = {
        "ascend_config": NS(
            get_ascend_config=lambda: NS(sparse_kv_offload_config=NS(enabled=False))
        ),
        "models.glm54.model": NS(Glm54Model=Native, Glm54ForCausalLM=Native),
        "models.glm54.loop": NS(interleaved_rope=rope),
        "models.glm54.multimodal": NS(Glm54ForConditionalGeneration=Native),
        "worker.v2.model_states.default": NS(AscendModelState=NativeState),
    }
    for name, stub in modules.items():
        monkeypatch.setitem(sys.modules, "vllm_ascend." + name, stub)
    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.nvidia.model", None)
    # Restore both the package attributes and module cache after each test.
    for name in ("npu_model", "npu_model_state"):
        path = package.__name__ + "." + name
        monkeypatch.setattr(package, name, None, raising=False)
        monkeypatch.setitem(sys.modules, path, None)
        sys.modules.pop(path)
    return importlib.import_module(package.__name__ + ".npu_model")


@pytest.mark.parametrize("device", ["npu", "cuda", None])
def test_platform_specific_lazy_registration(monkeypatch, device):
    import vllm.platforms
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.plugin import LOOP_MODELS, register, register_glm_models

    defaults = {arch: path for arch, (path, _) in LOOP_MODELS.items()}
    target = "npu_model" if device == "npu" else "model"
    glm = {
        f"GlmLoopFor{suffix}": f"vllm_rlt.models.glm_loop.{target}:LoopGlmFor{suffix}"
        for suffix in ("CausalLM", "ConditionalGeneration")
    }
    registry = Mock()
    monkeypatch.setattr(vllm.platforms.current_platform, "device_type", device)
    monkeypatch.setattr(ModelRegistry, "register_model", registry)
    register()
    assert registry.call_count == len(defaults)
    assert dict(call.args for call in registry.call_args_list) == defaults | glm

    # Worker startup must reclaim both names without disturbing other plugins.
    registry.reset_mock()
    register_glm_models()
    assert registry.call_count == len(glm)
    assert dict(call.args for call in registry.call_args_list) == glm
    assert {arch: path for arch, (path, _) in LOOP_MODELS.items()} == defaults


@pytest.mark.parametrize(("groups", "rows"), [(1, 1), (3, 7), (7, 5)])
def test_four_stage_parity_even_with_identical_prepared_batch(adapter, groups, rows):
    toy.compare(adapter, groups=groups, rows=rows)


def test_native_delegation_and_nested_model_state(adapter, monkeypatch):
    model = toy.build(adapter)
    model.vllm_config.model_config.enforce_eager = False
    ids, positions, embeds = torch.arange(3), torch.arange(3), torch.zeros((3, 4))
    with pytest.raises(ValueError, match="native intermediate"):
        model(ids, positions, object())
    native = Mock(return_value=object())
    monkeypatch.setattr(Native, "forward", native)
    assert model(None, positions, inputs_embeds=embeds) is native.return_value
    native.assert_called_once_with(None, positions, None, embeds)
    assert model._rlt is None
    lm = adapter.LoopGlmForCausalLM()
    lm.model = model
    outer = adapter.LoopGlmForConditionalGeneration()
    outer.language_model = lm
    outer.multimodal_config = NS(language_model_only=False)
    assert lm.model_cls is adapter.LoopGlmModel
    for wrapper in (lm, outer):
        assert wrapper.get_model_state_cls() is adapter.LoopGlmAscendModelState
        assert wrapper.rlt_loop_ops
        assert wrapper(ids, positions, extra=True) is native.return_value
    with pytest.raises(ValueError, match="language-model-only"):
        outer.validate_rlt_runtime()
    outer.multimodal_config.language_model_only = True
    with pytest.raises(ValueError, match="enforce-eager"):
        outer.validate_rlt_runtime()
    model.vllm_config.model_config.enforce_eager = True
    outer.validate_rlt_runtime()
    assert model._rlt is not None


@pytest.mark.parametrize(
    "field",
    [
        "parallel_config.data_parallel_size",
        "parallel_config.pipeline_parallel_size",
        "parallel_config.prefill_context_parallel_size",
        "parallel_config.decode_context_parallel_size",
        "parallel_config.enable_dbo",
        "parallel_config.use_ubatching",
        "parallel_config.enable_eplb",
        "attention_config.hisparse_config",
        "scheduler_config.disable_hybrid_kv_cache_manager",
        "cache_config.enable_prefix_caching",
        "speculative_config",
        "kv_transfer_config",
        "lora_config",
    ],
)
def test_closed_runtime_modes(adapter, field):
    model = toy.build(adapter)
    config = model.vllm_config
    parent, _, name = field.rpartition(".")
    setattr(getattr(config, parent) if parent else config, name, 2)
    with pytest.raises(ValueError):
        model.validate_rlt_runtime()
    assert model._rlt is None


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "width",
        "rows",
        "shared",
        "strides",
        "source",
        "gate",
        "pattern",
        "depth",
        "moe",
        "writer",
        "reader",
    ],
)
def test_invalid_geometry_and_buffer_contracts(adapter, case):
    model = toy.build(adapter)
    impls = model.attention_impls
    anchor = impls[2].topk_indices_buffer
    if case == "dtype":
        impls[2].topk_indices_buffer = anchor.long()
    elif case == "width":
        impls[2].topk_indices_buffer = anchor[:, :3]
    elif case == "rows":
        impls[2].topk_indices_buffer = anchor[:-1]
    elif case == "shared":
        impls[4].topk_indices_buffer = anchor
    elif case == "strides":
        impls[3].topk_indices_buffer = anchor.as_strided(anchor.shape, (1, 32))
    elif case == "source":
        impls[16]._cache_ref = impls[17]._cache_ref
    elif case == "gate":
        model.damp_gates.pop()
    elif case == "pattern":
        model.config.index_topk_pattern = "X" * len(model.attention_impls)
    elif case == "depth":
        model.config.loop_cycles = 3
    elif case == "writer":
        impls[2].use_index_cache = False
    elif case == "reader":
        impls[3].skip_topk = False
    elif case == "moe":
        model.compilation_config.static_all_moe_layers.reverse()
    with pytest.raises(ValueError):
        model.validate_rlt_runtime()


def test_anchor_device_and_expired_source(adapter):
    model = toy.build(adapter)
    model.device = torch.device("cpu")
    model.validate_rlt_runtime()

    model = toy.build(adapter)
    model.device = torch.device("cpu:1")
    with pytest.raises(ValueError, match="buffer at anchor 2"):
        model.validate_rlt_runtime()
    model.device = "cpu"
    model.attention_impls[model.loop_layout.first_loop_end]._cache_ref = lambda: None
    with pytest.raises(ValueError, match="window source for Core slot 2"):
        model.validate_rlt_runtime()


def test_fallback_layout_before_and_after_expansion(adapter, monkeypatch):
    from vllm_rlt.models.glm_loop.config import resolve_rlt_glm_loop_layout

    monkeypatch.setitem(sys.modules, "vllm.models.glm_loop.common.layout", None)
    config = toy.build(adapter, prelude=26, sharing=4, coda=24).config
    config.num_hidden_layers = 78
    layout = resolve_rlt_glm_loop_layout(config)
    assert (layout.physical_layers, layout.effective_layers) == (78, 106)
    assert config.num_hidden_layers == 78
    config.num_hidden_layers = 79
    with pytest.raises(ValueError, match="num_hidden_layers=78"):
        resolve_rlt_glm_loop_layout(config)

    config.loop_physical_num_hidden_layers = 78
    config.num_hidden_layers = 106
    assert resolve_rlt_glm_loop_layout(config) == layout
    config.num_hidden_layers = 107
    with pytest.raises(ValueError, match="num_hidden_layers=106"):
        resolve_rlt_glm_loop_layout(config)
    config.loop_physical_num_hidden_layers = 79
    with pytest.raises(ValueError, match="loop_physical_num_hidden_layers"):
        resolve_rlt_glm_loop_layout(config)


def chunk(model, store, key, offset, n, stop=2):
    ids = torch.arange(n) + offset
    span = LoopSpan(key, offset, n, 0)
    for op, depth in toy.STAGES[:stop]:
        toy.stage(model, op, (replace(span, depth=depth),), store, ids, ids)
    return replace(span, depth=1)


@pytest.mark.parametrize("rows", [127, 128, 129, 2047, 2048, 2049])
def test_reorder_poison_and_padding(adapter, rows):
    model = toy.build(adapter, capacity=rows + 3)
    store = {}
    a = chunk(model, store, "a", 17, rows - 1)
    b = chunk(model, store, "b", 5, 1)
    translation = NS(slots=object())
    ctx = NS(
        moe_layer_index=0,
        all_moe_layers=None,
        attn_metadata={"bank": NS(catlass_qsfa_translation=translation)},
    )
    for buf in model._rlt.buffers.values():
        buf.fill_(toy.POISON)
    positions = torch.tensor([5, *range(17, 17 + rows - 1), 0, 0, 0])
    toy.stage(model, LoopOp.CORE, (b, a), store, None, positions, context=ctx)
    assert translation.slots is None
    for anchor, buf in model._rlt.buffers.items():
        expected = positions[:rows, None].int() * 100 + model.columns + anchor
        assert torch.equal(buf[:rows], expected)
        assert torch.all(buf[rows:, 0] == 0) and torch.all(buf[rows:, 1:] == -1)
    toy.stage(model, LoopOp.CODA, (b, a), store, None, positions)
    assert store == {}


def test_interleaved_chunks_cancellation_preemption_and_reuse(adapter):
    from vllm_rlt.worker.model_runner import LoopModelRunner

    model, store = toy.build(adapter), {}
    a = chunk(model, store, "a", 0, 3)
    other = chunk(model, store, "a", 3, 1)
    chunk(model, store, "cancelled", 0, 1)
    chunk(model, store, "preempted", 0, 1)
    runner = NS(_loop_states=store, _draft_states={}, _loop_input_builder=Mock())
    LoopModelRunner._update_loop_requests(
        runner,
        NS(finished_req_ids={"cancelled"}, preempted_req_ids={"preempted"}, discarded_states={}),
    )
    assert set(store) == {"a"} and set(store["a"]) == {0, 3}
    fresh = chunk(model, store, "cancelled", 0, 2)
    for span in (other, fresh, a):
        p = torch.arange(span.token_start, span.token_end)
        toy.stage(model, LoopOp.CORE, (span,), store, None, p)
        for anchor, buf in model._rlt.buffers.items():
            assert torch.equal(buf[: len(p), 0], p * 100 + anchor)
        toy.stage(model, LoopOp.CODA, (span,), store, None, p)
    assert store == {}


def test_reject_wrong_producer_or_missing_anchor_before_consumer(adapter):
    model, store = toy.build(adapter), {}
    a = chunk(model, store, "a", 0, 2, stop=1)
    ids = torch.arange(2)
    with pytest.raises(ValueError, match="expected state"):
        toy.stage(model, LoopOp.CODA, (a,), store, None, ids)
    assert set(store) == {"a"}
    with pytest.raises(ValueError, match="uniform depth"):
        toy.stage(model, LoopOp.CORE, (a, replace(a, depth=0)), store, None, ids)
    with pytest.raises(ValueError, match="uniform depth"):
        toy.stage(model, LoopOp.CORE, (replace(a, depth=2),), store, None, ids)
    toy.stage(model, LoopOp.CORE, (replace(a, depth=0),), store, None, ids)
    with pytest.raises(ValueError, match="Duplicate"):
        toy.stage(model, LoopOp.CORE, (a, a), store, None, ids)
    missing = store["a"][0].topk.pop(2)
    with pytest.raises(KeyError, match="Top-K"):
        toy.stage(model, LoopOp.CORE, (a,), store, None, ids)
    assert len(model.ranges) == 2
    store["a"][0].topk[2] = missing[:1]
    with pytest.raises(ValueError, match="shape mismatch"):
        toy.stage(model, LoopOp.CORE, (a,), store, None, ids)


@pytest.mark.parametrize("which", range(4))
def test_stage_failure_cleans_rope_and_restores_moe_cursor(adapter, which):
    model, store = toy.build(adapter), {}
    p = torch.arange(3)
    span = chunk(model, store, "a", 0, 3, stop=which)
    ctx = NS(
        moe_layer_index=91,
        all_moe_layers=model.compilation_config.static_all_moe_layers,
        attn_metadata={},
    )
    op, d = toy.STAGES[which]
    model.fail_at = (0, 2, 16, 30)[which]
    with pytest.raises(RuntimeError, match="synthetic"):
        toy.stage(model, op, (replace(span, depth=d),), store, p, p, context=ctx)
    assert ctx.moe_layer_index == 91 and loop_execution.get() is None
    assert all(i.position_rope is None for i in model.attention_impls)
    assert not store


def test_mrv2_metadata_and_dummy_embeddings(adapter):
    state = adapter.LoopGlmAscendModelState()
    batch, tables, slots = NS(num_tokens_after_padding=6), (object(), object()), object()

    def metadata(tables=tables, slots=slots, **kw):
        return state.prepare_attn(batch, "eager", tables, slots, [], None, **kw)

    assert state.prepare_inputs_embeds({}, batch, 42) == ({}, batch, 42)
    assert metadata() is not metadata()
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prepared_batch = PreparedBatch((), NS(cg_mode="eager"), batch, (tables, slots))
    token = loop_execution.set(step)
    try:
        assert state.prepare_inputs_embeds({}, batch, 42) == ({}, batch, 42)
        first = metadata()
        step.op = LoopOp.CORE
        assert state.prepare_inputs_embeds({}, batch, 42) == 6
        state.attn_metadata = None
        assert metadata() is first and state.attn_metadata is first
        step.op = LoopOp.CODA
        assert state.prepare_inputs_embeds({}, batch, 42) == 6
        for kwargs in (
            dict(tables=(object(),)),
            dict(slots=object()),
            dict(for_capture=True),
            dict(model_specific_attn_metadata=object()),
            dict(ubatch_idx=1),
        ):
            prev = metadata()
            assert metadata(**kwargs) is not prev
            assert metadata() is not prev
    finally:
        loop_execution.reset(token)


def test_moe_cursor_uses_expanded_coda_prefixes_with_dense_gaps(adapter):
    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    # Layer 0, alternate Core slots and the first two Coda layers are dense.
    indices = [1, *range(26, 54, 2), *range(26, 54, 2), 84, 102]
    layers = [f"language_model.model.layers.{i}.mlp.experts" for i in indices]
    offsets = adapter._moe_offsets(model.loop_layout, layers)
    assert [offsets[i] for i in (0, 26, 54, 82, 84, 85)] == [0, 1, 15, 29, 29, 30]
    with pytest.raises(ValueError, match="MoE"):
        adapter._moe_offsets(model.loop_layout, [*layers[:-2], "model.layers.56.mlp"])


@pytest.fixture
def stage_graphs(adapter, monkeypatch):
    """Record the stage tensor programs with CPU FX in place of the ACL driver."""
    from contextlib import nullcontext

    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context

    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.worker import npu_graph as graph

    class SFA:
        pass

    class Indexer:
        pass

    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.sfa_v1", NS(AscendSFABackend=SFA))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.indexer", NS(AscendSFAIndexerBackend=Indexer)
    )
    model = toy.build(adapter, capacity=257)
    config = model.vllm_config
    config.model_config.max_model_len = 4096
    config.model_config.enforce_eager = False
    config.model_config.enable_sleep_mode = False
    config.model_config.dtype = torch.float32
    config.parallel_config.tensor_parallel_size = 1
    config.scheduler_config.max_num_seqs = 4
    config.compilation_config = NS(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=[1, 4],
        max_decode_cudagraph_capture_tokens=4,
        max_cudagraph_capture_size=4,
    )
    state = adapter.LoopGlmAscendModelState()
    state.prepare_dummy_inputs = lambda n, t: {"positions": torch.zeros(3, t, dtype=torch.long)}
    runner = NS(
        device="cpu",
        model_config=config.model_config,
        parallel_config=config.parallel_config,
        uses_inputs_embeds=False,
        pcp_manager=None,
        dcp_size=1,
        dp_size=1,
        ubatch_runner=None,
        get_model=lambda: NS(language_model=NS(model=model)),
        model_state=state,
        input_buffers=None,
        attn_groups=[[NS(backend=SFA)], [NS(backend=Indexer)]],
        kv_cache_config=None,
        prepare_dummy_attn=lambda batch: ((), None),
    )

    def dummy(*, num_tokens, num_reqs, max_query_len, **kwargs):
        import numpy as np

        ids = torch.zeros(num_tokens, dtype=torch.long)
        return NS(
            input_ids=ids,
            positions=ids.clone(),
            is_padding=ids.bool(),
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens,
            num_scheduled_tokens=np.zeros(num_reqs, dtype=np.int32),
            num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            query_start_loc_np=np.zeros(num_reqs + 1, dtype=np.int32),
            query_start_loc=torch.zeros(num_reqs + 1, dtype=torch.int32),
            logits_indices=torch.zeros(num_reqs, dtype=torch.int32),
            seq_lens_np=np.zeros(num_reqs, dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.zeros(num_reqs, dtype=torch.int32),
            seq_lens=torch.zeros(num_reqs, dtype=torch.int32),
            max_query_len=max_query_len,
            has_prefill=False,
            prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
            is_prefilling_np=np.zeros(num_reqs, dtype=bool),
        )

    def context(metadata, *args, **kwargs):
        return override_forward_context(
            NS(
                attn_metadata=metadata,
                all_moe_layers=None,
                moe_layer_index=0,
                cudagraph_runtime_mode=kwargs["cudagraph_runtime_mode"],
            )
        )

    npu = Mock()
    npu.graph.return_value = nullcontext()
    monkeypatch.setattr(graph, "_torch_npu", lambda: npu)
    monkeypatch.setattr(graph, "AscendInputBatch", NS(make_dummy=dummy))
    monkeypatch.setattr(graph, "build_slot_mappings_by_layer", lambda *args: {})
    monkeypatch.setattr(graph, "_EXTRA_CTX", NS(capturing=False))
    monkeypatch.setattr(graph, "communicator_switch", nullcontext)
    monkeypatch.setattr(graph, "graph_capture", nullcontext)
    monkeypatch.setattr(graph, "set_current_vllm_config", nullcontext)
    monkeypatch.setattr(graph, "set_forward_context", context)
    monkeypatch.setattr(graph, "UpdatableGraph", Mock)
    monkeypatch.setattr(graph, "ContextSource", lambda metadata: metadata)
    manager = graph.LoopAscendGraphManager(config, config.compilation_config.cudagraph_mode, Mock())
    capture = manager._capture_graph

    def record(forward, *args, **kwargs):
        def trace():
            nonlocal program
            if not graph._EXTRA_CTX.capturing:
                return forward()
            program = make_fx(forward)()
            return program()

        program = None
        acl, output = capture(trace, *args, **kwargs)
        acl.replay.side_effect = lambda: output.copy_(program())
        return acl, output

    monkeypatch.setattr(manager, "_capture_graph", record)
    runner._loop_cudagraph_manager = manager
    return model, runner, manager, LoopLayout(2, True, True, False)


@pytest.mark.parametrize("embeds", [False, True])
def test_graph_stage_replay_with_rebatch_and_poison(stage_graphs, embeds):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout = stage_graphs
    runner.uses_inputs_embeds = embeds
    manager.warmup(runner, layout)
    assert len(manager.stage_graphs) == 8
    before = manager.stage_replay_stats()
    assert len(manager.capture_inventory(layout)) == 2
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata={}, all_moe_layers=None, moe_layer_index=0)
    # Change positions, padded width and IDs. One prefill must bypass every graph.
    for start, live, padded, prefill in [
        (1, 1, 1, False),
        (12, 3, 4, False),
        (15, 1, 1, True),
        (20, 1, 1, False),
    ]:
        ids = torch.arange(start, start + padded)
        positions = torch.stack([ids + 1, ids + 2, ids + 3])
        store = {}
        prepared = PreparedBatch((), NS(), NS())
        with override_forward_context(ctx):
            expected = model(ids, positions)
            model.ranges.clear()
            for op, depth in toy.STAGES:
                spans = tuple(
                    LoopSpan(str(i), start, 1, depth, prefill=prefill) for i in range(live)
                )
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                step.prepared_batch = prepared
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=live, has_prefill=prefill),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, live, live),
                    spans,
                )
                assert desc.num_tokens == padded
                assert (desc.cg_mode is CUDAGraphMode.FULL) == (not prefill)
                token = loop_execution.set(step)
                try:
                    out = (
                        model(None, positions, inputs_embeds=model.embed_input_ids(ids))
                        if embeds
                        else model(ids, positions)
                    )
                finally:
                    loop_execution.reset(token)
                if op is LoopOp.PRELUDE and not prefill:
                    prepared.unpack_state()
                    out.fill_(toy.POISON)
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
                    if not prefill:
                        out.fill_(toy.POISON)
                if op is LoopOp.CORE and depth == 1:
                    for anchor, buf in model._rlt.buffers.items():
                        wanted = positions[0, :live, None].int() * 100 + model.columns + anchor
                        torch.testing.assert_close(buf[:live], wanted)
                        assert (buf[live:padded, 1:] == -1).all()
            assert not store and prepared.packed_state is None
            assert len(model.ranges) == (4 if prefill else 0)
            torch.testing.assert_close(out[:live], expected[:live], rtol=0, atol=0)
    assert all(row["replays"] == 0 for row in before)
    stats = manager.stage_replay_stats()
    assert len(stats) == len(before) == 8
    for row in stats:
        counts = row["replays"], row["live_rows"], row["padding_rows"]
        assert counts == ((2, 2, 0) if row["size"] == 1 else (1, 3, 1))
    assert {row["depth"] for row in stats if row["op"] == "core"} == {0, 1}


def test_sleep_mode_rejected_before_stage_capture(stage_graphs):
    model, runner, manager, layout = stage_graphs
    runner.model_config.enable_sleep_mode = True
    assert not runner.model_state.supports_graph_padding(runner)
    with pytest.raises(ValueError, match="sleep mode"):
        manager.warmup(runner, layout)
    assert not model.ranges and manager.graph_pool is None


def test_stage_profile_disposal_and_partial_capture(monkeypatch, stage_graphs):
    from contextlib import nullcontext

    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    switch = Mock(side_effect=nullcontext)
    monkeypatch.setattr(npu_graph, "communicator_switch", switch)
    manager.warmup(runner, layout, profile_only=True)
    switch.assert_called_once_with()  # One scope covers all stages and sizes.
    assert manager.stage_graphs and not manager.capture_inventory(layout)
    manager.discard_profile_captures()
    assert not manager.stage_graphs and manager.graph_pool is None
    assert manager.stage_replay_stats() == []
    model.fail_at = model.loop_layout.first_loop_end
    with pytest.raises(RuntimeError, match="synthetic layer failure"):
        manager.warmup(runner, layout)
    assert not manager.stage_graphs and not manager.warming_up and not manager.warmed_up
    assert manager.get_padded_num_reqs(1) is None


@pytest.mark.parametrize("peer", [None, (), ("different plan",)])
def test_stage_tp_rejects_inconsistent_plan_before_capture(monkeypatch, stage_graphs, peer):
    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    runner.parallel_config.tensor_parallel_size = 8
    monkeypatch.setattr(npu_graph, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, local, *, group):
        assert group == "tp" and len(peers) == 8
        peers[:] = [local] * 7 + [peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    message = r"ranks \[7\]" if peer is None else "Inconsistent"
    with pytest.raises(RuntimeError, match=message):
        manager.warmup(runner, layout)
    assert not model.ranges and manager.graph_pool is None


@pytest.mark.parametrize("failure", ["admission", "allocation", "capture"])
def test_stage_tp_failure_casts_one_vote_and_never_publishes(monkeypatch, stage_graphs, failure):
    from vllm_rlt.worker import npu_graph

    model, runner, manager, layout = stage_graphs
    runner.parallel_config.tensor_parallel_size = 8
    runner.parallel_config.distributed_executor_backend = "mp"
    monkeypatch.setattr(npu_graph, "get_tp_group", lambda: NS(cpu_group="tp"))
    votes = []

    def gather(peers, local, *, group):
        assert group == "tp"
        votes.append(local)
        peers[:] = [local] * len(peers)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if failure == "admission":
        runner.attn_groups.append([NS(backend=object)])
        with pytest.raises(ValueError, match="SFA"):
            manager.warmup(runner, layout)
    elif failure == "allocation":
        npu_graph._torch_npu().graph_pool_handle.side_effect = RuntimeError("pool exhausted")
        with pytest.raises(RuntimeError, match="pool exhausted"):
            manager.warmup(runner, layout)
    else:
        model.fail_at = model.loop_layout.first_loop_end
        with pytest.raises(SystemExit, match="synthetic layer failure") as error:
            manager.warmup(runner, layout)
        assert isinstance(error.value.__cause__, RuntimeError)
    assert len(votes) == 1
    assert (votes[0] is not None) == (failure == "capture")
    assert not manager.stage_graphs and manager.graph_pool is None
    assert not manager.warming_up and not manager.warmed_up
    assert not manager.capture_inventory(layout)


def test_stage_tp_admission_and_shared_buckets(monkeypatch, stage_graphs):
    from vllm_rlt.worker import npu_graph, parallel_graph
    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout = stage_graphs
    config = runner.vllm_config = model.vllm_config
    config.kv_transfer_config = config.lora_config = config.speculative_config = None
    config.additional_config = {}
    parallel = runner.parallel_config
    parallel.tensor_parallel_size = parallel.world_size = 8
    parallel.distributed_executor_backend = "mp"
    parallel.enable_expert_parallel = True
    runner.model = model
    runner.fast_prefill = runner.speculator = None
    runner._decode_pipeline = False
    runner._loop_input_builder = LoopInputBuilder()
    runner._supports_input_layout = lambda spans: runner._loop_input_builder.supports_layout(
        runner, spans
    )
    parallel.data_parallel_size = 2
    assert runner.model_state.supports_graph_padding(runner)
    assert not parallel_graph._supports_tp_graphs(runner)
    parallel.data_parallel_size = 1
    assert parallel_graph._supports_tp_graphs(runner)

    for module in (npu_graph, parallel_graph):
        monkeypatch.setattr(module, "get_tp_group", lambda: NS(cpu_group="tp"))

    def agree(peers, local, *, group):
        assert group == "tp" and len(peers) == 8
        peers[:] = [local] * len(peers)

    monkeypatch.setattr(torch.distributed, "all_gather_object", agree)
    manager.warmup(runner, layout)
    assert manager.full_decode_sizes == (1, 4)

    # A peer missing Core 1 cannot contribute a complete bucket of size 4.
    key = (LoopOp.CORE, 1, 4)
    entry = manager.stage_graphs.pop(key)
    peer = (manager.mode, manager.capture_inventory(layout))
    manager.stage_graphs[key] = entry

    def gather(peers, local, *, group):
        agree(peers, local, group=group)
        peers[-1] = peer

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert manager.full_decode_sizes == (1,)
    peer = None
    assert not parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert not manager.full_decode_sizes
    assert not manager.sizes
    assert manager.get_padded_num_reqs(1) is None


@pytest.mark.parametrize("restart", [False, True])
def test_release_before_reuse_or_new_prelude(adapter, restart):
    """Do not strand a retained Prelude when the next step changes ownership."""
    from vllm_rlt.models.glm_loop.state import prepared_for_stage

    model = toy.build(adapter)
    store = {}
    spans = (LoopSpan("first", 0, 1, 0), LoopSpan("second", 0, 1, 0))
    batch = PreparedBatch((), NS(), NS())
    pos = torch.arange(2)
    first = toy.stage(model, LoopOp.PRELUDE, spans, store, pos, pos, prepared=batch)
    assert not store and batch.packed_state is not None
    batch.keep_model_state = restart
    if restart:
        step = LoopExecution(LoopOp.PRELUDE, spans, store, {})
        step.prepared_batch = batch
        assert prepared_for_stage(step) is batch
        assert batch.packed_state is None
        assert torch.equal(store["second"][0].hidden, first[1:2])
        assert store["first"][0].source_stage == ("prelude", 0)
    else:
        toy.stage(model, LoopOp.CORE, spans, store, None, pos, prepared=batch)
        assert batch.packed_state is None
        for req in ("first", "second"):
            assert store[req][0].source_stage == ("core", 0)
            assert len(store[req][0].topk) == 7


def test_shared_glm_plan_and_variable_graph_depth(adapter, monkeypatch):
    from vllm_rlt.models.glm_loop import config
    from vllm_rlt.worker.graph_utils import graph_stages

    calls = Mock(wraps=config._find_anchor)
    monkeypatch.setattr(config, "_find_anchor", calls)
    model = toy.build(adapter, prelude=26, sharing=4, coda=24)
    model.validate_rlt_runtime()
    model.validate_rlt_runtime()
    assert calls.call_count == 1
    writers = (26, 30, 34, 38, 42, 46, 50)
    assert model._rlt.topk.cycle0_anchors == writers
    assert model._rlt.topk.cycle0_slot_anchors == tuple(a for a in writers for _ in range(4))
    layout = NS(has_prelude=True, has_coda=True, num_loops=2)
    assert graph_stages(layout) == (
        (LoopOp.PRELUDE, 0),
        (LoopOp.CORE, 0),
        (LoopOp.CORE, 1),
        (LoopOp.CODA, 0),
    )
    assert graph_stages(layout, 1) == ((LoopOp.PRELUDE, 0), (LoopOp.CORE, 0), (LoopOp.CODA, 0))


@pytest.fixture
def prefill_graphs(stage_graphs, monkeypatch):
    from vllm.forward_context import get_forward_context

    model, runner, manager, layout = stage_graphs
    model.vllm_config.additional_config = {"rlt_ascend_prefill_tokens": 128}
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.attention_v1",
        NS(AscendAttentionState=NS(PrefillNoCache="fresh", ChunkedPrefill="mixed")),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.rotary_embedding", NS(update_cos_sin=Mock()))
    sfa = NS(
        num_actual_tokens=128,
        num_decode_tokens=0,
        block_table=torch.zeros(1, 1),
        slot_mapping=torch.arange(128),
    )
    metadata = {"sfa": sfa, "alias": sfa}

    def prepare(batch, *args, **kwargs):
        if batch.max_query_len > 1:
            assert batch.attn_state == "fresh" and batch.is_prefilling_np.tolist() == [True]
            assert batch.has_prefill and not batch.decode_graph_eligible
            assert batch.prefill_len_np.tolist() == [batch.max_query_len]
            assert not batch.is_padding.any()
            assert batch.num_reqs == 1
            torch.testing.assert_close(batch.positions, torch.arange(batch.max_query_len))
            sfa.num_actual_tokens = batch.max_query_len
            runner.model_state.attn_metadata = metadata
        else:
            runner.model_state.attn_metadata = {}
        return runner.model_state.attn_metadata

    # Make the CPU recording consume a mutable KV page index, not just token IDs.
    native_embed = model.embed_input_ids

    def embed(ids):
        item = get_forward_context().attn_metadata.get("sfa")
        hidden = native_embed(ids)
        return hidden if item is None else hidden + item.block_table[0, 0]

    monkeypatch.setattr(model, "embed_input_ids", embed)
    monkeypatch.setattr(runner.model_state, "prepare_attn", prepare)
    return model, runner, manager, layout, metadata


def test_exact_prefill_static_replay_and_page_rebinding(prefill_graphs):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, metadata = prefill_graphs
    manager.warmup(runner, layout)
    assert (
        manager.prefill_buckets == (AscendPrefillBucket(128),) and len(manager.prefill_graphs) == 4
    )
    assert len(manager.stage_graphs) == 8
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for page, length in enumerate((128, 127, 129, 128)):
        ids = torch.arange(length) + page
        positions = torch.arange(length).expand(3, -1)
        metadata["sfa"].block_table.fill_(page)
        metadata["sfa"].num_actual_tokens = length
        store = {}
        prepared = PreparedBatch((), NS(), NS())
        with override_forward_context(ctx):
            expected = model(ids, positions)
            model.ranges.clear()
            for op, depth in toy.STAGES:
                spans = (LoopSpan(str(page), 0, length, depth, prefill=True),)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                step.prepared_batch = prepared
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=length, has_prefill=True),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, length, 1),
                    spans,
                )
                assert (desc.cg_mode is CUDAGraphMode.FULL) == (length == 128)
                if length == 128:
                    assert (desc.num_reqs, desc.uniform_token_count, desc.num_tokens) == (
                        1,
                        128,
                        128,
                    )
                tok = loop_execution.set(step)
                try:
                    out = model(ids, positions)
                finally:
                    loop_execution.reset(tok)
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            assert len(model.ranges) == (0 if length == 128 else 4)
            assert not store
    assert {e.replays for e in manager.prefill_graphs.values()} == {2}
    assert not any(e.replays for e in manager.stage_graphs.values())
    metadata["sfa"].block_table = metadata["sfa"].block_table.clone()
    with pytest.raises(RuntimeError, match="block_table"):
        manager.replay_stage(
            LoopOp.PRELUDE,
            0,
            positions,
            ids,
            metadata,
            live_rows=128,
            bucket=AscendPrefillBucket(128),
        )


@pytest.mark.parametrize("peer_has_prefill", [False, True])
def test_prefill_inventory_does_not_alias_decode(prefill_graphs, monkeypatch, peer_has_prefill):
    from vllm.config import CUDAGraphMode

    from vllm_rlt.worker import parallel_graph

    model, runner, manager, layout, metadata = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_prefill_tokens"] = 4
    metadata["sfa"].num_actual_tokens = 4
    manager.warmup(runner, layout)
    local = (manager.mode, manager.capture_inventory(layout))
    assert ("prefill", AscendPrefillBucket(4)) in local[1] and (CUDAGraphMode.FULL, 4) in local[1]
    peer = {
        key: value for key, value in local[1].items() if (key[0] == "prefill") == peer_has_prefill
    }
    runner.parallel_config.tensor_parallel_size = 8
    monkeypatch.setattr(parallel_graph, "_tp_graph_ineligibility_reason", lambda _: None)
    monkeypatch.setattr(parallel_graph, "get_tp_group", lambda: NS(cpu_group="tp"))

    def gather(peers, plan, *, group):
        peers[:] = [plan] * 7 + [(manager.mode, peer)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert parallel_graph.coordinate_tp_graphs(runner, manager, layout)

    assert manager.prefill_buckets == ((AscendPrefillBucket(4),) if peer_has_prefill else ())
    assert manager.full_decode_sizes == (() if peer_has_prefill else (1, 4))
    assert manager.sizes == frozenset(manager.full_decode_sizes)
    peer.clear()
    assert not parallel_graph.coordinate_tp_graphs(runner, manager, layout)
    assert not manager.prefill_buckets and not manager.sizes
    manager.discard_profile_captures()
    assert not manager.prefill_graphs


def test_prefill_rejects_cached_and_unconfigured_layouts():
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    from vllm_rlt.worker.ascend_prefill import PrefillPlan

    plan = PrefillPlan((AscendPrefillBucket(128),))
    graphs = NS(
        mode=CUDAGraphMode.FULL_DECODE_ONLY,
        select_prefill_bucket=lambda spans: plan.resolve(spans, ())[0],
    )
    runner = NS(
        dp_size=1, parallel_config=NS(tensor_parallel_size=8), _loop_cudagraph_manager=graphs
    )
    for spans in (
        (LoopSpan("a", 128, 128, 0, prefill=True),),
        (LoopSpan("a", 0, 64, 0, prefill=True), LoopSpan("b", 0, 64, 0, prefill=True)),
        (LoopSpan("a", 0, 127, 0, prefill=True), LoopSpan("b", 75, 1, 0)),
    ):
        step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 128, len(spans))
        assert (
            builder._pad_graph_inputs(
                runner, step, NS(num_tokens=128, has_prefill=True), desc, spans
            )
            is desc
        )
        assert step.cudagraph_mode_override is CUDAGraphMode.NONE


def test_prefill_capacity_selection_and_live_state(prefill_graphs):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, metadata = prefill_graphs
    config = model.vllm_config
    runner.block_tables = NS(block_sizes=[128, 128])
    config.additional_config = {"rlt_ascend_prefill_buckets": [128, 64, 64, 256]}
    manager.warmup(runner, layout)
    assert tuple(b.tokens for b in manager.prefill_buckets) == (64, 128, 256)

    def capacity(n):
        selected = manager.select_prefill_bucket((LoopSpan("q", 0, n, 0, prefill=True),))
        return selected.tokens if selected else None

    assert [capacity(n) for n in (1, 25, 64, 65, 127, 128, 129, 255, 256, 257)] == [
        None,
        64,
        64,
        128,
        128,
        128,
        256,
        256,
        256,
        None,
    ]
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    ctx = NS(attn_metadata=metadata, all_moe_layers=None, moe_layer_index=0)
    for page, (n, cap) in enumerate(
        ((25, 64), (65, 128), (128, 128), (129, 256), (256, 256), (25, 64))
    ):
        pos = torch.arange(cap).expand(3, -1)
        ids = torch.arange(cap) + page
        metadata["sfa"].block_table.fill_(page)
        metadata["sfa"].num_actual_tokens = cap
        store = {}
        with override_forward_context(ctx):
            expected = model(ids[:n], pos[:, :n])
            for op, depth in toy.STAGES:
                spans = (LoopSpan("q", 0, n, depth, prefill=True),)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=n, has_prefill=True),
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, n, 1),
                    spans,
                )
                assert (desc.cg_mode, desc.num_tokens, desc.num_reqs, desc.max_query_len) == (
                    CUDAGraphMode.FULL,
                    cap,
                    1,
                    cap,
                )
                assert step.prefill_bucket == AscendPrefillBucket(cap)
                tok = loop_execution.set(step)
                try:
                    out = model(ids, pos)
                finally:
                    loop_execution.reset(tok)
                if op is not LoopOp.CODA:
                    assert store["q"][0].hidden.shape[0] == n
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
            assert not store
    assert {e.replays for e in manager.prefill_graphs.values()} == {2}
    assert all(row["replays"] == 2 for row in manager.stage_replay_stats(prefill=True))
    manager.prefill_page_sizes = (64, 128)
    manager.prefill_buckets = (AscendPrefillBucket(128),)
    assert capacity(64) is None  # Cannot touch a new page.
    manager.discard_profile_captures()
    assert capacity(127) is None


@pytest.mark.parametrize("decodes", [0, 1, 4])
def test_fixed_width_prefill_preserves_offsets_and_refreshes_histories(adapter, decodes):
    import numpy as np

    state = adapter.LoopGlmAscendModelState()
    widths = np.array([1] * decodes + [128] * 4, dtype=np.int32)
    bucket = AscendPrefillBucket(512 + decodes, 4 + decodes, decodes, 128)
    query = torch.tensor([0, *widths.cumsum()], dtype=torch.int32)
    lengths = torch.from_numpy(widths.copy())
    batch = NS(
        num_scheduled_tokens=widths,
        num_reqs_after_padding=bucket.requests,
        num_tokens=bucket.tokens,
        num_tokens_after_padding=bucket.tokens,
        max_query_len=128,
        query_start_loc=query,
        seq_lens=lengths,
    )
    slots = torch.zeros(2, bucket.tokens, dtype=torch.int64)
    captured = state._prefill_view(batch, slots)
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prefill_bucket = bucket
    token = loop_execution.set(step)
    try:
        for history in (511, 7, 43):
            lengths[:decodes].fill_(history + 1)
            current = state._prefill_view(batch, slots)
            assert current.query_start_loc.data_ptr() == captured.query_start_loc.data_ptr()
            assert current.seq_lens.data_ptr() == captured.seq_lens.data_ptr()
            assert torch.equal(captured.seq_lens, lengths)
            assert torch.equal(captured.query_start_loc, query)
    finally:
        loop_execution.reset(token)


@pytest.mark.parametrize("limit", [128, 256])
def test_prompt_capacity_keeps_native_rows_and_capture_pointers(adapter, limit):
    import numpy as np
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    state = adapter.LoopGlmAscendModelState()
    bucket = AscendPrefillBucket(1024, 8, 0, limit, pad_rows=True)

    def batch(lengths):
        n = len(lengths)
        padded = np.zeros(8, dtype=np.int32)
        padded[:n] = lengths
        ends = torch.tensor([0, *padded.cumsum()], dtype=torch.int32)
        return NS(
            num_reqs=n,
            num_reqs_after_padding=8,
            num_tokens=sum(lengths),
            num_tokens_after_padding=1024,
            max_query_len=limit,
            num_scheduled_tokens=padded[:n],
            seq_lens_cpu_upper_bound=torch.from_numpy(padded),
            seq_lens=torch.from_numpy(padded.copy()),
            seq_lens_np=padded,
            query_start_loc_np=ends.numpy(),
            query_start_loc=ends,
            prefill_len_np=padded[:n],
            is_prefilling_np=np.ones(n, dtype=bool),
            logits_indices=ends[1 : n + 1] - 1,
        )

    slots = torch.zeros(2, 1024, dtype=torch.int32)
    captured = state._prefill_view(batch([128] * 8), slots)
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prefill_bucket = bucket
    token = loop_execution.set(step)
    try:
        for n in (5, 8, 6, 7, 5):
            lengths = [128] * n
            if limit == 256 and n < 8:
                lengths[-1] += 7
            live = batch(lengths)
            slots.fill_(43)
            view = state._prefill_view(live, slots)
            assert view.seq_lens.data_ptr() == captured.seq_lens.data_ptr()
            assert view.query_start_loc.data_ptr() == captured.query_start_loc.data_ptr()
            assert view.query_start_loc.diff().tolist() == view.seq_lens.tolist()
            assert view.query_start_loc.tolist() == view.query_start_loc_np.tolist()
            assert view.seq_lens.tolist() == view.seq_lens_cpu_upper_bound.tolist()
            assert view.seq_lens[:n].tolist() == lengths
            assert view.query_start_loc[-1].item() == 1024
            assert view.is_prefilling_np.tolist() == [True] * 8
            assert live.num_reqs == n and live.num_scheduled_tokens.tolist() == lengths
            assert live.logits_indices.tolist() == (np.cumsum(lengths) - 1).tolist()
            assert live.seq_lens[n:].count_nonzero() == 0
            assert live.query_start_loc[n:].tolist() == [sum(lengths)] * (9 - n)
            assert torch.all(slots[:, : sum(lengths)] == 43)
            assert torch.all(slots[:, sum(lengths) :] == PAD_SLOT_ID)
    finally:
        loop_execution.reset(token)


def test_padded_prefill_separates_sampling_and_cache_from_attention(adapter):
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    state = adapter.LoopGlmAscendModelState()

    def check(n, capacity):
        offsets = torch.tensor([0, n], dtype=torch.int32)
        slots = torch.arange(capacity).expand(3, -1).clone()
        batch = NS(
            num_tokens=n,
            num_reqs_after_padding=1,
            num_tokens_after_padding=capacity,
            query_start_loc=offsets,
            query_start_loc_np=offsets.numpy(),
            seq_lens=offsets[1:],
            seq_lens_np=offsets[1:].numpy(),
            seq_lens_cpu_upper_bound=offsets[1:],
            num_scheduled_tokens=offsets[1:].numpy(),
            prefill_len_np=offsets[1:].numpy(),
            max_query_len=capacity,
            logits_indices=offsets[1:] - 1,
        )
        view = state._prefill_view(batch, slots)
        assert view.query_start_loc.tolist() == [0, capacity]
        assert view.seq_lens.tolist() == [capacity]
        assert view.num_tokens == view.max_query_len == capacity
        assert batch.query_start_loc.tolist() == [0, n] and batch.seq_lens.item() == n
        assert batch.logits_indices.item() == n - 1 and batch.num_tokens == n
        assert torch.all(slots[:, :n] == torch.arange(n))
        assert torch.all(slots[:, n:] == PAD_SLOT_ID)
        return view.query_start_loc

    first = check(128, 128)
    assert check(25, 128).data_ptr() == first.data_ptr()
    assert check(129, 256).data_ptr() != first.data_ptr()


@pytest.mark.parametrize("buckets", [[], [128, True], [0], [1], [2.0], 128, "128"])
def test_invalid_prefill_buckets(buckets):
    from vllm_rlt.config import LoopRuntimeConfig

    with pytest.raises(ValueError, match="prefill_buckets"):
        LoopRuntimeConfig.from_additional_config({"rlt_ascend_prefill_buckets": buckets})


def test_incompatible_prefill_settings(prefill_graphs):
    model, runner, manager, layout, _ = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_prefill_buckets"] = [256]
    with pytest.raises(ValueError, match="either"):
        manager.warmup(runner, layout)
    del model.vllm_config.additional_config["rlt_ascend_prefill_tokens"]
    model.vllm_config.additional_config["rlt_ascend_prefill_buckets"] = [258]
    with pytest.raises(ValueError, match="limit"):
        manager.warmup(runner, layout)


def test_ragged_prefill_and_mixed_replay_across_rebinding(stage_graphs, monkeypatch):
    """Use FX graphs that consume the physical row offsets, decode lengths and KV pages."""
    import numpy as np
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, override_forward_context
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout = stage_graphs
    config = model.vllm_config
    config.scheduler_config.enable_chunked_prefill = True
    config.additional_config = {
        "rlt_ascend_prefill_layouts": [[16, 3, d] for d in range(3)],
        "rlt_ascend_prefill_row_padding": True,
    }
    runner.block_tables = NS(block_sizes=[8, 16])
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.attention.attention_v1",
        NS(AscendAttentionState=NS(PrefillNoCache="fresh", ChunkedPrefill="mixed")),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.rotary_embedding", NS(update_cos_sin=Mock()))
    pages = torch.zeros(3, 4, dtype=torch.int32)
    slots = torch.full((2, 16), PAD_SLOT_ID, dtype=torch.int64)
    state = runner.model_state
    native_embed = model.embed_input_ids

    def embed(ids):
        hidden = native_embed(ids)
        m = get_forward_context().attn_metadata.get("main")
        if m is None:
            return hidden
        rows = torch.searchsorted(
            m.cum_query_lens, torch.arange(len(ids), dtype=torch.int32), right=True
        )
        history = m.seq_lens - m.query_start_loc.diff()
        return hidden + (m.block_table[:, 0] + history)[rows, None].float()

    def metadata(batch, d):
        item = NS(
            num_actual_tokens=batch.num_tokens,
            num_decode_tokens=d,
            block_table=pages[: len(batch.seq_lens)],
            slot_mapping=slots[0],
            seq_lens=batch.seq_lens,
            query_start_loc=batch.query_start_loc,
            cum_query_lens=batch.query_start_loc[1:],
        )
        indexer = NS(
            **{
                **vars(item),
                "num_decode_tokens": 0,
                "actual_seq_lengths_query": item.cum_query_lens,
                "actual_seq_lengths_key": item.seq_lens,
            }
        )
        return {"main": item, "window": item, "indexer": indexer}

    def prepare(batch, *args, **kwargs):
        if not batch.has_prefill:
            return {}
        d = int((~batch.is_prefilling_np).sum())
        assert batch.attn_state == ("mixed" if d else "fresh")
        state.attn_metadata = metadata(state._prefill_view(batch, slots), d)
        return state.attn_metadata

    monkeypatch.setattr(state, "prepare_attn", prepare)
    monkeypatch.setattr(model, "embed_input_ids", embed)
    manager.warmup(runner, layout)
    assert len(manager.prefill_graphs) == 12
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    # Equal capacity with zero, one and two decodes, interleaved. Decoder
    # histories, prompt splits and KV pages change on every live replay.
    for page, (lengths, starts) in enumerate(
        [
            ([2, 6, 6], [0, 0, 0]),
            ([3, 5], [0, 0]),
            ([1, 4, 9], [9, 0, 0]),
            ([1, 1, 14], [43, 23, 0]),
            ([2, 3, 11], [0, 0, 0]),
            ([1, 2, 13], [43, 0, 0]),
            ([4, 9], [0, 0]),
            ([1, 1, 13], [7, 512, 0]),
            ([1, 5, 9], [13, 0, 0]),
        ],
        start=1,
    ):
        d = sum(start > 0 for start in starts)
        n = sum(lengths)
        counts = np.asarray(lengths, dtype=np.int32)
        query = torch.tensor([0, *np.cumsum(counts)], dtype=torch.int32)
        seq = torch.tensor(starts, dtype=torch.int32) + torch.from_numpy(counts)
        batch = NS(
            num_reqs_after_padding=3,
            num_tokens=n,
            num_tokens_after_padding=16,
            query_start_loc=query,
            query_start_loc_np=query.numpy(),
            seq_lens=seq,
            seq_lens_np=seq.numpy(),
            seq_lens_cpu_upper_bound=seq,
            prefill_len_np=counts,
            num_scheduled_tokens=counts,
            logits_indices=query[1:] - 1,
        )
        positions = torch.zeros(3, 16, dtype=torch.long)
        positions[:, :n] = torch.cat(
            [torch.arange(i, i + k) for i, k in zip(starts, lengths, strict=True)]
        )
        ids = torch.arange(16) + page
        pages.zero_()
        pages[: len(lengths), 0] = torch.arange(len(lengths)) * page + 1
        slots[:] = torch.arange(16) + page * 16
        ctx = NS(attn_metadata=metadata(batch, d), all_moe_layers=None, moe_layer_index=0)
        with override_forward_context(ctx):
            expected = model(ids[:n], positions[:, :n])
            store = {}
            for op, depth in toy.STAGES:
                ordered = tuple(
                    LoopSpan(str(i), starts[i], k, depth, prefill=i >= d)
                    for i, k in enumerate(lengths)
                )
                step = LoopExecution(op, tuple(reversed(ordered)), store, {}, manager)
                step.ordered_spans = ordered
                req_state = NS(num_tokens=n, has_prefill=True)
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    req_state,
                    BatchExecutionDescriptor(CUDAGraphMode.NONE, n, len(lengths)),
                )
                assert (desc.num_tokens, desc.num_reqs, desc.uniform_token_count) == (16, 3, None)
                assert step.prefill_bucket == AscendPrefillBucket(16, 3, d, pad_rows=d == 0)
                rows = tuple(
                    (s.request_id, i, s.token_start, s.token_count, s.prefill)
                    for i, s in enumerate(ordered)
                )
                builder._check_graph_rows(runner, step, req_state, rows, transfer=False)
                token = loop_execution.set(step)
                try:
                    view = state._prefill_view(batch, slots)
                    assert view.seq_lens.tolist() == [
                        lengths[0] + starts[0],
                        lengths[1] + starts[1],
                        (lengths[2] if len(lengths) == 3 else 0) + 16 - n,
                    ]
                    assert view.seq_lens.tolist() == view.seq_lens_np.tolist()
                    assert view.query_start_loc.tolist() == view.query_start_loc_np.tolist()
                    assert (
                        view.query_start_loc[-1] == 16 and view.max_query_len == desc.max_query_len
                    )
                    assert batch.query_start_loc[-1] == n and batch.logits_indices[-1] == n - 1
                    assert (
                        batch.seq_lens[-1] == lengths[-1]
                        and batch.prefill_len_np.tolist() == lengths
                    )
                    assert (slots[:, n:] == PAD_SLOT_ID).all() and (slots[:, :n] >= 0).all()
                    ctx.attn_metadata = metadata(view, d)
                    out = model(ids, positions)
                finally:
                    loop_execution.reset(token)
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
            assert not store
    stats = manager.stage_replay_stats(prefill=True)
    assert len(stats) == 12
    assert {(r["decodes"], r["replays"], r["padding_rows"]) for r in stats} == {
        (0, 4, 13),
        (1, 3, 3),
        (2, 2, 1),
    }
    assert not any(r["replays"] for r in manager.stage_replay_stats())


@pytest.fixture
def cpu_breakable(monkeypatch):
    """Exercise vLLM's real capture, eager-break and replay protocol on CPU."""
    from contextlib import nullcontext

    import vllm.compilation.breakable_cudagraph as bc

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.compilation.breakable_aclgraph",
        NS(BreakableACLGraphWrapper=bc.BreakableCUDAGraphWrapper),
    )
    monkeypatch.setattr(bc.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(bc, "capture_pool", lambda pool, config: nullcontext(pool))
    monkeypatch.setattr(bc, "weak_ref_tensor", lambda x: x)
    monkeypatch.setattr(bc, "weak_ref_tensors", lambda x: x)
    monkeypatch.setattr(bc, "get_offloader", Mock())
    monkeypatch.setattr(bc, "gc", NS(isenabled=lambda: False))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock)
    return bc


def test_breakable_stage_rebinds_live_rows_without_displacing_full(
    prefill_graphs, cpu_breakable, monkeypatch
):
    from vllm.config import CUDAGraphMode as Mode
    from vllm.forward_context import get_forward_context, override_forward_context
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.input_batch import LoopInputBuilder

    model, runner, manager, layout, _ = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_piecewise_sizes"] = [128]
    compute = model._compute_region
    seen = []

    # CPU graph segments have no device work. Replay the toy math through a
    # real in-place eager break so stale addresses or metadata affect results.
    @cpu_breakable.eager_break_during_capture
    def apply(op, depth, pos, data, output):
        seen.append(get_forward_context().attn_metadata["sfa"].num_actual_tokens)
        output.copy_(compute(op, depth, pos, data))

    def into(op, depth, pos, data):
        if get_forward_context().cudagraph_runtime_mode is not Mode.PIECEWISE:
            return compute(op, depth, pos, data)
        out = torch.empty((pos.shape[-1], model.hidden_size))
        apply(op, depth, pos, data, out)
        return out

    monkeypatch.setattr(model, "_compute_region", into)
    monkeypatch.setattr(model, "_attention_count", lambda *_: 1)
    manager.warmup(runner, layout)
    assert (Mode.PIECEWISE, 128) in manager.capture_inventory(layout)
    assert len(manager.piecewise_graphs) == 4
    assert len(manager.stage_graphs) == 8 and len(manager.prefill_graphs) == 4
    runner.parallel_config.tensor_parallel_size = 8
    builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    seen.clear()
    decodes = tuple(LoopSpan(str(i), 20 + i, 1, 0) for i in range(7))
    tail = LoopSpan("tail", 2048, 1, 0, prefill=True)
    fresh_pair = (LoopSpan("a", 0, 43, 0, True), LoopSpan("b", 0, 73, 0, True))
    batches = (
        fresh_pair,
        tuple(LoopSpan(str(i), 0, w, 0, True) for i, w in enumerate((40, 43, 45))),
        (*decodes, LoopSpan("new", 0, 73, 0, True)),
        (*decodes, LoopSpan("chunk", 2048, 85, 0, True)),
        (tail,),
        (*decodes, tail),
        fresh_pair,
    )
    live = []
    for page, group in enumerate(batches):
        n = sum(s.token_count for s in group)
        live.append(n)
        ids = torch.arange(128) + page
        ranges = [torch.arange(s.token_start, s.token_end) for s in group]
        pos = torch.cat([*ranges, torch.arange(128 - n)]).expand(3, -1)
        md = NS(num_actual_tokens=n, block_table=torch.tensor([[page]]))
        ctx = NS(
            attn_metadata={"sfa": md},
            all_moe_layers=None,
            moe_layer_index=0,
            cudagraph_runtime_mode=Mode.NONE,
        )
        store = {}
        with override_forward_context(ctx):
            expected = model(ids[:n], pos[:, :n])
            for op, depth in toy.STAGES:
                spans = tuple(replace(s, depth=depth) for s in group)
                step = LoopExecution(op, spans, store, {}, manager)
                step.ordered_spans = spans
                step.explicit_positions = any(s.prefill and s.token_start for s in spans)
                desc = builder._pad_graph_inputs(
                    runner,
                    step,
                    NS(num_tokens=n, has_prefill=n != len(spans)),
                    BatchExecutionDescriptor(Mode.NONE, n, len(spans)),
                    spans,
                )
                assert (desc.cg_mode, desc.num_tokens, desc.num_reqs) == (Mode.PIECEWISE, 128, None)
                assert step.prefill_bucket is None and not step.is_uniform_decode
                token = loop_execution.set(step)
                try:
                    out = model(ids, pos)
                finally:
                    loop_execution.reset(token)
                assert get_forward_context() is ctx and ctx.cudagraph_runtime_mode == Mode.NONE
                assert all(i.position_rope is None for i in model.attention_impls)
                if op is LoopOp.CORE and depth == 0:
                    for buf in model._rlt.buffers.values():
                        buf.fill_(toy.POISON)
            torch.testing.assert_close(out[:n], expected, rtol=0, atol=0)
            assert not store
    assert seen == [n for n in live for _ in toy.STAGES]
    stats = manager.piecewise_replay_stats()
    assert len(stats) == len(toy.STAGES)
    assert {
        (row["replays"], row["live_rows"], row["padding_rows"], row["breaks"], row["segments"])
        for row in stats
    } == {(len(batches), sum(live), 128 * len(batches) - sum(live), 1, 2)}
    fresh = (LoopSpan("x", 0, 128, 0, prefill=True),)
    step = LoopExecution(LoopOp.PRELUDE, fresh, {}, {}, manager)
    desc = builder._pad_graph_inputs(
        runner,
        step,
        NS(num_tokens=128, has_prefill=True),
        BatchExecutionDescriptor(Mode.NONE, 128, 1),
        fresh,
    )
    assert desc.cg_mode is Mode.FULL
    entry = manager.piecewise_graphs.pop((LoopOp.CORE, 1, 128))
    assert (Mode.PIECEWISE, 128) not in manager.capture_inventory(layout)
    entry.wrapper.entries.clear()
    with pytest.raises(RuntimeError, match="lost its capture"):
        entry.replay(pos, entry.data, n)
    manager.discard_profile_captures()
    assert not manager.piecewise_sizes and not manager.piecewise_graphs


def test_breakable_rejects_a_silent_full_capture(prefill_graphs, cpu_breakable):
    model, runner, manager, layout, _ = prefill_graphs
    model.vllm_config.additional_config["rlt_ascend_piecewise_sizes"] = [128]
    with pytest.raises(RuntimeError, match="Missing live attention breaks"):
        manager.warmup(runner, layout)
    assert not manager.piecewise_graphs and not manager.capture_inventory(layout)
