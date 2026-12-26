from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


class _ReferenceAttention(nn.Module):
    """Per-request causal GQA with sliding window, keyed by sequence index."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size, self.scale = head_size, scale
        self.window = kwargs["per_layer_sliding_window"]
        self.history: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.active_slices: list[tuple[int, int, int]] = []

    def forward(self, q, k, v):
        q = q.view(-1, self.num_heads, self.head_size).transpose(0, 1)
        k = k.view(-1, self.num_kv_heads, self.head_size).transpose(0, 1)
        v = v.view(-1, self.num_kv_heads, self.head_size).transpose(0, 1)
        outputs = []
        row = 0
        for req_key, start_pos, count in self.active_slices:
            end = row + count
            k_slice, v_slice = k[:, row:end], v[:, row:end]
            prev = self.history.get(req_key)
            if prev is None:
                keys, values = k_slice, v_slice
            else:
                keys = torch.cat((prev[0][:, :start_pos], k_slice), dim=1)
                values = torch.cat((prev[1][:, :start_pos], v_slice), dim=1)
            self.history[req_key] = (keys, values)
            key_pos = torch.arange(keys.shape[1])
            query_pos = torch.arange(start_pos, start_pos + count)[:, None]
            mask = key_pos <= query_pos
            if self.window is not None:
                mask &= key_pos > query_pos - self.window
            out = torch.nn.functional.scaled_dot_product_attention(
                q[:, row:end],
                keys,
                values,
                attn_mask=mask,
                scale=self.scale,
                enable_gqa=True,
            )
            outputs.append(out.transpose(0, 1).reshape(count, self.num_heads * self.head_size))
            row = end
        return torch.cat(outputs, dim=0)


def _dory_model(monkeypatch, **overrides):
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.models import dory as upstream_dory
    from vllm.transformers_utils.configs.dory import DoryConfig

    from vllm_rlt.models.dory.model import LoopDoryForCausalLM

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(upstream_dory, "Attention", _ReferenceAttention)
    kwargs = dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_hidden_layers=8,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=2,
        max_position_embeddings=32,
        layer_types=["sliding_attention", "mlp"] * 3 + ["full_attention", "mlp"],
        sliding_window=3,
        rope_parameters={
            kind: {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": 1.0}
            for kind, theta in (("sliding_attention", 100.0), ("full_attention", 10000.0))
        },
    )
    kwargs.update(overrides)
    cfg = DoryConfig(**kwargs)
    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vc.model_config = SimpleNamespace(hf_config=cfg, head_dtype=None, dtype=torch.float32)
    with set_current_vllm_config(vc):
        model = LoopDoryForCausalLM(vllm_config=vc)
    torch.manual_seed(0)
    for param in model.parameters():
        param.normal_(std=0.02)
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)
    return model


def _set_active_slices(model, slices):
    for module in model.modules():
        if isinstance(module, _ReferenceAttention):
            module.active_slices = slices


def _run_step(model, op, spans, states, input_ids, positions):
    step = LoopExecution(op, spans, states, {})
    step.ordered_spans = spans
    token = loop_execution.set(step)
    try:
        return model(input_ids, positions)
    finally:
        loop_execution.reset(token)


def _run_span(model, states, req_id, req_key, tokens, start_pos, *, prefill):
    count = tokens.numel()
    positions = torch.arange(start_pos, start_pos + count, dtype=torch.long)
    span = LoopSpan(req_id, start_pos, count, 0, prefill=prefill)
    _set_active_slices(model, [(req_key, start_pos, count)])
    if model.config.n_input_layers > 0:
        _run_step(model, LoopOp.PRELUDE, (span,), states, tokens, positions)
    for depth in range(model.config.n_recurrent_loops):
        core_span = LoopSpan(
            req_id,
            start_pos,
            count,
            depth,
            prefill=prefill,
            last_core=depth + 1 == model.config.n_recurrent_loops,
        )
        hidden = _run_step(
            model, LoopOp.CORE, (core_span,), states, tokens if depth == 0 else None, positions
        )
    if model.config.n_output_layers > 0:
        coda_span = LoopSpan(
            req_id, start_pos, count, model.config.n_recurrent_loops - 1, prefill=prefill
        )
        hidden = _run_step(model, LoopOp.CODA, (coda_span,), states, None, positions)
    return hidden


def _dory_text_config(*, loops=2, input_layers=16, output_layers=16):
    return SimpleNamespace(
        model_type="dory",
        n_recurrent_loops=loops,
        n_input_layers=input_layers,
        n_output_layers=output_layers,
    )


def test_dory_loop_layout():
    dory_with_coda = LoopLayout.from_model_config(
        SimpleNamespace(architecture="DoryForCausalLM", hf_text_config=_dory_text_config())
    )
    assert dory_with_coda == LoopLayout(2, True, True, False, False, False)
    assert dory_with_coda.self_speculation is False

    dory_core_only = LoopLayout.from_model_config(
        SimpleNamespace(
            architecture="DoryForCausalLM",
            hf_text_config=_dory_text_config(loops=4, input_layers=0, output_layers=0),
        )
    )
    assert dory_core_only == LoopLayout(4, False, False, False, False, False)
    assert dory_core_only.self_speculation is False

    inkling = LoopLayout.from_model_config(
        SimpleNamespace(
            architecture="Inkling2LoopForConditionalGeneration",
            hf_text_config=SimpleNamespace(
                model_type="inkling2",
                num_loop_passes=3,
                loop_config={"is_varloop": True},
            ),
        )
    )
    assert inkling.self_speculation is True


@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("num_loops", [1, 2, 4])
@torch.inference_mode()
def test_loop_dory_matches_native_forward(monkeypatch, cache_mode, num_loops):
    native = _dory_model(
        monkeypatch, n_recurrent_loops=num_loops, recurrent_kv_cache_mode=cache_mode
    )
    looped = _dory_model(
        monkeypatch, n_recurrent_loops=num_loops, recurrent_kv_cache_mode=cache_mode
    )
    tokens = torch.arange(7)
    positions = torch.arange(7)
    chunks = ((0, 3, True), (3, 5, True), (5, 6, False), (6, 7, False))

    native_out = []
    for start, end, _ in chunks:
        _set_active_slices(native, [(0, start, end - start)])
        native_out.append(native(tokens[start:end], positions[start:end]))

    states: dict[str, dict[int, object]] = {}
    looped_out = [
        _run_span(looped, states, "r0", 0, tokens[start:end], start, prefill=prefill)
        for start, end, prefill in chunks
    ]
    assert states == {"r0": {}}
    torch.testing.assert_close(torch.cat(looped_out), torch.cat(native_out), atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def test_loop_dory_batched_spans_and_edge_stages(monkeypatch):
    model = _dory_model(monkeypatch, n_recurrent_loops=2)
    ref_a = _dory_model(monkeypatch, n_recurrent_loops=2)
    ref_b = _dory_model(monkeypatch, n_recurrent_loops=2)

    tok_a = torch.tensor([1, 2, 3, 4])
    tok_b = torch.tensor([5, 6])
    expected_a = _run_span(ref_a, {}, "a", 0, tok_a, 0, prefill=True)
    expected_b = _run_span(ref_b, {}, "b", 1, tok_b, 0, prefill=True)

    states: dict[str, dict[int, object]] = {}
    spans = (LoopSpan("a", 0, 4, 0, prefill=True), LoopSpan("b", 0, 2, 0, prefill=True))
    positions = torch.cat((torch.arange(4), torch.arange(2)))
    _set_active_slices(model, [(0, 0, 4), (1, 0, 2)])

    _run_step(model, LoopOp.PRELUDE, spans, states, torch.cat((tok_a, tok_b)), positions)

    for depth in range(2):
        core_spans = tuple(
            LoopSpan(s.request_id, 0, s.token_count, depth, prefill=True, last_core=depth == 1)
            for s in spans
        )
        _run_step(model, LoopOp.CORE, core_spans, states, None, positions)

    coda_spans = tuple(LoopSpan(s.request_id, 0, s.token_count, 1, prefill=True) for s in spans)
    actual = _run_step(model, LoopOp.CODA, coda_spans, states, None, positions)

    assert states == {"a": {}, "b": {}}
    torch.testing.assert_close(actual[:4], expected_a, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual[4:], expected_b, atol=2e-6, rtol=2e-5)

    no_prelude_coda = _dory_model(
        monkeypatch, n_input_layers=0, n_recurrent_layers=8, n_output_layers=0, n_recurrent_loops=2
    )
    assert no_prelude_coda.rlt_core_samples is True
    tokens = torch.arange(4)
    _set_active_slices(no_prelude_coda, [(0, 0, 4)])
    expected = no_prelude_coda(tokens, torch.arange(4))
    _set_active_slices(no_prelude_coda, [(0, 0, 4)])
    states = {}
    actual_no_outer = _run_span(no_prelude_coda, states, "x", 0, tokens, 0, prefill=True)
    assert states == {"x": {}}
    torch.testing.assert_close(actual_no_outer, expected, atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def test_dory_pop_core_states_reuses_first_pass_injection(monkeypatch):
    from vllm_rlt.models.dory.model import _DoryState

    model = _dory_model(monkeypatch, n_recurrent_loops=2)
    spans = (
        LoopSpan("a", 0, 2, 0, prefill=True),
        LoopSpan("b", 0, 3, 0, prefill=True),
    )
    states: dict[str, dict[int, object]] = {}

    real_cat = torch.cat
    cat_calls = 0

    def spy_cat(tensors, dim=0):
        nonlocal cat_calls
        cat_calls += 1
        return real_cat(tensors, dim=dim)

    monkeypatch.setattr(torch, "cat", spy_cat)

    # First CORE pass after PRELUDE: all spans share hidden_states is injection -> single torch.cat.
    _set_active_slices(model, [(0, 0, 2), (1, 0, 3)])
    _run_step(
        model,
        LoopOp.PRELUDE,
        spans,
        states,
        torch.tensor([1, 2, 3, 4, 5]),
        real_cat((torch.arange(2), torch.arange(3))),
    )
    h_a = states["a"][0].hidden_states
    h_b = states["b"][0].hidden_states
    assert h_a is states["a"][0].injection
    assert h_b is states["b"][0].injection

    cat_calls = 0
    first_step = LoopExecution(LoopOp.CORE, spans, states, {})
    first_step.ordered_spans = spans
    hidden_0, injection_0, next_inj_0 = model._pop_core_states(first_step, None, None)
    assert cat_calls == 1
    assert injection_0 is hidden_0
    assert next_inj_0[0] is h_a and next_inj_0[1] is h_b

    # First CORE pass without PRELUDE (n_input_layers == 0, depth == 0) also reuses one torch.cat.
    no_prelude = _dory_model(
        monkeypatch, n_input_layers=0, n_recurrent_layers=8, n_output_layers=0, n_recurrent_loops=2
    )
    no_prelude_states: dict[str, dict[int, object]] = {}
    no_prelude_step = LoopExecution(LoopOp.CORE, spans, no_prelude_states, {})
    no_prelude_step.ordered_spans = spans
    cat_calls = 0
    hidden_np, injection_np, _ = no_prelude._pop_core_states(
        no_prelude_step, torch.tensor([1, 2, 3, 4, 5]), None
    )
    assert cat_calls == 1
    assert injection_np is hidden_np

    # Subsequent CORE pass: recurrent states differ from injections -> separate torch.cat calls.
    s_a = h_a + 1.0
    s_b = h_b + 2.0
    later_spans = (
        LoopSpan("a", 0, 2, 1, prefill=True, last_core=True),
        LoopSpan("b", 0, 3, 1, prefill=True, last_core=True),
    )
    later_states = {
        "a": {0: _DoryState(s_a, h_a)},
        "b": {0: _DoryState(s_b, h_b)},
    }
    later_step = LoopExecution(LoopOp.CORE, later_spans, later_states, {})
    later_step.ordered_spans = later_spans
    cat_calls = 0
    hidden_1, injection_1, inj_1 = model._pop_core_states(later_step, None, None)
    assert cat_calls == 2
    assert injection_1 is not hidden_1
    torch.testing.assert_close(hidden_1, real_cat([s_a, s_b], dim=0))
    torch.testing.assert_close(injection_1, real_cat([h_a, h_b], dim=0))
    assert inj_1 == [h_a, h_b]

    # Mixed-depth batch (one first-pass span, one advanced span) -> separate torch.cat calls.
    mixed_spans = (
        LoopSpan("a", 0, 2, 0, prefill=True),
        LoopSpan("b", 0, 3, 1, prefill=True),
    )
    mixed_states = {
        "a": {0: _DoryState(h_a, h_a)},
        "b": {0: _DoryState(s_b, h_b)},
    }
    mixed_step = LoopExecution(LoopOp.CORE, mixed_spans, mixed_states, {})
    mixed_step.ordered_spans = mixed_spans
    cat_calls = 0
    hidden_m, injection_m, next_inj_m = model._pop_core_states(mixed_step, None, None)
    assert cat_calls == 2
    assert injection_m is not hidden_m
    torch.testing.assert_close(hidden_m, real_cat([h_a, s_b], dim=0))
    torch.testing.assert_close(injection_m, real_cat([h_a, h_b], dim=0))
    assert next_inj_m[0] is h_a and next_inj_m[1] is h_b


@torch.inference_mode()
def test_dory_pop_core_states_handoff_and_missing_state(monkeypatch):
    from vllm_rlt.models.dory.model import _DoryState

    # No-prelude model: depth == 0 embeds inputs_embeds at the span's offset; depth > 0 pops state.
    no_prelude = _dory_model(
        monkeypatch, n_input_layers=0, n_recurrent_layers=8, n_output_layers=0, n_recurrent_loops=2
    )
    embeds = torch.arange(5 * no_prelude.config.hidden_size, dtype=torch.float32).view(5, -1)
    single_span = (LoopSpan("solo", 0, 5, 0, prefill=True),)
    single_step = LoopExecution(LoopOp.CORE, single_span, {}, {})
    single_step.ordered_spans = single_span
    h_solo, inj_solo, _ = no_prelude._pop_core_states(single_step, None, embeds)
    assert h_solo is embeds and inj_solo is embeds

    s_a = torch.full((2, no_prelude.config.hidden_size), 3.0)
    h_a = torch.full((2, no_prelude.config.hidden_size), 1.0)
    mixed_states: dict[str, dict[int, object]] = {"a": {0: _DoryState(s_a, h_a)}}
    mixed_spans = (
        LoopSpan("a", 0, 2, 1, prefill=True, last_core=True),
        LoopSpan("b", 0, 3, 0, prefill=True),
    )
    mixed_step = LoopExecution(LoopOp.CORE, mixed_spans, mixed_states, {})
    mixed_step.ordered_spans = mixed_spans
    h_mix, inj_mix, inj_list_mix = no_prelude._pop_core_states(mixed_step, None, embeds)
    assert mixed_states == {"a": {}}
    torch.testing.assert_close(h_mix, torch.cat([s_a, embeds[2:5]], dim=0))
    torch.testing.assert_close(inj_mix, torch.cat([h_a, embeds[2:5]], dim=0))
    assert inj_list_mix[0] is h_a
    torch.testing.assert_close(inj_list_mix[1], embeds[2:5])

    # _save_states covers PRELUDE (part alias), continuing CORE, and last_core (None).
    save_states: dict[str, dict[int, object]] = {}
    prelude_spans = (
        LoopSpan("p1", 0, 2, 0, prefill=True),
        LoopSpan("p2", 0, 3, 0, prefill=True),
    )
    prelude_step = LoopExecution(LoopOp.PRELUDE, prelude_spans, save_states, {})
    prelude_step.ordered_spans = prelude_spans
    prelude_out = torch.arange(5 * no_prelude.config.hidden_size, dtype=torch.float32).view(5, -1)
    no_prelude._save_states(prelude_step, prelude_out)
    assert save_states["p1"][0].injection is save_states["p1"][0].hidden_states
    assert save_states["p2"][0].injection is save_states["p2"][0].hidden_states

    core_save_states: dict[str, dict[int, object]] = {}
    core_save_step = LoopExecution(LoopOp.CORE, mixed_spans, core_save_states, {})
    core_save_step.ordered_spans = mixed_spans
    core_out = prelude_out + 10.0
    inj_keep = torch.full((3, no_prelude.config.hidden_size), 7.0)
    no_prelude._save_states(core_save_step, core_out, [h_a, inj_keep])
    assert core_save_states["a"][0].injection is None
    assert core_save_states["b"][0].injection is inj_keep

    # Normal handoff with PRELUDE pops saved state for depth == 0 and subsequent depths.
    with_prelude = _dory_model(monkeypatch, n_recurrent_loops=2)
    handoff_states: dict[str, dict[int, object]] = {}
    span_d0 = (LoopSpan("r", 0, 3, 0, prefill=True),)
    _set_active_slices(with_prelude, [(0, 0, 3)])
    _run_step(
        with_prelude,
        LoopOp.PRELUDE,
        span_d0,
        handoff_states,
        torch.tensor([1, 2, 3]),
        torch.arange(3),
    )
    saved_h0 = handoff_states["r"][0].hidden_states
    step_d0 = LoopExecution(LoopOp.CORE, span_d0, handoff_states, {})
    step_d0.ordered_spans = span_d0
    h0, inj0, next0 = with_prelude._pop_core_states(step_d0, None, None)
    assert handoff_states == {"r": {}}
    assert h0 is saved_h0 and inj0 is saved_h0 and next0 == [saved_h0]

    # Missing prior state raises KeyError instead of silently falling back to embeddings.
    for model, missing_states, span in (
        (with_prelude, {}, LoopSpan("missing-req", 0, 2, 0, prefill=True)),
        (with_prelude, {"missing-pos": {}}, LoopSpan("missing-pos", 0, 2, 0, prefill=True)),
        (no_prelude, {}, LoopSpan("missing-d1", 0, 2, 1, prefill=True)),
    ):
        missing_step = LoopExecution(LoopOp.CORE, (span,), missing_states, {})
        missing_step.ordered_spans = (span,)
        with pytest.raises(KeyError):
            model._pop_core_states(missing_step, torch.tensor([1, 2]), None)


def test_dory_scheduler_lifecycle_and_validation(scheduler_factory):
    from vllm.exceptions import VLLMValidationError

    scheduler = scheduler_factory(
        architecture="DoryForCausalLM", text_config=_dory_text_config(), sliding_window=4
    )
    assert scheduler.layout == LoopLayout(2, True, True, False, False, False)
    assert not scheduler._mixed_prefill_core

    bad_target = request("bad-target", loops=1)
    with pytest.raises(VLLMValidationError, match="fixed loop depth"):
        scheduler._validate_request(bad_target)

    bad_exit = request("bad-exit", threshold=0.5)
    with pytest.raises(VLLMValidationError, match="adaptive exit"):
        scheduler._validate_request(bad_exit)

    req = request("dory-req")
    scheduler.add_request(req)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.spans[0].prefill
    complete(scheduler, plan)
    for depth in range(2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert plan.spans[0].last_core == (depth == 1)
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].sample
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
    assert req.num_computed_tokens == 3


def test_plugin_registers_dory(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.model_executor.models import ModelRegistry

    import vllm_rlt.plugin as plugin

    registered = {}
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda name, target: registered.__setitem__(name, target),
    )
    plugin.register()
    assert registered["DoryForCausalLM"] == "vllm_rlt.models.dory.model:LoopDoryForCausalLM"


@pytest.mark.parametrize("async_flag", ["--no-async-scheduling", "--async-scheduling"])
@pytest.mark.parametrize(
    "flags",
    [
        ["--rlt-self-speculation"],
        ["--rlt-self-speculation", "--rlt-speculative-tokens", "4"],
    ],
    ids=["single-candidate", "block-speculation"],
)
def test_dory_cli_rejects_self_speculation(
    monkeypatch, scheduler_config_factory, async_flag, flags
):
    import sys
    from importlib import import_module

    from vllm.entrypoints.cli.serve import ServeSubcommand

    from vllm_rlt.entrypoints.cli import main

    def check_scheduler_rejects(args):
        module_name, cls_name = args.scheduler_cls.rsplit(".", 1)
        scheduler_cls = getattr(import_module(module_name), cls_name)
        config, kv_cache_config = scheduler_config_factory(
            async_scheduling=args.async_scheduling,
            architecture="DoryForCausalLM",
            text_config=_dory_text_config(),
            num_kv_blocks=16,
            additional_config=args.additional_config,
        )
        with pytest.raises(
            ValueError, match=r"^This model does not support RLT self-speculation\.$"
        ):
            scheduler_cls(config, kv_cache_config, None, 4, 4)

    monkeypatch.setattr(sys, "argv", ["vllm-rlt", "serve", "dory-model", async_flag, *flags])
    monkeypatch.setattr(ServeSubcommand, "cmd", staticmethod(check_scheduler_rejects))
    main()
