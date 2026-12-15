from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.plugin._scheduler_helpers import complete, request
from tests.reference.arloop import dense_arloop_reference
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.arloop.attnres import attnres_route, attnres_route_torch
from vllm_rlt.models.arloop.rope_qk_norm import (
    rope_qk_norm,
    rope_qk_norm_torch,
    rope_qk_norm_triton_,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


class _ReferenceAttention(nn.Module):
    """Per-request causal GQA keyed by sequence index."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.scale = scale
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


def _make_hf_weights(config, *, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape: int, std: float = 0.05) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * std

    kv_dim = config.num_key_value_heads * config.head_dim
    num_sublayers = 2 * config.num_hidden_layers
    weights: dict[str, torch.Tensor] = {
        "transformer.wte.weight": randn(config.vocab_size, config.hidden_size),
        "shared_value_embedding.weight": randn(config.vocab_size, kv_dim),
        "transformer.ln_f.weight": torch.ones(config.hidden_size)
        + randn(config.hidden_size, std=0.02),
        "attnres_queries": randn(num_sublayers, config.hidden_size, std=0.1),
        "final_attnres_query": randn(config.hidden_size, std=0.1),
        "final_attnres_norm.weight": torch.ones(config.hidden_size)
        + randn(config.hidden_size, std=0.02),
    }
    for k in range(num_sublayers):
        weights[f"attnres_norms.{k}.weight"] = torch.ones(config.hidden_size) + randn(
            config.hidden_size, std=0.02
        )
    for i in range(config.physical_layers):
        prefix = f"transformer.h.{i}"
        weights[f"{prefix}.attn_norm.weight"] = torch.ones(config.hidden_size) + randn(
            config.hidden_size, std=0.02
        )
        weights[f"{prefix}.mlp_norm.weight"] = torch.ones(config.hidden_size) + randn(
            config.hidden_size, std=0.02
        )
        weights[f"{prefix}.attn.c_q.weight"] = randn(config.hidden_size, config.hidden_size)
        weights[f"{prefix}.attn.c_k.weight"] = randn(kv_dim, config.hidden_size)
        weights[f"{prefix}.attn.c_v.weight"] = randn(kv_dim, config.hidden_size)
        weights[f"{prefix}.attn.c_proj.weight"] = randn(config.hidden_size, config.hidden_size)
        if i % 2 == (config.physical_layers - 1) % 2:
            weights[f"{prefix}.attn.ve_gate.weight"] = randn(config.num_key_value_heads, 32)
        weights[f"{prefix}.mlp.fc.weight"] = randn(2 * config.intermediate_size, config.hidden_size)
        weights[f"{prefix}.mlp.proj.weight"] = randn(config.hidden_size, config.intermediate_size)
    return weights


def _arloop_model(monkeypatch, *, seed: int = 0, **overrides):
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    from vllm_rlt.models.arloop import model as arloop_mod
    from vllm_rlt.models.arloop.config import ARLoopConfig

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(arloop_mod, "Attention", _ReferenceAttention)
    kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        physical_layers=4,
        loop_count=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_theta=50000.0,
        rope_condense_ratio=1,
        rms_norm_eps=1e-5,
        attnres_block_size=4,
        sw_blocks=3,
        qk_norm=True,
        embedding_scale=1.0,
        logit_softcap=None,
    )
    kwargs.update(overrides)
    cfg = ARLoopConfig(**kwargs)
    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vc.model_config = SimpleNamespace(hf_config=cfg, head_dtype=None, dtype=torch.float32)
    with set_current_vllm_config(vc):
        model = arloop_mod.LoopARLoopForCausalLM(vllm_config=vc)
    hf_weights = _make_hf_weights(cfg, seed=seed)
    loaded = model.load_weights(hf_weights.items())
    expected_params = {name for name, _ in model.named_parameters() if name != "lm_head.weight"}
    assert loaded == expected_params
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)
    return model, hf_weights


def _set_active_slices(model, slices):
    for module in model.modules():
        if isinstance(module, _ReferenceAttention):
            module.active_slices = slices


def _run_step(model, spans, states, input_ids, positions):
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    token = loop_execution.set(step)
    try:
        return model(input_ids, positions)
    finally:
        loop_execution.reset(token)


def _run_span(model, states, req_id, req_key, tokens, start_pos, *, prefill):
    count = tokens.numel()
    positions = torch.arange(start_pos, start_pos + count, dtype=torch.long)
    _set_active_slices(model, [(req_key, start_pos, count)])
    hidden = None
    for depth in range(model.config.loop_count):
        core_span = LoopSpan(
            req_id,
            start_pos,
            count,
            depth,
            prefill=prefill,
            last_core=depth + 1 == model.config.loop_count,
        )
        hidden = _run_step(model, (core_span,), states, tokens if depth == 0 else None, positions)
    assert hidden is not None
    return hidden


def _arloop_text_config(*, loop_count: int = 3):
    return SimpleNamespace(model_type="arloop", loop_count=loop_count)


def test_arloop_loop_layout():
    layout = LoopLayout.from_model_config(
        SimpleNamespace(hf_text_config=_arloop_text_config(loop_count=3))
    )
    assert layout == LoopLayout(3, False, False, False, async_core_lookahead=True)
    assert layout.first_op is LoopOp.CORE
    assert layout.self_speculation is False

    single = LoopLayout.from_model_config(
        SimpleNamespace(hf_text_config=_arloop_text_config(loop_count=1))
    )
    assert single == LoopLayout(1, False, False, False, async_core_lookahead=False)


def test_arloop_config_official_shapes_and_validation():
    pytest.importorskip("vllm")
    from vllm_rlt.models.arloop.config import ARLoopConfig

    cfg_06b = ARLoopConfig(
        hidden_size=1536,
        intermediate_size=4608,
        physical_layers=18,
        loop_count=3,
        num_attention_heads=16,
        num_key_value_heads=4,
        attnres_block_size=18,
        sw_blocks=3,
    )
    assert cfg_06b.num_hidden_layers == 54
    assert cfg_06b.head_dim == 96
    assert cfg_06b.tie_word_embeddings is True

    cfg_12b = ARLoopConfig()
    assert cfg_12b.num_hidden_layers == 72
    assert cfg_12b.head_dim == 128

    with pytest.raises(ValueError, match="grouped-query"):
        ARLoopConfig(hidden_size=32, num_attention_heads=3, num_key_value_heads=1)
    with pytest.raises(ValueError, match="residual block"):
        ARLoopConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, sw_blocks=0)


@pytest.mark.parametrize("sw_blocks", [1, 2, 3])
@pytest.mark.parametrize("logit_softcap", [None, 30.0])
@torch.inference_mode()
def test_loop_arloop_matches_dense_oracle_and_native_forward(monkeypatch, sw_blocks, logit_softcap):
    native, hf_weights = _arloop_model(
        monkeypatch, sw_blocks=sw_blocks, logit_softcap=logit_softcap
    )
    looped, _ = _arloop_model(monkeypatch, sw_blocks=sw_blocks, logit_softcap=logit_softcap)
    tokens = torch.tensor([0, 5, 11, 17, 23, 31, 42])
    expected_hidden, expected_logits = dense_arloop_reference(native.config, hf_weights, tokens)

    chunks = ((0, 3, True), (3, 5, True), (5, 6, False), (6, 7, False))
    native_out = []
    for start, end, _ in chunks:
        _set_active_slices(native, [(0, start, end - start)])
        native_out.append(native(tokens[start:end], torch.arange(start, end)))
    native_hidden = torch.cat(native_out, dim=0)
    torch.testing.assert_close(native_hidden, expected_hidden, atol=2e-5, rtol=2e-4)

    states: dict[str, dict[int, object]] = {}
    looped_out = [
        _run_span(looped, states, "r0", 0, tokens[start:end], start, prefill=prefill)
        for start, end, prefill in chunks
    ]
    assert states == {"r0": {}}
    looped_hidden = torch.cat(looped_out, dim=0)
    torch.testing.assert_close(looped_hidden, expected_hidden, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(looped_hidden, native_hidden, atol=2e-6, rtol=2e-5)

    logits = torch.nn.functional.linear(looped_hidden, looped.lm_head.weight).float()
    if logit_softcap is not None:
        logits = logit_softcap * torch.tanh(logits / logit_softcap)
    torch.testing.assert_close(logits, expected_logits, atol=5e-5, rtol=5e-4)


@torch.inference_mode()
def test_loop_arloop_batched_spans_and_state_cleanup(monkeypatch):
    model, hf_weights = _arloop_model(monkeypatch)
    tok_a = torch.tensor([1, 2, 3, 4])
    tok_b = torch.tensor([5, 6])
    expected_a, _ = dense_arloop_reference(model.config, hf_weights, tok_a)
    expected_b, _ = dense_arloop_reference(model.config, hf_weights, tok_b)

    states: dict[str, dict[int, object]] = {}
    positions = torch.cat((torch.arange(4), torch.arange(2)))
    _set_active_slices(model, [(0, 0, 4), (1, 0, 2)])
    actual = None
    for depth in range(model.config.loop_count):
        spans = (
            LoopSpan(
                "a", 0, 4, depth, prefill=True, last_core=depth + 1 == model.config.loop_count
            ),
            LoopSpan(
                "b", 0, 2, depth, prefill=True, last_core=depth + 1 == model.config.loop_count
            ),
        )
        actual = _run_step(
            model,
            spans,
            states,
            torch.cat((tok_a, tok_b)) if depth == 0 else None,
            positions,
        )
    assert actual is not None
    assert states == {"a": {}, "b": {}}
    torch.testing.assert_close(actual[:4], expected_a, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual[4:], expected_b, atol=2e-5, rtol=2e-4)


def test_arloop_scheduler_lifecycle_and_validation(scheduler_factory):
    from vllm.exceptions import VLLMValidationError

    scheduler = scheduler_factory(text_config=_arloop_text_config(loop_count=3))
    assert scheduler.layout == LoopLayout(3, False, False, False, async_core_lookahead=True)

    with pytest.raises(VLLMValidationError, match="fixed loop depth"):
        scheduler._validate_request(request("bad-target", loops=2))
    with pytest.raises(VLLMValidationError, match="adaptive exit"):
        scheduler._validate_request(request("bad-exit", threshold=0.5))

    req = request("arloop-req")
    scheduler.add_request(req)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert plan.spans[0].last_core == (depth == 2)
        assert plan.spans[0].sample == (depth == 2)
        out = complete(scheduler, plan)
        if depth == 2:
            assert out[0].outputs[0].new_token_ids == [42]
    assert req.num_computed_tokens == 3


def test_plugin_registers_arloop(monkeypatch):
    pytest.importorskip("vllm")
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    import vllm_rlt.plugin as plugin
    from vllm_rlt.models.arloop.config import ARLoopConfig

    registered_models = {}
    registered_configs = {}
    monkeypatch.setattr(
        ModelRegistry,
        "register_model",
        lambda name, target: registered_models.__setitem__(name, target),
    )
    monkeypatch.setattr(
        AutoConfig,
        "register",
        lambda model_type, config_cls, exist_ok=False: registered_configs.__setitem__(
            model_type, (config_cls, exist_ok)
        ),
    )
    plugin.register()
    assert (
        registered_models["ARLoopForCausalLM"]
        == "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM"
    )
    assert registered_configs["arloop"] == (ARLoopConfig, True)


def test_attnres_route_torch_and_dispatcher_cpu():
    torch.manual_seed(0)
    slots = torch.randn(5, 4, 32, dtype=torch.float32)
    q = torch.randn(32, dtype=torch.float32)
    w = torch.ones(32, dtype=torch.float32)
    ow = torch.ones(32, dtype=torch.float32) * 1.1

    out_ref = attnres_route_torch(slots, q, w, 2, 1e-5, output_norm_weight=ow)
    out_disp = attnres_route(slots, q, w, 2, 1e-5, output_norm_weight=ow)
    torch.testing.assert_close(out_disp, out_ref)

    # Inactive slot contents (slot 2 when num_blocks=2, partial=slot 3) must not affect output.
    poisoned = slots.clone()
    poisoned[:, 2, :] = float("nan")
    out_poisoned = attnres_route_torch(poisoned, q, w, 2, 1e-5, output_norm_weight=ow)
    torch.testing.assert_close(out_poisoned, out_ref)


def test_arloop_attention_reuses_qkv_tp_sharding(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    from vllm_rlt.models.arloop import model as arloop_mod
    from vllm_rlt.models.arloop.config import ARLoopConfig

    monkeypatch.setattr(arloop_mod, "Attention", _ReferenceAttention)
    cfg = ARLoopConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        physical_layers=2,
        loop_count=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attnres_block_size=2,
        sw_blocks=2,
    )
    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )
    vc.model_config = SimpleNamespace(hf_config=cfg, head_dtype=None, dtype=torch.float32)

    # Case 1: Sharded KV heads (TP=2, total_kv=2 -> 1 KV head/rank, kv_head_start = rank).
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=1))
    with set_current_vllm_config(vc):
        attn = arloop_mod.ARLoopAttention(
            cfg, 1, cache_config=None, quant_config=None, prefix="layer.1.attn"
        )
    assert (attn.num_heads, attn.num_kv_heads, attn.kv_head_start) == (4, 1, 1)

    # Case 2: Replicated KV heads (TP=4, total_kv=2 -> 2 replicas per KV head; rank 3 -> shard 1).
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=4, rank_in_group=3))
    with set_current_vllm_config(vc):
        attn_rep = arloop_mod.ARLoopAttention(
            cfg, 1, cache_config=None, quant_config=None, prefix="layer.1.attn"
        )
    assert (attn_rep.num_heads, attn_rep.num_kv_heads, attn_rep.kv_head_start) == (2, 1, 1)


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [96, 1536, 2048])
@pytest.mark.parametrize("num_blocks", [1, 2, 3])
@pytest.mark.parametrize("has_onorm", [False, True])
def test_attnres_cuda_matches_torch(dim, num_blocks, has_onorm):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
    device = torch.device("cuda")
    slots = torch.randn(16, 4, dim, device=device, dtype=torch.bfloat16)
    if num_blocks < 3:
        slots[:, num_blocks:3, :] = float("nan")
    q = torch.randn(dim, device=device, dtype=torch.bfloat16)
    w = torch.ones(dim, device=device, dtype=torch.bfloat16)
    ow = torch.randn(dim, device=device, dtype=torch.bfloat16) if has_onorm else None

    ref = attnres_route_torch(slots, q, w, num_blocks, 1e-5, output_norm_weight=ow)
    actual = attnres_route(slots, q, w, num_blocks, 1e-5, output_norm_weight=ow)
    torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [96, 128])
@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.05])
def test_rope_qk_norm_triton_matches_torch_cuda(head_dim, qk_norm, scale):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(7)
    device = torch.device("cuda")
    num_tokens, num_q, num_kv = 17, 16, 4
    q_size, kv_size = num_q * head_dim, num_kv * head_dim
    # Exercise strided views from a fused QKV tensor (the real ARLoopAttention layout),
    # including small activation magnitudes that expose bf16 vs fp32 RMSNorm eps.
    qkv = torch.randn(num_tokens, q_size + 2 * kv_size, device=device, dtype=torch.bfloat16) * scale
    qkv_orig = qkv.clone()
    q_ref, k_ref, v_before = qkv_orig.clone().split([q_size, kv_size, kv_size], dim=-1)
    q_tri, k_tri, v_tri = qkv.split([q_size, kv_size, kv_size], dim=-1)
    cos = torch.randn(num_tokens, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(num_tokens, head_dim // 2, device=device, dtype=torch.float32)

    q_expected, k_expected = rope_qk_norm_torch(
        q_ref.view(num_tokens, num_q, head_dim),
        k_ref.view(num_tokens, num_kv, head_dim),
        cos,
        sin,
        qk_norm=qk_norm,
    )
    q_actual, k_actual = rope_qk_norm_triton_(
        q_tri.view(num_tokens, num_q, head_dim),
        k_tri.view(num_tokens, num_kv, head_dim),
        cos,
        sin,
        qk_norm=qk_norm,
    )
    torch.testing.assert_close(q_actual, q_expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_actual, k_expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_tri, v_before)
    # Dispatcher must route to Triton on CUDA.
    q2, k2, _ = qkv_orig.clone().split([q_size, kv_size, kv_size], dim=-1)
    q_disp, k_disp = rope_qk_norm(
        q2.view(num_tokens, num_q, head_dim),
        k2.view(num_tokens, num_kv, head_dim),
        cos,
        sin,
        qk_norm=qk_norm,
    )
    torch.testing.assert_close(q_disp, q_expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_disp, k_expected, atol=2e-2, rtol=2e-2)


def test_arloop_batch_state_unpack_splits_live_spans_ignoring_padding():
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.models.arloop.model_state import _ARLoopBatchState

    padded_slots = torch.arange(4 * 3 * 8, dtype=torch.float32).reshape(4, 3, 8)
    padded_ve = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    spans = (
        LoopSpan(request_id="req-a", token_start=0, token_count=1, depth=0),
        LoopSpan(request_id="req-b", token_start=5, token_count=2, depth=0),
    )
    store: dict[str, dict[int, object]] = {}
    state = _ARLoopBatchState(
        slots=padded_slots,
        ve=padded_ve,
        spans=spans,
        states_by_request=store,
    )
    state.unpack()

    assert set(store) == {"req-a", "req-b"}
    assert list(store["req-a"]) == [0]
    assert list(store["req-b"]) == [5]
    torch.testing.assert_close(store["req-a"][0].slots, padded_slots[0:1])
    torch.testing.assert_close(store["req-a"][0].ve, padded_ve[0:1])
    torch.testing.assert_close(store["req-b"][5].slots, padded_slots[1:3])
    torch.testing.assert_close(store["req-b"][5].ve, padded_ve[1:3])
    # Cloned from padded scratch buffer so subsequent buffer reuse cannot corrupt stored states.
    padded_slots.zero_()
    padded_ve.zero_()
    assert store["req-b"][5].slots.sum().item() > 0
    assert store["req-b"][5].ve.sum().item() > 0


def test_plugin_register_does_not_eagerly_import_arloop_model():
    import subprocess
    import sys

    code = (
        "import sys; "
        "from vllm_rlt import plugin; "
        "plugin.register(); "
        "assert 'vllm_rlt.models.arloop.config' in sys.modules; "
        "assert 'vllm_rlt.models.arloop.model' not in sys.modules; "
        "assert 'vllm_rlt.models.arloop.model_state' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_loop_model_runner_arloop_core_receipt_contract(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.outputs import ModelRunnerOutput

    from vllm_rlt.core.loop_types import LoopOp, LoopSpan
    from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
    from vllm_rlt.worker.input_batch import LoopInputBuilder
    from vllm_rlt.worker.model_runner import GPUModelRunner, LoopModelRunner

    def _make_runner() -> LoopModelRunner:
        runner = object.__new__(LoopModelRunner)
        runner.model = SimpleNamespace(
            rlt_loop_ops=True,
            rlt_core_samples=True,
            rlt_core_fast_path=True,
            rlt_partition_core_variants=False,
        )
        runner._trace_steps = False
        runner._pending_loop_output = None
        runner._prefill_pipeline = False
        runner._decode_pipeline = False
        runner.fast_prefill = None
        runner._loop_states = {}
        runner._draft_states = {}
        runner._loop_cudagraph_manager = None
        runner._loop_input_builder = LoopInputBuilder()
        runner._coda_tail_moe = False
        runner.max_model_len = 128
        runner.max_num_reqs = 4
        runner.execute_model_state = "live"
        return runner

    def _make_output(span: LoopSpan) -> LoopSchedulerOutput:
        return LoopSchedulerOutput.for_step(LoopOp.CORE, (span,))

    sample_calls: list[object] = []

    def fake_submit(self, output, *args, **kwargs):
        return None

    def fake_super_sample(self, grammar_output):
        sample_calls.append(grammar_output)
        return ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[7]])

    monkeypatch.setattr(LoopModelRunner, "_submit_forward", fake_submit)
    monkeypatch.setattr(GPUModelRunner, "sample_tokens", fake_super_sample)

    # 1. Single-group terminal CORE returns MRv2's native receipt directly (no host sync merge).
    runner = _make_runner()
    terminal_span = LoopSpan("r1", 3, 1, depth=2, last_core=True, sample=True)
    assert runner.execute_model(_make_output(terminal_span)) is None
    assert sample_calls == [None]
    res = runner.sample_tokens(None)
    assert isinstance(res, ModelRunnerOutput) and not isinstance(res, LoopModelRunnerOutput)

    # 2. Non-terminal CORE clears execute_model_state and returns empty LoopModelRunnerOutput.
    sample_calls.clear()
    runner = _make_runner()
    mid_span = LoopSpan("r1", 3, 1, depth=1, last_core=False, sample=False)
    assert runner.execute_model(_make_output(mid_span)) is None
    assert runner.execute_model_state is None
    assert isinstance(runner._pending_loop_output, LoopModelRunnerOutput)
    assert runner._pending_loop_output.sampled_token_ids == [[]]
    assert sample_calls == []


@pytest.mark.parametrize("outcome", ["continue", "stop", "abort", "length"])
def test_arloop_async_decode_lookahead(scheduler_factory, outcome):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(
        async_scheduling=True,
        text_config=_arloop_text_config(loop_count=3),
    )
    requested = request(
        "a",
        max_tokens=2 if outcome == "length" else 3,
        stop_token_ids=[43] if outcome == "stop" else None,
    )
    scheduler.add_request(requested)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    assert list(requested.output_token_ids) == [42]

    for depth in range(2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    last = scheduler.schedule()
    assert last.op is LoopOp.CORE and last.spans[0].last_core and last.spans[0].sample
    assert requested.num_output_placeholders == 1

    lookahead = scheduler.schedule()
    if outcome == "length":
        assert lookahead.op is None
        assert complete(scheduler, last)[0].outputs[0].new_token_ids == [42]
        assert not scheduler.has_request("a")
        return

    assert lookahead.op is LoopOp.CORE and lookahead.spans[0].depth == 0
    assert lookahead.spans[0].token_start == 4 and lookahead.spans[0].input_token is None
    assert scheduler.schedule().op is None

    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, last, token=43)
    assert scheduler.has_request("a")
    if outcome == "abort":
        assert not outputs
    else:
        assert outputs[0].outputs[0].new_token_ids == [43]
        assert requested.num_computed_tokens == 4 and requested.num_output_placeholders == 0
    assert not complete(scheduler, lookahead)

    if outcome == "continue":
        nxt = scheduler.schedule()
        assert nxt.op is LoopOp.CORE and nxt.spans[0].depth == 1
        assert nxt.spans[0].token_start == 4
    else:
        assert not scheduler.has_request("a")
        assert scheduler.schedule().finished_req_ids == {"a"}


def test_arloop_async_lookahead_skips_single_loop(scheduler_factory):
    single = scheduler_factory(
        async_scheduling=True,
        text_config=_arloop_text_config(loop_count=1),
    )
    req_single = request("s", max_tokens=3)
    single.add_request(req_single)
    complete(single, single.schedule())
    decode = single.schedule()
    assert decode.op is LoopOp.CORE and decode.spans[0].last_core and decode.spans[0].sample
    assert single.schedule().op is None
