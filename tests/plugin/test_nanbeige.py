"""Nanbeige fixed-loop adapter: layout, state handoff, graph wiring, and parity."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from urllib.request import Request, urlopen

import pytest
import torch

from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

_PROMPT = [166100, 15369, 152443, 30325, 3289, 37802, 152389]
_MAX_TOKENS = 48


def test_loop_layout_nanbeige():
    config = SimpleNamespace(
        architecture="NanbeigeForCausalLM",
        hf_text_config=SimpleNamespace(num_loops=2),
    )
    layout = LoopLayout.from_model_config(config)
    assert layout == LoopLayout(2, False, False, False)
    assert layout.first_op is LoopOp.CORE
    assert layout.supports_prefill_wavefront is False
    assert layout.self_speculation is False


def test_loop_layout_nanbeige_defaults_to_one_loop():
    config = SimpleNamespace(
        architecture="NanbeigeForCausalLM",
        hf_text_config=SimpleNamespace(),
    )
    assert LoopLayout.from_model_config(config).num_loops == 1


def test_plugin_registers_nanbeige():
    from vllm.model_executor.models import ModelRegistry

    import vllm_rlt.plugin

    vllm_rlt.plugin.register()
    assert "NanbeigeForCausalLM" in ModelRegistry.get_supported_archs()


def test_adapter_exports_loop_contract():
    from vllm_rlt.models.nanbeige.model import LoopNanbeigeForCausalLM

    assert LoopNanbeigeForCausalLM.rlt_loop_ops is True
    assert LoopNanbeigeForCausalLM.rlt_core_samples is True
    assert LoopNanbeigeForCausalLM.rlt_core_fast_path is True


def test_nanbeige_model_state_uses_default_graph_capture():
    from vllm_rlt.models.nanbeige.model_state import LoopNanbeigeModelState
    from vllm_rlt.worker.cuda_graph import LoopGraphCapture

    state = object.__new__(LoopNanbeigeModelState)
    capture = state.create_loop_graph_capture(cast(Any, None), has_prefill_shapes=True)
    assert type(capture) is LoopGraphCapture
    assert capture.supports_piecewise is True
    assert capture.full_packed_decode is None
    assert capture.builder_persistent_attrs == ()
    assert callable(capture.full_metadata)


def test_adapter_import_preserves_host_sigterm_handler():
    code = (
        "import signal\n"
        "def handler(signum, frame):\n"
        "    pass\n"
        "signal.signal(signal.SIGTERM, handler)\n"
        "import vllm_rlt.models.nanbeige.model\n"
        "assert signal.getsignal(signal.SIGTERM) is handler\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def _make_adapter(layer):
    from vllm_rlt.models.nanbeige.model import LoopNanbeigeForCausalLM

    adapter = LoopNanbeigeForCausalLM.__new__(LoopNanbeigeForCausalLM)
    torch.nn.Module.__init__(adapter)
    adapter.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1),
        layers=(layer,),
        norm=lambda hidden, residual: (hidden * 2, None),
    )
    adapter.num_loops = 2
    adapter.skip_loop_final_norm = False
    adapter._compile_passes = False
    adapter._pass_fns = {0: None, 1: None}
    return adapter


def _execute_spans(adapter, spans, states, ids, positions):
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    token = loop_execution.set(step)
    try:
        return adapter(torch.tensor(ids), torch.tensor(positions))
    finally:
        loop_execution.reset(token)


def test_core_passes_handoff_state_per_request_and_depth():
    from vllm_rlt.models.nanbeige.model_state import _NanbeigeState

    def layer(positions, hidden, residual, depth):
        return hidden + 10 * (depth + 1), residual

    adapter = _make_adapter(layer)
    states: dict[str, dict[int, _NanbeigeState]] = {}
    a = LoopSpan("a", 4, 1, 0, prefill=True)
    b = LoopSpan("b", 2, 2, 0, prefill=True)

    first = _execute_spans(adapter, (b, a), states, [1, 2, 3], [2, 3, 4])
    assert first.flatten().tolist() == [22, 24, 26]
    assert states["a"][4].hidden_states.flatten().tolist() == [26]
    assert states["b"][2].hidden_states.flatten().tolist() == [22, 24]
    first.zero_()  # The continuation must not borrow the full batch's storage.

    # Change physical row order; cached state, not the new IDs, feeds depth 1.
    terminal = tuple(replace(span, depth=1, last_core=True) for span in (a, b))
    final = _execute_spans(adapter, terminal, states, [90, 80, 70], [4, 2, 3])
    assert final.flatten().tolist() == [92, 84, 88]
    assert states == {"a": {}, "b": {}}


def test_depth0_pads_rows_and_stores_only_live_state():
    from vllm_rlt.models.nanbeige.model_state import _NanbeigeState

    seen_widths = []

    def layer(positions, hidden, residual, depth):
        seen_widths.append(hidden.shape[0])
        return hidden + 1, residual

    adapter = _make_adapter(layer)
    states: dict[str, dict[int, _NanbeigeState]] = {}
    span = LoopSpan("a", 0, 2, 0, prefill=True)
    out = _execute_spans(adapter, (span,), states, [1, 2, 0, 0], [0, 1, 0, 0])
    assert seen_widths == [4]
    assert out.shape[0] == 4
    assert states["a"][0].hidden_states.flatten().tolist() == [4, 6]


def test_core_dispatch_rejects_mixed_depths():
    def layer(positions, hidden, residual, depth):
        return hidden, residual

    adapter = _make_adapter(layer)
    spans = (LoopSpan("a", 0, 1, 0), LoopSpan("b", 1, 1, 1))
    with pytest.raises(ValueError, match="single loop depth"):
        _execute_spans(adapter, spans, {}, [1, 2], [0, 1])


def test_graph_execution_uses_op_depth_variant_and_default_mode(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    calls = []

    class FakeGraphs:
        def mode_for(self, step):
            return CUDAGraphMode.FULL

        def run(self, variant, step, function, *inputs, **kwargs):
            calls.append((variant, kwargs["mode"], kwargs["positions_index"]))
            return function(*inputs), True

    def layer(positions, hidden, residual, depth):
        return hidden + depth, residual

    adapter = _make_adapter(layer)
    step = LoopExecution(LoopOp.CORE, (), {}, {})
    step.ordered_spans = (LoopSpan("a", 0, 1, 0, prefill=True),)
    step.cudagraph_manager = cast(Any, FakeGraphs())
    token = loop_execution.set(step)
    try:
        out = adapter(torch.tensor([1]), torch.tensor([0]))
    finally:
        loop_execution.reset(token)
    assert calls == [((LoopOp.CORE, 0), CUDAGraphMode.FULL, 3)]
    assert out.flatten().tolist() == [2]


def test_disabled_compilation_uses_eager_path(monkeypatch):
    from vllm_rlt.models.nanbeige import model as nanbeige_model

    adapter = _make_adapter(lambda positions, hidden, residual, depth: (hidden + depth, residual))
    monkeypatch.setattr(
        nanbeige_model.torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile called")),
    )
    assert adapter._get_pass_fn(0) is None
    assert adapter._get_pass_fn(1) is None
    out = adapter(torch.tensor([1]), torch.tensor([0]))
    assert out.flatten().tolist() == [6]


def test_enabled_compilation_caches_one_pass_per_depth(monkeypatch):
    from vllm_rlt.models.nanbeige import model as nanbeige_model

    adapter = _make_adapter(lambda positions, hidden, residual, depth: (hidden + depth, residual))
    adapter._compile_passes = True
    adapter._pass_fns = {}
    compiled_callables = []

    def fake_compile(fn, dynamic):
        assert dynamic is True
        compiled_callables.append(fn)

        def compiled(positions, hidden_states):
            return fn(positions, hidden_states)

        return compiled

    monkeypatch.setattr(nanbeige_model.torch, "compile", fake_compile)
    first = adapter._get_pass_fn(0)
    assert first is not None and first is adapter._get_pass_fn(0)
    second = adapter._get_pass_fn(1)
    assert second is not None and second is adapter._get_pass_fn(1)
    assert len(compiled_callables) == 2
    assert [call.func for call in compiled_callables] == [
        adapter._run_pass_eager,
        adapter._run_pass_eager,
    ]
    assert [call.keywords for call in compiled_callables] == [{"depth": 0}, {"depth": 1}]
    assert first(torch.tensor([0]), torch.tensor([1])).flatten().tolist() == [2]
    assert second(torch.tensor([0]), torch.tensor([1])).flatten().tolist() == [4]


def _serve(endpoint, model, max_tokens):
    payload = {
        "model": model,
        "prompt": _PROMPT,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    request = Request(
        endpoint + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["token_ids"]


@pytest.fixture
def nanbeige_service():
    endpoint = os.environ.get("RLT_NANBEIGE_PLUGIN_URL")
    if not endpoint:
        pytest.skip("set RLT_NANBEIGE_PLUGIN_URL to a running Nanbeige RLT service")
    return endpoint.rstrip("/"), os.environ.get("RLT_NANBEIGE_MODEL", "nanbeige")


def test_fixed_loop_matches_reference(nanbeige_service):
    endpoint, model = nanbeige_service
    reference_csv = os.environ.get("RLT_NANBEIGE_REFERENCE_TOKENS")
    if reference_csv:
        expected = [int(token) for token in reference_csv.split(",")]
    else:
        plain = os.environ.get("RLT_NANBEIGE_PLAIN_URL")
        if not plain:
            pytest.skip("set RLT_NANBEIGE_REFERENCE_TOKENS or RLT_NANBEIGE_PLAIN_URL")
        expected = _serve(plain.rstrip("/"), model, _MAX_TOKENS)
    candidate = _serve(endpoint, model, _MAX_TOKENS)
    assert len(candidate) == _MAX_TOKENS
    assert candidate == expected
