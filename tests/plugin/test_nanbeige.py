"""Nanbeige fixed-loop adapter: layout wiring, registry, and parity hooks."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request, urlopen

import pytest
import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

_PROMPT = [166100, 15369, 152443, 30325, 3289, 37802, 152389]
_MAX_TOKENS = 48


def test_loop_layout_nanbeige():
    from vllm_rlt.core.loop_types import LoopLayout

    class Text:
        model_type = "nanbeige"
        num_loops = 2

    class ModelConfig:
        hf_text_config = Text()

    layout = LoopLayout.from_model_config(ModelConfig())
    assert layout.num_loops == 2
    assert not layout.has_prelude
    assert not layout.has_coda
    assert not layout.variable_depth
    assert not layout.early_exit


def test_loop_layout_nanbeige_defaults_to_one_loop():
    from vllm_rlt.core.loop_types import LoopLayout

    class Text:
        model_type = "nanbeige"

    class ModelConfig:
        hf_text_config = Text()

    assert LoopLayout.from_model_config(ModelConfig()).num_loops == 1


def test_plugin_registers_nanbeige():
    from vllm.model_executor.models import ModelRegistry

    import vllm_rlt.plugin

    vllm_rlt.plugin.register()
    assert "NanbeigeForCausalLM" in ModelRegistry.get_supported_archs()


def test_adapter_exports_loop_contract():
    from vllm_rlt.models.nanbeige import LoopNanbeigeForCausalLM

    assert LoopNanbeigeForCausalLM.rlt_loop_ops is True
    assert LoopNanbeigeForCausalLM.rlt_core_samples is True


def test_nanbeige_graph_capture_protocol_defaults():
    from vllm_rlt.models.nanbeige import _NanbeigeGraphCapture

    capture = _NanbeigeGraphCapture(None, None)
    assert capture.supports_piecewise is True
    assert capture.full_packed_decode is None


def test_adapter_import_preserves_host_sigterm_handler():
    import subprocess
    import sys

    code = (
        "import signal\n"
        "def handler(signum, frame):\n"
        "    pass\n"
        "signal.signal(signal.SIGTERM, handler)\n"
        "import vllm_rlt.models.nanbeige\n"
        "assert signal.getsignal(signal.SIGTERM) is handler\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def _make_adapter(layer):
    from vllm_rlt.models.nanbeige import LoopNanbeigeForCausalLM

    adapter = LoopNanbeigeForCausalLM.__new__(LoopNanbeigeForCausalLM)
    torch.nn.Module.__init__(adapter)
    adapter.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1),
        layers=(layer,),
        norm=lambda hidden: hidden * 2,
    )
    adapter.skip_loop_final_norm = False
    adapter.num_loops = 1
    adapter._pass_fns = {0: None, 1: None}
    adapter._coda_enabled = False
    return adapter


def _execute_spans(adapter, spans, states, ids, positions):
    step = LoopExecution(LoopOp.CORE, spans, states, {})
    step.ordered_spans = spans
    current = loop_execution.set(step)
    try:
        return adapter(torch.tensor(ids), torch.tensor(positions))
    finally:
        loop_execution.reset(current)


def test_uniform_batch_reuses_each_requests_state_at_the_next_depth(monkeypatch):
    from vllm_rlt.models import nanbeige

    get_context = Mock(side_effect=AssertionError("uniform batch must not mask slots"))
    monkeypatch.setattr(nanbeige, "get_forward_context", get_context)
    layer = Mock(side_effect=lambda positions, hidden, depth: hidden + 10 * (depth + 1))
    adapter = _make_adapter(layer)
    states = {}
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
    assert [call.args[2] for call in layer.call_args_list] == [0, 1]
    layer.forward_mixed.assert_not_called()
    get_context.assert_not_called()


@pytest.mark.parametrize(
    ("second_depth", "positions", "expected_groups"),
    [
        (1, [0, 1, 4], [(0, [0, 1], [0, 1, -1]), (1, [2], [-1, -1, 2])]),
        (0, [0, 1, 4, 0], [(0, [0, 1, 2], [0, 1, 2, -1])]),
    ],
    ids=["mixed-depth", "uncovered-row"],
)
def test_nonuniform_or_incomplete_batch_keeps_masked_attention(
    monkeypatch, second_depth, positions, expected_groups
):
    from vllm_rlt.models import nanbeige

    slots = {"attention": torch.arange(len(positions))}
    monkeypatch.setattr(
        nanbeige, "get_forward_context", lambda: SimpleNamespace(slot_mapping=slots)
    )
    layer = Mock()
    layer.forward_mixed.side_effect = lambda positions, hidden, groups: hidden
    spans = (LoopSpan("a", 0, 2, 0), LoopSpan("b", 4, 1, second_depth))
    _execute_spans(_make_adapter(layer), spans, {}, [1, 2, 3], positions)

    layer.assert_not_called()
    layer.forward_mixed.assert_called_once()
    groups = layer.forward_mixed.call_args.args[2]
    assert [(d, rows.tolist(), masks["attention"].tolist()) for d, rows, masks in groups] == (
        expected_groups
    )
    assert slots["attention"].tolist() == list(range(len(positions)))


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
