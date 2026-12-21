"""Nanbeige fixed-loop adapter: layout wiring, registry, and parity hooks."""

import json
import os
from urllib.request import Request, urlopen

import pytest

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
