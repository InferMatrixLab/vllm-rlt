import json
import sys
from types import SimpleNamespace

import pytest

from vllm_rlt.core.loop_types import LoopLayout


def test_ouro_config_registers_lazily_and_loads_without_trust_remote_code(tmp_path):
    pytest.importorskip("vllm")
    from transformers import AutoConfig

    from vllm_rlt.models.ouro.config import OuroConfig
    from vllm_rlt.plugin import register

    ouro_module = sys.modules.pop("vllm_rlt.models.ouro.model", None)
    try:
        register()
        assert "vllm_rlt.models.ouro.model" not in sys.modules
    finally:
        if ouro_module is not None:
            sys.modules["vllm_rlt.models.ouro.model"] = ouro_module

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OuroForCausalLM"],
                "auto_map": {"AutoConfig": "configuration_ouro.OuroConfig"},
                "model_type": "ouro",
                "total_ut_steps": 4,
                "early_exit_threshold": 0.75,
            }
        )
    )
    cfg = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(cfg, OuroConfig)
    assert (cfg.total_ut_steps, cfg.early_exit_threshold, cfg.sliding_window) == (4, 0.75, None)
    assert LoopLayout.from_model_config(
        SimpleNamespace(architecture=cfg.architectures[0], hf_text_config=cfg)
    ) == LoopLayout(
        4,
        False,
        False,
        True,
        early_exit=True,
        prefer_running_core=True,
        full_input_admission=True,
        async_core_lookahead=True,
        self_speculation=True,
    )
    assert (
        OuroConfig(rope_parameters={"rope_type": "default", "rope_theta": 500000.0}).rope_theta
        == 500000.0
    )
    with pytest.raises(ValueError, match="total_ut_steps"):
        OuroConfig(total_ut_steps=0)


@pytest.mark.parametrize(
    "params",
    [
        {"rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000.0}},
        {"rope_scaling": {"type": "linear", "factor": 2.0}, "rope_theta": 500000.0},
    ],
    ids=["rope_parameters", "legacy_rope_scaling"],
)
def test_ouro_config_preserves_rope_scaling_on_round_trip(tmp_path, params):
    from vllm_rlt.models.ouro.config import OuroConfig

    config = OuroConfig(**params)
    config.save_pretrained(tmp_path)
    for cfg in (config, OuroConfig.from_pretrained(tmp_path)):
        assert cfg.rope_parameters["rope_type"] == "linear"
        assert cfg.rope_parameters["factor"] == 2.0
        assert cfg.rope_parameters["rope_theta"] == cfg.rope_theta == 500000.0
