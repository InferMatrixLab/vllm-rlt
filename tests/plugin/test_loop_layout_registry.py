"""Contract tests for architecture selection and adapter registration."""

import json
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

from vllm_rlt.core.loop_types import LoopLayout, register_loop_layout
from vllm_rlt.models.looped_qwen35.config import LOOPED_QWEN_ARCH


@pytest.mark.parametrize(
    "architecture,fields,expected",
    [
        ("ARLoopForCausalLM", {"loop_count": 1}, LoopLayout(1, False, False, False)),
        (
            "ARLoopForCausalLM",
            {"loop_count": 3},
            LoopLayout(3, False, False, False, async_core_lookahead=True),
        ),
        (
            "OuroForCausalLM",
            {"total_ut_steps": 4},
            LoopLayout(
                4,
                False,
                False,
                True,
                early_exit=True,
                self_speculation=True,
                prefer_running_core=True,
                full_input_admission=True,
                async_core_lookahead=True,
            ),
        ),
        (
            "Inkling2LoopForConditionalGeneration",
            {"num_loop_passes": 3, "loop_config": {"is_varloop": False}},
            LoopLayout(
                3, True, True, False, self_speculation=True, supports_early_decode_core=True
            ),
        ),
        (
            "Inkling2LoopForConditionalGeneration",
            {"num_loop_passes": 3, "loop_config": {"is_varloop": True}},
            LoopLayout(3, True, True, True, self_speculation=True, supports_early_decode_core=True),
        ),
        (LOOPED_QWEN_ARCH, {"looped_qwen": {"num_passes": 1}}, LoopLayout(1, True, True, False)),
        (LOOPED_QWEN_ARCH, {"looped_qwen": {"num_passes": 3}}, LoopLayout(3, True, True, True)),
    ],
)
def test_checkpoint_layout(architecture, fields, expected):
    config = SimpleNamespace(architecture=architecture, hf_text_config=SimpleNamespace(**fields))
    assert LoopLayout.from_model_config(config) == expected


@pytest.mark.parametrize("inputs", [0, 2])
@pytest.mark.parametrize("outputs", [0, 3])
def test_dory_stages_are_independent(inputs, outputs):
    config = SimpleNamespace(
        architecture="DoryForCausalLM",
        hf_text_config=SimpleNamespace(
            n_recurrent_loops=4, n_input_layers=inputs, n_output_layers=outputs
        ),
    )
    assert LoopLayout.from_model_config(config) == LoopLayout(4, inputs > 0, outputs > 0, False)


def test_same_architecture_resolves_each_checkpoint(tmp_path):
    for passes in (1, 6):
        path = tmp_path / f"checkpoint-{passes}.json"
        path.write_text(json.dumps({"looped_qwen": {"num_passes": passes}}))
        config = SimpleNamespace(
            architecture=LOOPED_QWEN_ARCH,
            hf_config_path=path,
            hf_overrides={"looped_qwen": {"ckpt_path": "zero"}},
        )
        assert LoopLayout.from_model_config(config) == LoopLayout(passes, True, True, passes > 1)


def test_selected_architecture_overrides_qwen_candidates():
    base = "Qwen3_5ForConditionalGeneration"
    config = SimpleNamespace(
        architecture=LOOPED_QWEN_ARCH,
        architectures=[base, LOOPED_QWEN_ARCH],
        hf_config=SimpleNamespace(architectures=[base]),
        hf_text_config=SimpleNamespace(model_type="qwen3_5_text", looped_qwen={"num_passes": 2}),
    )
    assert LoopLayout.from_model_config(config) == LoopLayout(2, True, True, True)
    config.architecture = base
    with pytest.raises(ValueError, match=base):
        LoopLayout.from_model_config(config)


@pytest.mark.parametrize(
    "fields", [{}, {"architecture": None}, {"architecture": ""}, {"architecture": " "}]
)
def test_missing_architecture_does_not_use_candidate_lists(fields):
    config = SimpleNamespace(
        **fields,
        architectures=[LOOPED_QWEN_ARCH],
        hf_config=SimpleNamespace(architectures=[LOOPED_QWEN_ARCH]),
    )
    with pytest.raises(ValueError, match="Missing or invalid model architecture"):
        LoopLayout.from_model_config(config)


def test_unknown_architecture_with_inkling_fields_is_rejected():
    config = SimpleNamespace(
        architecture="UnknownForCausalLM",
        hf_text_config=SimpleNamespace(
            model_type="inkling2_model", num_loop_passes=3, loop_config={"is_varloop": True}
        ),
    )
    with pytest.raises(ValueError, match="UnknownForCausalLM"):
        LoopLayout.from_model_config(config)


def test_custom_builder_receives_full_config_and_cannot_be_replaced():
    config = SimpleNamespace(architecture="CustomForCausalLM", passes=5)

    def build(model_config):
        assert model_config is config
        return LoopLayout(model_config.passes, True, False, False)

    register_loop_layout(config.architecture, build)
    register_loop_layout(config.architecture, build)
    with pytest.raises(ValueError, match=config.architecture):
        register_loop_layout(config.architecture, lambda _: LoopLayout(1, False, False, False))
    assert LoopLayout.from_model_config(config) == LoopLayout(5, True, False, False)


@pytest.mark.parametrize("error", [KeyError("missing field"), ValueError("invalid depth")])
def test_builder_errors_propagate(error):
    def fail(model_config):
        raise error

    register_loop_layout("BrokenForCausalLM", fail)
    with pytest.raises(type(error)) as exc:
        LoopLayout.from_model_config(SimpleNamespace(architecture="BrokenForCausalLM"))
    assert exc.value is error


def test_plugin_registers_matching_models_and_layouts():
    pytest.importorskip("vllm")
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""\
                from unittest.mock import patch
                from vllm.model_executor.models import ModelRegistry
                from vllm_rlt.core import loop_types
                from vllm_rlt.plugin import LOOP_MODELS, register

                loop_types._LOOP_LAYOUT_BUILDERS.clear()
                with patch.object(ModelRegistry, "register_model") as register_model:
                    register()
                    register()
                assert register_model.call_count == 2 * len(LOOP_MODELS)
                registered = dict(call.args for call in register_model.call_args_list)
                builders = loop_types._LOOP_LAYOUT_BUILDERS
                assert LOOP_MODELS
                assert registered.keys() == LOOP_MODELS.keys() == builders.keys()
                for architecture, (path, builder) in LOOP_MODELS.items():
                    assert registered[architecture] == path
                    assert builders[architecture] is builder
            """),
        ],
        check=True,
        timeout=90,
    )


def test_layout_registration_is_lightweight():
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""\
                import sys
                from types import SimpleNamespace
                import vllm_rlt.plugin

                heavy = {"torch", "transformers", "vllm"}
                assert heavy.isdisjoint(sys.modules)
                vllm_rlt.plugin.register_loop_layouts()
                assert heavy.isdisjoint(sys.modules)

                from vllm_rlt.core.loop_types import LoopLayout
                config = SimpleNamespace(
                    architecture="ARLoopForCausalLM", hf_text_config=SimpleNamespace(loop_count=2)
                )
                assert LoopLayout.from_model_config(config).num_loops == 2
                assert heavy.isdisjoint(sys.modules)
            """),
        ],
        check=True,
        timeout=30,
    )
