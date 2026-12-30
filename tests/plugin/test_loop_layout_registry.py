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
            LoopLayout(3, False, False, False),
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
            ),
        ),
        (
            "Inkling2LoopForConditionalGeneration",
            {"num_loop_passes": 3, "loop_config": {"is_varloop": False}},
            LoopLayout(
                3, True, True, False, self_speculation=True, supports_prefill_wavefront=True
            ),
        ),
        (
            "Inkling2LoopForConditionalGeneration",
            {"num_loop_passes": 3, "loop_config": {"is_varloop": True}},
            LoopLayout(3, True, True, True, self_speculation=True, supports_prefill_wavefront=True),
        ),
        (LOOPED_QWEN_ARCH, {"looped_qwen": {"num_passes": 1}}, LoopLayout(1, True, True, False)),
        (LOOPED_QWEN_ARCH, {"looped_qwen": {"num_passes": 3}}, LoopLayout(3, True, True, True)),
    ],
)
def test_checkpoint_layout(architecture, fields, expected):
    config = SimpleNamespace(architecture=architecture, hf_text_config=SimpleNamespace(**fields))
    assert LoopLayout.from_model_config(config) == expected


def test_loop_layout_positional_compatibility():
    # Positional arguments from existing adapters must retain exact field meaning.
    layout = LoopLayout(3, True, True, False, False, False, True, False, False, True)
    assert layout.prefer_running_core is True
    assert layout.full_input_admission is False
    assert layout.supports_multimodal is False
    assert layout.supports_prefill_wavefront is True


@pytest.mark.parametrize(
    "architecture",
    [
        "LoopedQwen4ExpForCausalLM",
        "LoopedQwen4ExpForConditionalGeneration",
        "LoopedQwen4MoeForCausalLM",
        "LoopedQwen4MoeForConditionalGeneration",
    ],
)
@pytest.mark.parametrize(
    "passes,control_t1,expected_loops", [(3, False, 3), (5, False, 5), (3, True, 1)]
)
def test_looped_qwen4_aliases_resolve_fixed_depth_checkpoint(
    architecture, passes, control_t1, expected_loops
):
    config = SimpleNamespace(
        architecture=architecture,
        hf_overrides={"looped_qwen": {"num_passes": passes, "control_t1": control_t1}},
    )
    assert LoopLayout.from_model_config(config) == LoopLayout(expected_loops, True, True, False)


def test_deployment_capability_combinations(scheduler_config_factory):
    from vllm_rlt.config import (
        LoopRuntimeConfig,
        block_speculation_error,
        supports_block_speculation,
        supports_prefill_wavefront,
    )

    # Inkling supports prefill wavefront on single GPU with per-pass KV, not shared KV or TP>1.
    cfg_ink, _ = scheduler_config_factory()
    opts_default = LoopRuntimeConfig()
    assert supports_prefill_wavefront(cfg_ink, opts_default)
    cfg_ink_shared, _ = scheduler_config_factory(shared_kv=True)
    assert not supports_prefill_wavefront(cfg_ink_shared, opts_default)
    cfg_ink.parallel_config.tensor_parallel_size = 2
    assert not supports_prefill_wavefront(cfg_ink, opts_default)

    # Non-Inkling layouts (Ouro, Dory, Looped Qwen4) do not advertise prefill wavefront.
    cfg_ouro, _ = scheduler_config_factory(ouro=True)
    assert not supports_prefill_wavefront(cfg_ouro, opts_default)

    # Block speculation eligibility shares one deployment check.
    opts_k2 = LoopRuntimeConfig(self_speculation=True, speculative_tokens=2)
    assert block_speculation_error(cfg_ouro) is None
    assert supports_block_speculation(cfg_ouro, opts_k2)
    cfg_ouro.parallel_config.tensor_parallel_size = 2
    assert block_speculation_error(cfg_ouro) is not None
    assert not supports_block_speculation(cfg_ouro, opts_k2)


def test_ouro_k1_rejected_at_startup_and_k2_falls_back_per_request(scheduler_factory):
    from tests.plugin._scheduler_helpers import complete, request

    with pytest.raises(ValueError, match="self-speculation"):
        scheduler_factory(ouro=True, speculate=True)

    s = scheduler_factory(
        ouro=True, speculate=True, additional_config={"rlt_speculative_tokens": 2}
    )
    s.add_request(request("adaptive", threshold=0.5, max_tokens=4))
    s.add_request(request("single", loops=1, max_tokens=4))
    s.add_request(request("fixed", loops=4, max_tokens=4))
    for _ in range(4):
        complete(s, s.schedule())
    decode = s.schedule()
    by_id = {sp.request_id: sp for sp in decode.spans}
    assert by_id["adaptive"].block_start is None and not by_id["adaptive"].propose_draft
    assert by_id["single"].block_start is None and not by_id["single"].propose_draft
    assert by_id["fixed"].block_start is not None and by_id["fixed"].propose_draft


def test_custom_fixed_depth_layout_schedules_without_model_branches(scheduler_factory):
    from tests.plugin._scheduler_helpers import complete, request
    from vllm_rlt.core.loop_types import LoopOp

    register_loop_layout(
        "CustomFixedLoopForCausalLM",
        lambda mc: LoopLayout(mc.hf_text_config.passes, True, True, False),
    )
    s = scheduler_factory(
        architecture="CustomFixedLoopForCausalLM",
        text_config=SimpleNamespace(model_type="custom_fixed", passes=2),
    )
    assert not s._mixed_prefill_core and not s._packed_cross_depth_decode
    s.add_request(request("c1", prompt=[1, 2], max_tokens=2))
    ops = []
    while s.has_requests():
        plan = s.schedule()
        if plan.op is not None:
            ops.append(plan.op)
        complete(s, plan)
    assert ops == [
        LoopOp.PRELUDE,
        LoopOp.CORE,
        LoopOp.CORE,
        LoopOp.CODA,
        LoopOp.PRELUDE,
        LoopOp.CORE,
        LoopOp.CORE,
        LoopOp.CODA,
    ]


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
                assert registered.keys() == LOOP_MODELS.keys()
                assert LOOP_MODELS.keys() == builders.keys()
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
