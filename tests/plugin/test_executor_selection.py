"""Exercise the actual CLI, model config hook and vLLM executor factory on CPU."""

import sys
from contextvars import Context
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("vllm")

from vllm.config import ParallelConfig, VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_rlt.entrypoints import auto_executor
from vllm_rlt.entrypoints.cli import main
from vllm_rlt.plugin import LOOP_MODELS
from vllm_rlt.worker import multiproc_executor
from vllm_rlt.worker.multiproc_executor import LoopMultiprocExecutor

ARCH = "Inkling2LoopForConditionalGeneration"


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(
        multiproc_executor, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    # Skip model loading and GPU discovery. Use native config properties and hook dispatch.
    cfg = object.__new__(VllmConfig)
    cfg.model_config = SimpleNamespace(
        architecture=ARCH,
        runner_type="generate",
        multimodal_config=None,
        is_hybrid=False,
        convert_type="none",
    )
    cfg.device_config = SimpleNamespace(device_type="cuda")
    cfg.observability_config = SimpleNamespace(enable_logging_iteration_details=False)
    cfg.scheduler_config = SimpleNamespace(
        scheduler_cls="vllm_rlt.core.async_scheduler.LoopAsyncScheduler",
        async_scheduling=True,
        async_scheduling_depth=2,
    )
    cfg.parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
    )
    cfg.lora_config = cfg.speculative_config = None
    cfg.kv_transfer_config = cfg.ec_transfer_config = None
    cfg.additional_config = {}
    with patch.dict(MODELS_CONFIG_MAP):
        for architecture in LOOP_MODELS:
            MODELS_CONFIG_MAP.pop(architecture, None)
        yield cfg


@pytest.mark.parametrize(
    "backend,expected",
    [
        (None, LoopMultiprocExecutor),
        ("mp", MultiprocExecutor),
        (
            "vllm_rlt.worker.multiproc_executor.LoopMultiprocExecutor",
            LoopMultiprocExecutor,
        ),
    ],
)
def test_cli_executor_precedence(config, backend, expected, monkeypatch):
    def check(args):
        args.model = args.model_tag
        parsed = AsyncEngineArgs.from_cli_args(args)
        assert parsed.distributed_executor_backend == backend
        config.parallel_config = ParallelConfig(
            tensor_parallel_size=parsed.tensor_parallel_size,
            distributed_executor_backend=parsed.distributed_executor_backend,
            worker_cls=parsed.worker_cls,
        )
        config.scheduler_config.scheduler_cls = parsed.scheduler_cls
        config.scheduler_config.async_scheduling = parsed.async_scheduling
        config.additional_config = parsed.additional_config
        config.try_verify_and_update_config()
        assert Executor.get_class(config) is expected
        assert config.additional_config == {}

    argv = ["vllm-rlt", "serve", ".", "--tensor-parallel-size", "2"]
    if backend:
        argv.extend(["--distributed-executor-backend", backend])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(ServeSubcommand, "cmd", staticmethod(check))
    main()


@pytest.mark.parametrize("architecture", LOOP_MODELS)
def test_all_loop_adapters_share_executor_selection(config, architecture):
    config.model_config.architecture = architecture
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is LoopMultiprocExecutor


def test_new_adapter_needs_no_executor_whitelist(config, monkeypatch):
    name = "TestLoopForCausalLM"
    monkeypatch.setitem(LOOP_MODELS, name, "other:TestLoop")
    config.model_config.architecture = name
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is LoopMultiprocExecutor


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_config.architecture", "NonLoopForCausalLM"),
        ("scheduler_config.scheduler_cls", "custom.Scheduler"),
        ("scheduler_config.async_scheduling", False),
        ("scheduler_config.async_scheduling_depth", 1),
        ("parallel_config.worker_cls", "custom.Worker"),
        ("parallel_config.tensor_parallel_size", 1),
        ("parallel_config.nnodes", 2),
        ("parallel_config.data_parallel_size", 2),
        ("parallel_config.enable_fault_tolerance", True),
    ],
)
def test_ineligible_launch_keeps_native_mp(config, field, value):
    group, _, name = field.rpartition(".")
    setattr(getattr(config, group), name, value)
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor


@pytest.mark.parametrize("axis", ["pipeline_parallel_size", "prefill_context_parallel_size"])
def test_only_one_local_tp_group(config, axis):
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        worker_cls=config.parallel_config.worker_cls,
        **{axis: 2},
    )
    assert config.parallel_config.world_size == 4
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor


def test_non_cuda_platform_keeps_mp(config, monkeypatch):
    monkeypatch.setattr(multiproc_executor.current_platform, "is_cuda", lambda: False)
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor


@pytest.mark.parametrize(
    "field,value",
    [
        ("parallel_config.worker_extension_cls", "other.Extension"),
        ("parallel_config.decode_context_parallel_size", 2),
        ("parallel_config.enable_expert_parallel", True),
        ("parallel_config.enable_dbo", True),
        ("kv_transfer_config", object()),
        ("ec_transfer_config", object()),
        ("speculative_config", object()),
        ("additional_config", {"rlt_self_speculation": True}),
        ("lora_config", object()),
    ],
)
def test_capabilities_alone_do_not_disable_selection(config, field, value):
    group, _, name = field.rpartition(".")
    setattr(getattr(config, group) if group else config, name, value)
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is LoopMultiprocExecutor


@pytest.mark.parametrize("backend", ["ray", "uni", "external_launcher", "other.Executor"])
def test_native_resolution_wins(config, backend):
    config.parallel_config.distributed_executor_backend = backend
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert config.parallel_config.distributed_executor_backend == backend


@pytest.mark.parametrize("owner", [ARCH, "OuroForCausalLM"])
def test_existing_hook_is_preserved(config, monkeypatch, owner):
    monkeypatch.setitem(MODELS_CONFIG_MAP, owner, VerifyAndUpdateConfig)
    with (
        patch.object(auto_executor.logger, "info_once") as info,
        patch.object(auto_executor.logger, "debug_once") as debug,
        auto_executor.executor_selection(None),
    ):
        config.try_verify_and_update_config()
    info.assert_not_called()
    debug.assert_called_once()
    assert owner in debug.call_args.args
    assert MODELS_CONFIG_MAP[owner] is VerifyAndUpdateConfig
    expected = MultiprocExecutor if owner == ARCH else LoopMultiprocExecutor
    assert Executor.get_class(config) is expected


def test_failed_hook_install_rolls_back_only_local_registrations(config, monkeypatch):
    monkeypatch.setitem(MODELS_CONFIG_MAP, ARCH, auto_executor._LoopExecutorConfig)
    install = auto_executor.register_model_config

    def fail_later(architecture, hook):
        if len(MODELS_CONFIG_MAP.keys() & LOOP_MODELS.keys()) > 1:
            raise RuntimeError("registration failed")
        install(architecture, hook)

    monkeypatch.setattr(auto_executor, "register_model_config", fail_later)
    with (
        pytest.raises(RuntimeError, match="registration failed"),
        auto_executor.executor_selection(None),
    ):
        pytest.fail("launch must not start")
    assert MODELS_CONFIG_MAP.keys() & LOOP_MODELS.keys() == {ARCH}
    assert MODELS_CONFIG_MAP[ARCH] is auto_executor._LoopExecutorConfig


def test_launch_scope_ends_on_error(config):
    with pytest.raises(RuntimeError, match="aborted"), auto_executor.executor_selection(None):
        raise RuntimeError("aborted")
    assert MODELS_CONFIG_MAP.keys().isdisjoint(LOOP_MODELS)
    config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor


def test_overlapping_launches_release_only_their_own_hooks(config):
    # Independent contexts may finish out of order in one API process.
    other = Context()
    second = auto_executor.executor_selection(None)
    with auto_executor.executor_selection(None):
        other.run(second.__enter__)
    try:
        config.try_verify_and_update_config()
        assert Executor.get_class(config) is MultiprocExecutor
        # vLLM marks each model config as verified after its first invocation.
        config.model_config.config_updated = False
        other.run(config.try_verify_and_update_config)
        assert Executor.get_class(config) is LoopMultiprocExecutor
        MODELS_CONFIG_MAP[ARCH] = VerifyAndUpdateConfig
    finally:
        other.run(second.__exit__, None, None, None)
    assert MODELS_CONFIG_MAP[ARCH] is VerifyAndUpdateConfig
    assert MODELS_CONFIG_MAP.keys() & LOOP_MODELS.keys() == {ARCH}


def test_native_gpu_timing_keeps_mp(config, monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True)
    config.observability_config.enable_logging_iteration_details = True
    assert config.gpu_iteration_timing
    with auto_executor.executor_selection(None):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor
    assert config.gpu_iteration_timing


def test_explicit_mp_after_implicit_launch(config):
    with auto_executor.executor_selection(None), auto_executor.executor_selection("mp"):
        config.try_verify_and_update_config()
    assert Executor.get_class(config) is MultiprocExecutor
