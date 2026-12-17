"""Huginn's runtime guards: refused options, request limits and the planned spans."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.plugin._huginn_helpers import (
    huginn_request,
    huginn_scheduler_config,
    make_huginn_scheduler,
)
from tests.plugin._scheduler_helpers import CODA, CORE, PRE, complete

ROOT = Path(__file__).resolve().parents[2]
CONFIG_JSON = ROOT / "tests" / "fixtures" / "huginn_raven_config.json"


def _set(section, name, value):
    def mutate(config):
        setattr(getattr(config, section) if section else config, name, value)

    return mutate


def _option(name, value):
    def mutate(config):
        config.additional_config[name] = value

    return mutate


def _depth(depth, allow=False):
    def mutate(config):
        config.model_config.hf_text_config.mean_recurrence = depth
        if allow:
            config.additional_config["huginn_allow_test_depth"] = True

    return mutate


def _graphs(name):
    def mutate(config):
        from vllm.config.compilation import CUDAGraphMode

        config.compilation_config.cudagraph_mode = CUDAGraphMode[name]

    return mutate


def _dtype(name):
    def mutate(config):
        import torch

        config.model_config.dtype = getattr(torch, name)

    return mutate


PARALLEL_SIZES = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
)
REFUSED = {
    "pooling runner": (
        _set("model_config", "runner_type", "pooling"),
        "--runner must be generate, got pooling",
    ),
    "draft runner": (
        _set("model_config", "runner_type", "draft"),
        "--runner must be generate, got draft",
    ),
    "depth 31": (_depth(31), "mean_recurrence must be 32, got 31"),
    "depth 4": (_depth(4), "mean_recurrence must be 32, got 4"),
    "test depth 8": (_depth(8, allow=True), "mean_recurrence must be 32, got 8"),
    "test depth flag": (_option("huginn_allow_test_depth", "yes"), "must be a boolean"),
    "unknown option": (_option("huginn_state_reus", True), "unknown options huginn_state_reus"),
    "long context": (
        _set("model_config", "max_model_len", 4097),
        "set --max-model-len to at most 4096",
    ),
    "float16": (_dtype("float16"), "use --dtype bfloat16"),
    "quantization": (_set("model_config", "quantization", "fp8"), "quantization is unsupported"),
    "kv dtype": (_set("cache_config", "cache_dtype", "fp8"), "--kv-cache-dtype must be auto"),
    "prefix caching": (
        _set("cache_config", "enable_prefix_caching", True),
        "pass --no-enable-prefix-caching",
    ),
    "async": (_set("scheduler_config", "async_scheduling", True), "pass --no-async-scheduling"),
    **{
        f"graphs {mode}": (_graphs(mode), "CUDA graphs are unsupported; pass --enforce-eager")
        for mode in ("PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
    },
    **{
        size: (_set("parallel_config", size, 2), f"--{size.replace('_', '-')} must be 1")
        for size in PARALLEL_SIZES
    },
    "ubatching": (_set("parallel_config", "use_ubatching", True), "ubatching is unsupported"),
    "lora": (_set(None, "lora_config", object()), "lora_config is unsupported"),
    "speculation": (_set(None, "speculative_config", object()), "speculative_config is"),
    "kv transfer": (_set(None, "kv_transfer_config", object()), "kv_transfer_config is"),
    "self speculation": (
        _option("rlt_self_speculation", True),
        "--rlt-self-speculation is unsupported",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_scheduler_refuses_an_unsupported_option(scheduler_config_factory, case):
    from vllm_rlt.core.scheduler import LoopScheduler

    mutate, message = REFUSED[case]
    config, kv_cache_config = huginn_scheduler_config(scheduler_config_factory)
    mutate(config)

    with pytest.raises(ValueError, match=f"^Huginn: .*{re.escape(message)}"):
        LoopScheduler(config, kv_cache_config, None, 4, 4)


def test_worker_copy_hides_the_graph_mode_from_the_model_only(
    monkeypatch, scheduler_config_factory
):
    """Why the scheduler, not the model, refuses CUDA graphs."""
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.models.huginn.runtime import validate_huginn_runtime
    from vllm_rlt.worker import model_runner
    from vllm_rlt.worker.gpu_worker import LoopWorker

    config, _ = huginn_scheduler_config(scheduler_config_factory)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    monkeypatch.setattr(model_runner, "LoopModelRunner", lambda *args: args)
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    worker = object.__new__(LoopWorker)
    worker.vllm_config, worker.parallel_config = config, config.parallel_config
    worker.device = None

    worker._make_model_runner()

    validate_huginn_runtime(worker.vllm_config)  # what the model is given
    with pytest.raises(ValueError, match="CUDA graphs are unsupported"):
        validate_huginn_runtime(config)  # what the scheduler keeps


def test_scheduler_names_every_problem_at_once(scheduler_config_factory):
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    config, kv_cache_config = huginn_scheduler_config(
        scheduler_config_factory, async_scheduling=True, prefix=True
    )

    with pytest.raises(ValueError, match="no-enable-prefix-caching; pass --no-async-scheduling"):
        LoopAsyncScheduler(config, kv_cache_config, None, 4, 4)


@pytest.mark.parametrize("depth", [1, 4, 32])
def test_scheduler_accepts_the_supported_configuration(scheduler_config_factory, depth):
    scheduler = make_huginn_scheduler(
        scheduler_config_factory,
        depth=depth,
        max_model_len=4096,
        additional_config={"huginn_state_reuse": True, "huginn_fused_norm": True},
    )

    assert scheduler.layout.num_loops == depth and scheduler.layout.seeded_latent


@pytest.mark.parametrize(
    "extra_args, message",
    [
        ({"rlt_target_loops": 1}, "fixed loop depth"),
        ({"rlt_target_loops": 31}, "fixed loop depth"),
        ({"rlt_target_loops": 33}, "at most 32"),
        ({"rlt_exit_threshold": 0.5}, "no adaptive exit gate"),
        ({"rlt_min_loops": 1}, "no adaptive exit gate"),
        ({"rlt_max_loops": 32}, "no adaptive exit gate"),
    ],
)
def test_request_loop_options_are_refused(scheduler_config_factory, extra_args, message):
    from vllm.v1.engine import FinishReason

    scheduler = make_huginn_scheduler(scheduler_config_factory)

    scheduler.add_request(huginn_request("a", extra_args=extra_args))

    (rejected,) = scheduler._rejected_outputs_by_client[0]
    assert rejected.finish_reason == FinishReason.ERROR
    assert message in rejected.error.message
    assert not scheduler.has_request("a")


def test_prefill_chunks_run_every_pass_with_the_request_seed(scheduler_config_factory):
    scheduler = make_huginn_scheduler(scheduler_config_factory, long_prefill_token_threshold=3)
    request = huginn_request(
        "a", prompt=[1, 2, 3, 4, 5], seed=9, max_tokens=2, extra_args={"rlt_target_loops": 32}
    )
    scheduler.add_request(request)

    seen = {}
    for _ in range(200):
        if not scheduler.get_num_unfinished_requests():
            break
        plan = scheduler.schedule()
        for span in plan.spans:
            assert span.latent_seed == request.latent_seed != 0
            seen.setdefault((span.token_start, span.token_count), []).append(
                (plan.op, span.depth, span.last_core)
            )
        complete(scheduler, plan)

    assert list(seen) == [(0, 3), (3, 2), (5, 1)]  # two prompt chunks, one decode token
    cores = [(CORE, depth, depth == 31) for depth in range(32)]
    for ops in seen.values():
        assert ops[0][:2] == (PRE, 0)
        assert ops[1:-1] == cores
        assert ops[-1][0] is CODA


def test_other_models_plan_spans_without_a_seed(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.add_request(huginn_request("a", seed=9))

    assert [span.latent_seed for span in scheduler.schedule().spans] == [0]
    assert scheduler.layout.runtime_check is None


SCHEDULER = "vllm_rlt.core.scheduler.LoopScheduler"
ASYNC_SCHEDULER = "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
WORKER = "vllm_rlt.worker.gpu_worker.LoopWorker"


def _hook(scheduler_config_factory, scheduler_cls, worker_cls):
    from vllm_rlt.models.huginn.runtime import HuginnConfigHook

    config, _ = huginn_scheduler_config(scheduler_config_factory)
    config.scheduler_config.scheduler_cls = scheduler_cls
    config.parallel_config.worker_cls = worker_cls
    HuginnConfigHook.verify_and_update_config(config)


@pytest.mark.parametrize("scheduler_cls", [SCHEDULER, ASYNC_SCHEDULER, "class"])
def test_config_hook_accepts_the_rlt_classes(scheduler_config_factory, scheduler_cls):
    if scheduler_cls == "class":
        from vllm_rlt.core.scheduler import LoopScheduler

        scheduler_cls = LoopScheduler

    _hook(scheduler_config_factory, scheduler_cls, WORKER)


@pytest.mark.parametrize(
    "scheduler_cls, worker_cls, message",
    [
        (None, WORKER, "pass --scheduler-cls"),
        ("vllm.v1.core.sched.scheduler.Scheduler", WORKER, "pass --scheduler-cls"),
        (object, WORKER, "pass --scheduler-cls"),
        (SCHEDULER, "auto", "pass --worker-cls"),
        (SCHEDULER, "vllm.v1.worker.gpu_worker.Worker", "pass --worker-cls"),
    ],
)
def test_config_hook_refuses_other_classes(
    scheduler_config_factory, scheduler_cls, worker_cls, message
):
    with pytest.raises(ValueError, match=f"^Huginn: {message}"):
        _hook(scheduler_config_factory, scheduler_cls, worker_cls)


# Real vLLM engine configs, in a subprocess because registration patches vLLM.
ENGINE_CONFIGS = """
import sys

import torch
from vllm import EngineArgs
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

from vllm_rlt.plugin import register

register()
from vllm_rlt.core.scheduler import LoopScheduler

spec = AttentionSpec(block_size=16, num_kv_heads=55, head_size=96, dtype=torch.bfloat16)
layers = {f"layer{i}": FullAttentionManager.layer_config(spec) for i in range(132)}
kv = KVCacheConfig(64, [], [KVCacheGroup.from_layers(layers)])

ALLOWED = dict(
    model=sys.argv[1],
    dtype="bfloat16",
    enable_prefix_caching=False,
    async_scheduling=False,
    enforce_eager=True,
    max_model_len=4096,
    scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler",
    worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
)
config = EngineArgs(**ALLOWED).create_engine_config()
LoopScheduler(config, kv, None, 16, 16)
print("ALLOWED constructs")

CASES = [
    ({"runner": "pooling"}, "--runner must be generate, got pooling"),
    ({"convert": "embed"}, "--runner must be generate, got pooling"),
    ({"enable_prefix_caching": True}, "pass --no-enable-prefix-caching"),
    ({"async_scheduling": True}, "pass --no-async-scheduling"),
    ({"dtype": "float16"}, "use --dtype bfloat16"),
    ({"kv_cache_dtype": "fp8"}, "--kv-cache-dtype must be auto"),
    ({"tensor_parallel_size": 2}, "--tensor-parallel-size must be 1"),
    ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size must be 1"),
    ({"data_parallel_size": 2}, "--data-parallel-size must be 1"),
    ({"enable_lora": True}, "lora_config is unsupported"),
    (
        {"speculative_config": {"method": "ngram", "num_speculative_tokens": 2}},
        "speculative_config is unsupported",
    ),
    (
        {"additional_config": {"rlt_self_speculation": True}},
        "--rlt-self-speculation is unsupported",
    ),
    ({"additional_config": {"huginn_capture": True}}, "unknown options huginn_capture"),
    # What plain `vllm serve` passes when the RLT classes are left out.
    ({"scheduler_cls": None}, "pass --scheduler-cls"),
    ({"worker_cls": "auto"}, "pass --worker-cls"),
    ({"scheduler_cls": None, "worker_cls": "auto"}, "pass --scheduler-cls"),
    ({"scheduler_cls": "vllm.v1.core.sched.scheduler.Scheduler"}, "pass --scheduler-cls"),
    ({"worker_cls": "vllm.v1.worker.gpu_worker.Worker"}, "pass --worker-cls"),
]
failures = []
for override, message in CASES:
    # The config hook refuses these while vLLM builds the engine config.
    try:
        EngineArgs(**{**ALLOWED, **override}).create_engine_config()
    except ValueError as error:
        ok = f"Huginn: {message}" in str(error)
        line = next(text for text in str(error).splitlines() if "Huginn: " in text)
        print("REFUSED" if ok else "UNEXPECTED", override, "config:", line.split(" [type=")[0])
    else:
        ok = False
        print("ACCEPTED", override)
    if not ok:
        failures.append(override)

# vLLM's CPU platform turns graphs and unset async scheduling off by itself, so set
# what a CUDA host would resolve on an otherwise real config.
defaults = EngineArgs(**{**ALLOWED, "enforce_eager": False}).create_engine_config()
print("CPU resolves cudagraph_mode to", defaults.compilation_config.cudagraph_mode.name)
for section, name, value, message in [
    *(
        ("compilation_config", "cudagraph_mode", mode, "CUDA graphs are unsupported")
        for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE)
    ),
    ("scheduler_config", "async_scheduling", True, "pass --no-async-scheduling"),
]:
    config = EngineArgs(**ALLOWED).create_engine_config()
    setattr(getattr(config, section), name, value)
    try:
        LoopScheduler(config, kv, None, 16, 16)
    except ValueError as error:
        ok = message in str(error)
        print("REFUSED" if ok else "UNEXPECTED", name, value, "scheduler:", error)
    else:
        ok = False
        print("ACCEPTED", name, value)
    if not ok:
        failures.append(name)
if failures:
    raise SystemExit(f"not refused as expected: {failures}")
print("ENGINE CONFIGS OK")
"""


def test_real_engine_configs_are_refused_or_construct(tmp_path):
    pytest.importorskip("vllm")
    shutil.copy(CONFIG_JSON, tmp_path / "config.json")

    result = subprocess.run(
        [sys.executable, "-c", ENGINE_CONFIGS, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    print(result.stdout[-8000:])
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-4000:]
    assert "ENGINE CONFIGS OK" in result.stdout
