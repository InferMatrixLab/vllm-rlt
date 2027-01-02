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


def _dtype(name):
    def mutate(config):
        import torch

        config.model_config.dtype = getattr(torch, name)

    return mutate


PARALLEL_SIZES = (
    "tensor_parallel_size",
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
    **{
        size: (_set("parallel_config", size, 2), f"--{size.replace('_', '-')} must be 1")
        for size in PARALLEL_SIZES
    },
    "ubatching": (_set("parallel_config", "use_ubatching", True), "ubatching is unsupported"),
    "lora": (_set(None, "lora_config", object()), "lora_config is unsupported"),
    "speculation": (_set(None, "speculative_config", object()), "speculative_config is"),
    "kv transfer": (_set(None, "kv_transfer_config", object()), "kv_transfer_config is"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_the_check_refuses_an_unsupported_option(scheduler_config_factory, case):
    from vllm_rlt.models.huginn.config import HuginnConfigHook

    mutate, message = REFUSED[case]
    config, _ = huginn_scheduler_config(scheduler_config_factory)
    mutate(config)

    with pytest.raises(ValueError, match=f"^Huginn: .*{re.escape(message)}"):
        HuginnConfigHook.verify_and_update_config(config)


@pytest.mark.parametrize("name", ["pipeline_parallel_size", "data_parallel_size"])
def test_rlt_itself_refuses_pipeline_and_data_parallelism(scheduler_config_factory, name):
    from vllm_rlt.core.loop_types import LoopLayout
    from vllm_rlt.parallel import validate_parallel_config

    config, _ = huginn_scheduler_config(scheduler_config_factory)
    # The fields RLT's own check reads, at their single-GPU values.
    for field, value in (
        ("enable_fault_tolerance", False),
        ("enable_elastic_ep", False),
        ("enable_dbo", False),
        ("ubatch_size", 0),
        ("data_parallel_external_lb", False),
        ("data_parallel_hybrid_lb", False),
    ):
        setattr(config.parallel_config, field, value)
    setattr(config.parallel_config, name, 2)

    with pytest.raises(ValueError, match=name):
        validate_parallel_config(
            config.parallel_config, LoopLayout.from_model_config(config.model_config)
        )


def test_the_check_names_every_problem_at_once(scheduler_config_factory):
    import torch

    from vllm_rlt.models.huginn.config import HuginnConfigHook

    config, _ = huginn_scheduler_config(scheduler_config_factory, prefix=True)
    config.model_config.dtype = torch.float16

    with pytest.raises(ValueError, match="use --dtype bfloat16; pass --no-enable-prefix-caching"):
        HuginnConfigHook.verify_and_update_config(config)


@pytest.mark.parametrize("depth", [1, 8, 40])
def test_config_hook_accepts_any_depth(scheduler_config_factory, depth):
    from vllm_rlt.models.huginn.config import HuginnConfigHook

    config, _ = huginn_scheduler_config(scheduler_config_factory, depth=depth)
    HuginnConfigHook.verify_and_update_config(config)


@pytest.mark.parametrize(
    "extra_args, message",
    [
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


def test_prefill_chunks_run_every_pass(scheduler_config_factory):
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


def test_each_request_decodes_at_its_own_depth_after_a_full_depth_prefill(
    scheduler_config_factory,
):
    scheduler = make_huginn_scheduler(scheduler_config_factory)
    for name, target in (("low", 3), ("full", None)):
        extra = None if target is None else {"rlt_target_loops": target}
        scheduler.add_request(huginn_request(name, max_tokens=3, extra_args=extra))

    seen = {}
    for _ in range(400):
        if not scheduler.get_num_unfinished_requests():
            break
        plan = scheduler.schedule()
        assert len({span.depth for span in plan.spans}) <= 1 or plan.op is not CORE
        for span in plan.spans:
            if plan.op is CORE:
                key = (span.request_id, span.token_start)
                seen.setdefault(key, []).append((span.depth, span.last_core))
        complete(scheduler, plan)

    full = [(depth, depth == 31) for depth in range(32)]
    assert seen["low", 0] == seen["full", 0] == full  # the prompt
    assert seen["low", 3] == seen["low", 4] == [(0, False), (1, False), (2, True)]
    assert seen["full", 3] == seen["full", 4] == full


@pytest.mark.parametrize("chosen, expected", [(None, "NONE"), ("VLLM_COMPILE", "VLLM_COMPILE")])
def test_config_hook_leaves_torch_compile_off_unless_asked(
    scheduler_config_factory, chosen, expected
):
    from vllm.config import CompilationMode

    from vllm_rlt.models.huginn.config import HuginnConfigHook

    config, _ = huginn_scheduler_config(scheduler_config_factory)
    config.compilation_config.mode = chosen and CompilationMode[chosen]

    HuginnConfigHook.verify_and_update_config(config)

    assert config.compilation_config.mode is CompilationMode[expected]


SCHEDULER = "vllm_rlt.core.scheduler.LoopScheduler"
ASYNC_SCHEDULER = "vllm_rlt.core.async_scheduler.LoopAsyncScheduler"
WORKER = "vllm_rlt.worker.gpu_worker.LoopWorker"


def _hook(scheduler_config_factory, scheduler_cls, worker_cls):
    from vllm_rlt.models.huginn.config import HuginnConfigHook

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

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

overlapped = EngineArgs(
    **{
        **ALLOWED,
        "async_scheduling": True,
        "scheduler_cls": "vllm_rlt.core.async_scheduler.LoopAsyncScheduler",
    }
).create_engine_config()
LoopAsyncScheduler(overlapped, kv, None, 16, 16)
print("ASYNC constructs")

graphs = EngineArgs(**{**ALLOWED, "enforce_eager": False}).create_engine_config()
assert graphs.compilation_config.mode.name == "NONE", graphs.compilation_config.mode
print("GRAPHS accepted")

CASES = [
    ({"runner": "pooling"}, "--runner must be generate, got pooling"),
    ({"convert": "embed"}, "--runner must be generate, got pooling"),
    ({"enable_prefix_caching": True}, "pass --no-enable-prefix-caching"),
    ({"dtype": "float16"}, "use --dtype bfloat16"),
    ({"kv_cache_dtype": "fp8"}, "--kv-cache-dtype must be auto"),
    ({"tensor_parallel_size": 2}, "--tensor-parallel-size must be 1"),
    ({"enable_lora": True}, "lora_config is unsupported"),
    (
        {"speculative_config": {"method": "ngram", "num_speculative_tokens": 2}},
        "speculative_config is unsupported",
    ),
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
