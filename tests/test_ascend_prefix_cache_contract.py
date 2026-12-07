"""Configuration and page reuse through the supported Ouro engine entry point."""

import os
from dataclasses import replace

import pytest
import torch

from tests.test_device import npu_model_stub
from vllm_rlt import (
    CacheConfig,
    ExecutionConfig,
    ExitConfig,
    SamplingParams,
    SchedulerConfig,
    SpeculativeConfig,
)
from vllm_rlt.device import resolve_device
from vllm_rlt.engine import stage_engine
from vllm_rlt.engine.stage_config import StageConfig
from vllm_rlt.models import OuroForCausalLM

CACHE = CacheConfig(block_size=16, num_blocks=64, enable_prefix_caching=True)
SYNC = ExecutionConfig(multi_stream=False, use_uva=False)


def engine(model, **changes):
    options = dict(cache_config=CACHE, execution_config=SYNC, attention_backend="ascend_eager")
    return stage_engine.StageEngine(model, **(options | changes))


@pytest.mark.parametrize(
    "changes",
    [
        dict(attention_backend="torch"),
        dict(execution_config=replace(SYNC, async_scheduling=True)),
        dict(execution_config=replace(SYNC, multi_stream=True)),
        dict(execution_config=replace(SYNC, static_buffers=True)),
        dict(execution_config=replace(SYNC, cuda_graphs=True)),
        dict(cache_config=replace(CACHE, incremental_allocation=True)),
        dict(speculative_config=SpeculativeConfig(num_speculative_tokens=2)),
        dict(cache_config=replace(CACHE, kv_cache_dtype="fp8_e4m3")),
        dict(scheduler_config=SchedulerConfig(wavefront_chunked_prefill=True)),
        dict(scheduler_config=SchedulerConfig(mode="mixed")),
        dict(scheduler_config=SchedulerConfig(enable_preemption=True)),
        dict(exit_config=ExitConfig(mode="ouro_delayed")),
        dict(stage_config=StageConfig(role="prefill")),
        dict(stage_config=StageConfig(role="prefill"), distributed_stage=True),
        dict(stage_config=StageConfig(role="decode"), distributed_stage=True),
    ],
)
def test_unsupported_prefix_configuration_rejected_before_backend(monkeypatch, changes):
    def unexpected(*args, **kwargs):
        pytest.fail("unsupported prefix configuration reached backend allocation")

    monkeypatch.setattr(stage_engine, "create_backend", unexpected)
    with pytest.raises(ValueError, match="(?i)NPU|Ascend|prefix cach"):
        engine(npu_model_stub(), **changes)


def test_prefix_cache_requires_last_exited_kv():
    with pytest.raises(ValueError, match="last_exited"):
        replace(CACHE, layout="shared")


@pytest.mark.parametrize("packed", [None, True])
def test_supported_prefix_configuration_reaches_packed_backend(monkeypatch, packed):
    class BackendReached(Exception):
        pass

    def select(name, device, dtype, *args, prefer_packed_prefill, **kwargs):
        assert (name, device.type, dtype) == ("ascend_eager", "npu", torch.bfloat16)
        assert prefer_packed_prefill
        raise BackendReached

    monkeypatch.setattr(stage_engine, "create_backend", select)
    with pytest.raises(BackendReached):
        engine(npu_model_stub(), execution_config=replace(SYNC, packed_prefill=packed))


def generate(runtime, tokens):
    params = SamplingParams(
        max_tokens=4, temperature=0, min_loops=4, max_loops=4, exit_threshold=1.0, ignore_eos=True
    )
    hits_before = runtime.cache_manager.prefix_hits
    runtime.add_request("reused-id", tokens, params)
    finished = []
    while runtime.has_unfinished_requests():
        finished.extend(out for out in runtime.step() if out.finished)
    assert len(finished) == 1
    out = finished[0]
    assert len(out.token_ids) == 4 and out.exit_depths == [4] * 4 and out.finish_reason == "length"
    assert runtime.cache_manager.num_used_blocks == 0
    return list(out.token_ids), runtime.cache_manager.prefix_hits - hits_before


@pytest.fixture(scope="module")
def ouro_checkpoint():
    folder = os.environ.get("VLLM_RLT_OURO_CHECKPOINT")
    if not folder:
        pytest.skip("set VLLM_RLT_OURO_CHECKPOINT to local Ouro weights")
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    return OuroForCausalLM.from_pretrained(folder, device=device, dtype=torch.bfloat16).eval()


@pytest.mark.npu
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "per-row"])
@torch.inference_mode()
def test_released_donor_reuses_one_full_page(ouro_checkpoint, packed):
    execution = replace(SYNC, packed_prefill=packed)

    # Same first page, distinct suffixes, followed by a different private page.
    shared = list(range(10, 26))
    prompts = [shared + [41, 42], shared + [43, 44], list(range(100, 118)), shared + [45, 46]]
    reference = []
    for enabled in (False, True):
        runtime = engine(
            ouro_checkpoint,
            cache_config=replace(CACHE, enable_prefix_caching=enabled),
            execution_config=execution,
        )
        try:
            assert runtime.execution_config.packed_prefill is packed
            for index, tokens in enumerate(prompts):
                if enabled and index == 1:
                    before = runtime.cache_manager.prefix_hits
                    runtime.add_request(
                        "cancelled", tokens, SamplingParams(min_loops=4, max_loops=4)
                    )
                    runtime.step()
                    assert runtime.cache_manager.prefix_hits - before == 16
                    assert runtime.abort_request("cancelled").finish_reason == "abort"
                    assert runtime.cache_manager.num_used_blocks == 0
                selected, hits = generate(runtime, tokens)
                assert hits == (16 if enabled and index in (1, 3) else 0)
                if enabled:
                    assert selected == reference[index], (index, selected, reference[index])
                else:
                    reference.append(selected)
        finally:
            runtime.close()


@pytest.mark.npu
def test_invalid_sampling_does_not_admit_cached_request(ouro_checkpoint):
    runtime = engine(ouro_checkpoint)
    try:
        for params in (
            SamplingParams(temperature=1),
            SamplingParams(max_loops=3),
            SamplingParams(exit_threshold=0.5),
        ):
            with pytest.raises(ValueError, match="(?i)greedy|four loops|threshold"):
                runtime.add_request("invalid", [10, 11], params)
            assert runtime.stats() == {"requests": 0, "used_blocks": 0}
    finally:
        runtime.close()


@pytest.mark.npu
@torch.inference_mode()
def test_aligned_donor_tail_on_ascend(ouro_checkpoint):
    prefix = list(range(10, 138))
    extended = prefix + list(range(200, 232))
    results = []
    for enabled in (False, True):
        runtime = engine(
            ouro_checkpoint, cache_config=replace(CACHE, enable_prefix_caching=enabled)
        )
        try:
            generate(runtime, prefix)
            same, same_hit = generate(runtime, prefix)
            longer, longer_hit = generate(runtime, extended)
            assert same_hit == (112 if enabled else 0)
            assert longer_hit == (128 if enabled else 0)
            results.append((same, longer))
        finally:
            runtime.close()
    assert results[0] == results[1]


@pytest.mark.npu
@torch.inference_mode()
def test_generated_pages_follow_three_real_turns_on_ascend(ouro_checkpoint):
    # Full-page frontiers move 32 -> 48 across turns, although each generates only four tokens.
    runtime = engine(ouro_checkpoint, cache_config=replace(CACHE, num_blocks=96))
    prompt = list(range(10, 40))
    try:
        for expected in (0, 32, 48):
            output, hit = generate(runtime, prompt)
            assert hit == expected
            prompt = prompt + output + [71] * 12
        edited = prompt.copy()
        edited[30] = (edited[30] + 1) % ouro_checkpoint.config.vocab_size
        _, hit = generate(runtime, edited)
        assert hit == 16
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "cache_on,paged", [(False, False), (True, False), (False, True), (True, True)]
)
def test_cli_keeps_prefix_cache_and_paged_prefill_independent(cache_on, paged):
    import argparse

    from vllm_rlt.entrypoints.runtime_args import add_runtime_args, runtime_configs

    parser = argparse.ArgumentParser()
    parser.set_defaults(num_blocks=64, block_size=16)
    add_runtime_args(parser)
    flags = []
    if cache_on:
        flags.append("--enable-prefix-caching")
    if paged:
        flags.append("--ascend-paged-prefill")
    config = runtime_configs(parser.parse_args(flags))
    assert config["cache_config"].enable_prefix_caching is cache_on
    assert config["execution_config"].ascend_paged_prefill is paged


@pytest.mark.npu
@torch.inference_mode()
def test_paged_prefill_is_used_only_for_the_single_borrowed_suffix(ouro_checkpoint):
    runtime = engine(
        ouro_checkpoint,
        execution_config=replace(SYNC, packed_prefill=True, ascend_paged_prefill=True),
    )
    try:
        strategy = runtime.cache_manager.attention.packed_pool_prefill
        donor = list(range(10, 42))
        _, donor_hits = generate(runtime, donor)
        assert donor_hits == 0 and strategy.calls == 0
        _, hits = generate(runtime, donor + list(range(64, 81)))
        assert hits == len(donor)
        assert strategy.calls == ouro_checkpoint.config.num_hidden_layers * 4
    finally:
        runtime.close()
