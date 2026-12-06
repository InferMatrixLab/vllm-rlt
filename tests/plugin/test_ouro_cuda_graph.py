import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def test_ouro_model_state_provides_capture_hook():
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.ouro import LoopOuroForCausalLM

    model_state = LoopOuroForCausalLM.get_model_state_cls()
    assert issubclass(model_state, DefaultModelState)
    assert callable(model_state.create_loop_graph_capture)


@pytest.mark.parametrize(
    ("changes", "eligible"),
    [
        ({}, True),
        ({"prefill": True}, False),
        ({"token_count": 2}, False),
        ({"depth": 1}, False),
        ({"exit_threshold": 0.5}, False),
        ({"last_core": True}, False),
    ],
)
def test_ouro_graph_replay_requires_uniform_decode_without_backfill(changes, eligible):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import LoopOuroForCausalLM

    model = SimpleNamespace(config=SimpleNamespace(total_ut_steps=4))
    span = LoopSpan("a", 32, 1, 0)
    spans = span, replace(span, request_id="b", **changes)
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    assert LoopOuroForCausalLM.rlt_can_replay_decode_graph(model, step) is eligible


def test_ouro_graph_result_is_owned_by_the_request_between_passes():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import LoopOuroForCausalLM

    overwriteable = torch.arange(9).reshape(3, 3)
    graphs = SimpleNamespace(run=lambda *args, **kwargs: overwriteable)
    model = SimpleNamespace(model=SimpleNamespace(embed_input_ids=lambda ids: ids))
    spans = LoopSpan("a", 32, 1, 0), LoopSpan("b", 81, 1, 0)
    step = LoopExecution(LoopOp.CORE, spans, {}, {}, graphs)
    step.ordered_spans = spans

    result = LoopOuroForCausalLM._forward_uniform_decode(
        model, step, torch.zeros_like(overwriteable), torch.arange(3), 0
    )
    assert result is overwriteable
    overwriteable.zero_()
    assert step.states_by_request["a"][32].hidden_states.tolist() == [[0, 1, 2]]
    assert step.states_by_request["b"][81].hidden_states.tolist() == [[3, 4, 5]]


@pytest.mark.gpu
def test_ouro_decode_graph_matches_eager_across_depths_and_batch_sizes(monkeypatch):
    pytest.importorskip("vllm")
    from vllm import LLM, SamplingParams

    from vllm_rlt.plugin import register

    model = os.getenv("VLLM_RLT_OURO_MODEL")
    if not model or not Path(model).is_dir():
        pytest.skip("VLLM_RLT_OURO_MODEL must point to an existing Ouro checkpoint")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    register()
    llm = LLM(
        model=model,
        trust_remote_code=True,
        dtype="bfloat16",
        attention_backend="TRITON_ATTN",
        block_size=64,
        kv_cache_memory_bytes=1024**3,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        async_scheduling=False,
        scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler",
        worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 4],
        },
    )
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner
    manager = runner._loop_cudagraph_manager
    assert manager.full_decode_sizes == (1, 4)
    counts = Counter()
    replay = torch.cuda.CUDAGraph.replay

    def count_replay(graph):
        step = loop_execution.get()
        assert step.op is LoopOp.CORE
        assert len({span.depth for span in step.spans}) == 1
        assert all(span.token_count == 1 and not span.prefill for span in step.spans)
        counts[step.spans[0].depth] += 1
        return replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", count_replay)
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=2)
    for width in (1, 4, 3, 1):
        prompts = [{"prompt_token_ids": [500 + row] * (62 + row)} for row in range(width)]
        counts.clear()
        actual = llm.generate(prompts, params, use_tqdm=False)
        assert counts.keys() == set(range(4))
        with monkeypatch.context() as patch:
            patch.setattr(runner, "_loop_cudagraph_manager", None)
            expected = llm.generate(prompts, params, use_tqdm=False)
        for result, reference in zip(actual, expected, strict=True):
            (result,) = result.outputs
            (reference,) = reference.outputs
            assert result.token_ids == reference.token_ids
            # Width 3 pads up to the size-4 bucket, so its GEMM batch and
            # floating-point order differ from the eager reference.
            if width != 3:
                assert result.cumulative_logprob == reference.cumulative_logprob
