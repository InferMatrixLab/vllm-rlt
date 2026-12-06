"""Check generated-history replay against a fresh prefill."""

import os

import pytest

# First 65 Ouro tokens of the WikiText-2 test article at row 295.
PROMPT = [
    446,
    216,
    33,
    41,
    35,
    35,
    34247,
    9103,
    18426,
    446,
    3717,
    378,
    216,
    33,
    41,
    35,
    35,
    34247,
    9103,
    18426,
    436,
    260,
    1796,
    3394,
    29,
    48,
    768,
    7902,
    8941,
    36860,
    288,
    9422,
    260,
    1797,
    1918,
    981,
    260,
    3212,
    216,
    33,
    41,
    35,
    35,
    8464,
    18426,
    3645,
    1673,
    378,
    39664,
    8941,
    5670,
    3297,
    11397,
    18426,
    3297,
    284,
    260,
    3464,
    1739,
    18426,
    282,
    260,
    3645,
    3297,
    357,
]


@pytest.mark.gpu
def test_generated_history_replay_matches_cold_prefill(monkeypatch):
    model = os.getenv("VLLM_RLT_OURO_MODEL")
    if not model:
        pytest.skip("set VLLM_RLT_OURO_MODEL to the Ouro-1.4B checkpoint")

    from vllm import LLM, SamplingParams
    from vllm.inputs import tokens_input
    from vllm.sampling_params import RequestOutputKind

    from vllm_rlt.plugin import register

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    register()
    llm = LLM(
        model=model,
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        attention_backend="TRITON_ATTN",
        block_size=64,
        long_prefill_token_threshold=96,
        max_num_seqs=1,
        max_model_len=384,
        max_num_batched_tokens=384,
        kv_cache_memory_bytes=384 * 1024**2,
        generation_config="vllm",
        scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler",
        worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
        additional_config={"rlt_packed_kv": True},
    )
    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    for length, generated in ((65, 72), (31, 10), (62, 11)):
        params = SamplingParams(
            temperature=0,
            max_tokens=generated + 1,
            ignore_eos=True,
            detokenize=False,
            logprobs=2,
            output_kind=RequestOutputKind.DELTA,
        )
        engine.add_request(f"replay-{length}", tokens_input(PROMPT[:length]), params)
        emitted = []
        preempted = False
        for _ in range(2048):
            outputs = engine.step()
            if outputs:
                (output,) = outputs
                (row,) = output.outputs
                emitted.extend(row.token_ids)
                if output.finished:
                    break
            if len(emitted) == generated and not preempted:
                assert scheduler.reset_prefix_cache(reset_running_requests=True)
                preempted = True
        assert preempted and len(emitted) == generated + 1
        assert row.logprobs is not None

        history = PROMPT[:length] + emitted[:-1]
        decode_position = len(history) - 1
        span_limit = scheduler._replay_span_limit
        is_prefill = scheduler._is_entry_prefill

        def cold_span_limit(request, start):
            limit = span_limit(request, start)
            for boundary in (length, decode_position):
                if start < boundary:
                    return min(limit, boundary - start)
            return limit

        def cold_is_prefill(state, start):
            return start != decode_position and is_prefill(state, start)

        # Replay splits at the original prompt boundary and scores the last
        # position with Triton decode. Match both so this checks rebuilt KV.
        params.max_tokens = 1
        with monkeypatch.context() as cold_scheduler:
            cold_scheduler.setattr(scheduler, "_replay_span_limit", cold_span_limit)
            cold_scheduler.setattr(scheduler, "_is_entry_prefill", cold_is_prefill)
            (cold,) = llm.generate([tokens_input(history)], params, use_tqdm=False)
        (expected,) = cold.outputs
        assert list(expected.token_ids) == emitted[-1:]
        assert expected.logprobs is not None
        assert row.logprobs[-1] == expected.logprobs[0]
