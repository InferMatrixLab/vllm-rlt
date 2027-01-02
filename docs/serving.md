# Serving and Configuration

Start with the [installation and first request](getting-started.md).
`vllm-rlt serve` uses the upstream vLLM serve parser and OpenAI-compatible
frontend, then selects the RLT scheduler and worker.

## Server Startup and Defaults

The CLI enables asynchronous scheduling and sets `generation_config=vllm`
by default. It selects `LoopAsyncScheduler` when async is enabled and
`LoopScheduler` otherwise. Without an explicit eager setting it uses eager
execution when graph mode is unset or NONE. Use `--no-async-scheduling` for a
synchronous run. The matching scheduler, worker, and plugin must be selected
explicitly when invoking upstream `vllm serve` directly.
[Direct vLLM command](getting-started.md#use-the-vllm-cli-directly)

Prefill and decode share `--async-scheduling-depth` (upstream default 2).
At depth 3 the scheduler can queue an extra Core pass across prompt chunks
or while the host checks a sampled token, including the first one.
See [eligibility and stop handling](model-runner.md#async-execution-and-resource-lifetime).

## Launch Flags

| RLT flag | Default | Effect |
| --- | --- | --- |
| `--rlt-trace-steps` | False | Log loop spans, stages, and applicable exits or verification results. |
| `--rlt-self-speculation` | False | Enable self-speculation (Ouro requires Block mode). |
| `--rlt-speculative-tokens` | 1 | Maximum candidates per block. Values above one require self-speculation. |
| `--rlt-piggyback-draft-coda` | False | Piggyback greedy Inkling draft Coda onto ready target Coda batches. Requires `--rlt-self-speculation` and `--rlt-speculative-tokens 1`. |

The three boolean flags also accept their `--no-rlt-...` forms. With
upstream `vllm serve`, pass the corresponding keys `rlt_trace_steps`,
`rlt_self_speculation`, `rlt_speculative_tokens`, and
`rlt_piggyback_draft_coda` via
`--additional-config`. RLT's CLI flags override those values if supplied.
Unrecognized keys with the `rlt_` prefix are rejected. The ordinary
vLLM flags for serving, capacity, and request ordering still apply.
The runtime picks its internal batch, layout, and prefill policy from
readiness and compatibility.
[CLI mapping](../vllm_rlt/entrypoints/runtime_args.py) · [Scheduling policy](scheduling-policy.md)

## API and Streaming

The examples use `POST /v1/completions`. Text chat requests can use the
upstream chat template and `/v1/chat/completions` for checkpoints with an
appropriate template. RLT consumes the resulting nonempty prompt token IDs.
The upstream frontend manages HTTP streaming with the `stream` request
field. Qualification commands use the completions endpoint.
[First request](getting-started.md#5-send-your-first-request) · [Example client](../examples/README.md)

The scheduler rejects multimodal inputs, prompt embeddings,
`prompt_logprobs`, `prompt_logprob_token_ids`, and structured outputs.
It also requires generative sampling parameters. Generated-token
logprobs are distinct from prompt logprobs. Speculative block sampling can
fall back to ordinary decoding when its sampling restrictions are not met.
[Request validation](../vllm_rlt/core/scheduler.py) · [Compatibility](compatibility.md)

## Request-Level Loop Options

Send these as an object under `vllm_xargs`. In Python sampling parameters,
they are carried under `extra_args`.

| Option | Format and effect | Applicable checkpoints |
| --- | --- | --- |
| `rlt_target_loops` | Positive integer at most the configured depth. Sets later decode depth. | VarLoop, Ouro, Looped Qwen3.8-27B, and Huginn-0125. Fixed Inkling and Dory accept only the configured count. |
| `rlt_exit_threshold` | Number in `[0, 1]`. Enables learned decode exit below 1. | Ouro |
| `rlt_min_loops` | Positive integer at most the configured depth. Earliest allowed gate exit. | Ouro |
| `rlt_max_loops` | Positive integer at most the configured depth. Caps decode depth in the adaptive option set. | Ouro |

Omitting these options uses the configured depth without a learned exit
threshold. The minimum cannot exceed the maximum. A fixed target cannot
be combined with threshold, minimum, or maximum settings. Prompt
prefill and the first generated token use the full configured depth.

```json
{
  "model": "inkling",
  "prompt": "The capital of France is",
  "max_tokens": 16,
  "temperature": 0,
  "vllm_xargs": {"rlt_target_loops": 1}
}
```

Ouro can instead use `"vllm_xargs": {"rlt_exit_threshold": 0.5,
"rlt_min_loops": 1}`. That threshold is an example configuration.
Check output quality and observed depth before selecting it for an application.
[Request option validation](../vllm_rlt/core/request.py) · [Accuracy](accuracy.md)

### Offline exit depths for training

With vLLM 0.35.0rc0, an offline Ouro client can request the actual loop
count for each sampled token. Each completion has its own trace even when
several answers to the same prompt finish out of order.

```python
params = SamplingParams(
    n=2, temperature=1.0, max_tokens=8, logprobs=0, detokenize=False,
    extra_args={"rlt_exit_threshold": 0.5, "rlt_return_exit_depths": True},
)
result = llm.generate([{"prompt_token_ids": prompt_ids}], params)[0]
for completion in result.outputs:
    depths = completion.exit_depths
    assert len(depths) == len(completion.token_ids) == len(completion.logprobs)
    print(completion.index, depths)
```

The flag must be a boolean and defaults to false. The first entry is the
full prefill depth. Later entries count completed core passes for the
corresponding sampled tokens, including an accepted stop token. Only
committed tokens are recorded. Intermediate outputs omit the trace.

Use the final output of `LLM.generate` with token-based stopping. With the
flag off, completions keep their native vLLM type. The plugin leaves
`kv_transfer_params` to KV connectors. String stops, streaming and OpenAI
response fields are outside this offline interface.

## CUDA Graph Startup

An explicit compilation configuration can enable loop capture for Inkling.
Start with a working eager configuration and keep the remaining flags
unchanged when comparing execution modes.

```bash
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":[1,2,4,8]}'
```

These bucket sizes are an example, with prefill measured in tokens and
decode measured in requests. With `--tensor-parallel-size 2`, eligible
Inkling execution groups automatically reuse compatible buckets across
both ranks. Shapes outside the captured range can run eagerly. [Graph modes and fallback](cuda-graphs.md)

Inkling can reuse inputs, attention metadata and slot mappings across
consecutive FULL decode passes, even on one GPU or with native MP.
Each pass still uses its own KV. Changes to request order, token
positions or KV blocks bring back regular input preparation.

## Async TP execution

When vLLM selects local multiprocessing for async TP on CUDA,
`vllm-rlt serve` can send a loop pass and its sampling call in one RPC.
The scheduler still chooses each pass separately. Look for
`Using LoopMultiprocExecutor for async TP` in the startup INFO log.
To keep vLLM's usual dispatch, set `--distributed-executor-backend mp`.
