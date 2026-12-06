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

## Launch Flags

| RLT flag | Default | Effect |
| --- | --- | --- |
| `--rlt-trace-steps` | False | Log loop spans, stages, and applicable exits or verification results. |
| `--rlt-self-speculation` | False | Enable greedy self-speculation for Inkling. |
| `--rlt-speculative-tokens` | 1 | Maximum candidates per block. Values above one require self-speculation. |
| `--rlt-packed-kv` | False | Store KV in mixed INT4 G64 pages. Supported for Ouro-1.4B. |

The boolean flags also accept their `--no-rlt-...` forms. With
upstream `vllm serve`, pass the corresponding keys `rlt_trace_steps`,
`rlt_self_speculation`, `rlt_speculative_tokens`, and `rlt_packed_kv` via
`--additional-config`. RLT's CLI flags override those values if supplied.
Unrecognized keys with the `rlt_` prefix are rejected. The ordinary
vLLM flags for serving, capacity, and request ordering still apply.
The runtime picks its internal batch, layout, and prefill policy from
readiness and compatibility.
[CLI mapping](../vllm_rlt/entrypoints/runtime_args.py) · [Scheduling policy](scheduling-policy.md)

### Ouro Packed KV

Use fixed four-round Ouro-1.4B, BF16 activations, 64-token KV pages, and
TRITON_ATTN on one NVIDIA CUDA GPU (SM80 or newer). Select synchronous eager
execution and leave prefix caching, sleep mode, speculative decoding, KV
transfer, KV offloading, extensible KV cache, and `VLLM_BATCH_INVARIANT`
disabled. Leave `num_gpu_blocks_override` unset so the pool fits after
workspace reservation.
Set `--max-model-len` to a fixed length and `--max-num-seqs` explicitly;
`--max-model-len auto` is rejected. Packed KV preallocates one BF16 tail page
per layer for every `--max-num-seqs` slot, including idle ones. The decode
workspace grows with both limits, and the prefill workspace grows with the
context limit. The checkpoint limit of 65,536 tokens and the default of 256
sequences reserve about 14.5 GiB before any packed pages, while 16,384 tokens
and 32 sequences reserve about 1.7 GiB.
With upstream `vllm serve`, select `LoopScheduler` and `LoopWorker` explicitly.

For workloads that mix long prompts with active decodes, set
`--long-prefill-token-threshold` to bound the size of each prefill span.
[Ouro launch command](model-recipes.md#ouro-14b)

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
| `rlt_target_loops` | Positive integer at most the configured depth. Sets later decode depth. | VarLoop and Ouro. Fixed Inkling accepts only the configured count. |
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

## CUDA Graph Startup

An explicit compilation configuration can enable loop capture for Inkling.
Start with a working eager configuration and keep the remaining flags
unchanged when comparing execution modes.

```bash
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":[1,2,4,8]}'
```

These bucket sizes are an example, with prefill measured in tokens and
decode measured in requests. The runtime can use eager execution for
incompatible shapes. [Graph modes and fallback](cuda-graphs.md)
