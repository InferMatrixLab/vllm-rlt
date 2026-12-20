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

The two boolean flags also accept their `--no-rlt-...` forms. With
upstream `vllm serve`, pass the corresponding keys `rlt_trace_steps`,
`rlt_self_speculation`, and `rlt_speculative_tokens` via
`--additional-config`. RLT's CLI flags override those values if supplied.
Unrecognized keys with the `rlt_` prefix are rejected. The ordinary
vLLM flags for serving, capacity, and request ordering still apply.
The runtime picks its internal batch, layout, and prefill policy from
readiness and compatibility.
[CLI mapping](../vllm_rlt/entrypoints/runtime_args.py) · [Scheduling policy](scheduling-policy.md)

## Inkling scheduling

An eligible Inkling server now uses `running_first` when the key is omitted.
The scheduler keeps its previous behavior for other models and unsupported
configurations, including synchronous or priority scheduling. To restore
the previous order and receipt handling explicitly, pass
`--additional-config '{"rlt_inkling_scheduling":"legacy"}'`. Set this key
alongside any existing RLT options in the same JSON object.

| Policy | Behavior |
| --- | --- |
| `legacy` | Keep the original order and wait for the final sampling receipt. Explicit `default` in older launch scripts also selects this mode. |
| `lookahead` | Submit the first Decode Prelude while waiting for the final Prefill sampling receipt. Keep the original admission order. |
| `running_first` | Add priority for admitted work. Only admitted requests can age into priority. A waiting request can take longer to start under load. |
| `shared_prefill` | Also allow up to two whole prompts at the front of the waiting queue to share at most half of a contended Prefill budget. |

The three optimized policies require async FCFS Inkling with independent per-pass KV and support
single-device and TP execution. Disable prefix caching, speculation, adapters,
KV transfer and other parallelism. Incompatible explicit settings fail at startup.
First Decode Core still waits for the receipt. A final sampling batch that
includes a reduced-depth prompt waits as a group. Requests with
prior preemption, no output room or insufficient free pages use ordinary receipt
ordering. No policy changes how Core passes are selected or preempted.

Sharing keeps Decode reservations, existing Prefill owners and natural
admissions. A shared slice must fit the allocator and preserve the projected
number of chunks after allowing for the new streams' Decode tokens. Actual
future budgets may change. An unsuccessful reservation rolls back before
retrying the original pack. Earlier first tokens can come with longer gaps
during subsequent mixed batches.

For sustained generation, start with `running_first`. When short arrivals
behind a long queue matter more, compare `lookahead` with `legacy`. Try
`shared_prefill` for short prompts arriving during long prefills. It does
not guarantee a maximum wait when KV or request slots are exhausted.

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
| `rlt_target_loops` | Positive integer at most the configured depth. Sets later decode depth. | VarLoop, Ouro, and Looped Qwen3.8-27B. Fixed Inkling and Dory accept only the configured count. |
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
