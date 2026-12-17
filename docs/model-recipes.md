# Model Recipes

Use these commands as reproducible starting configurations. The recipes use
the pinned vLLM environment, one NVIDIA GPU, and text input. Tune capacity
and execution mode for the actual workload after checking output at the
chosen loop depth.
[Setup](getting-started.md) · [Compatibility](compatibility.md)

| Model | Checkpoint | Startup scope | Decode policy |
| --- | --- | --- | --- |
| Inkling-2 Mini Fixed Loop | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVIDIA CUDA, smoke-tested on B300 | Three passes |
| Inkling-2 Mini VarLoop | [thinkingmachines/TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | NVIDIA CUDA, smoke-tested on B300 | Three by default, configurable per request |
| Ouro-1.4B | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | NVIDIA CUDA, synchronous eager recipe | Four by default, fixed budget or learned exit on decode |
| Nemotron-Labs-Dory1.0-4B | [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | NVIDIA CUDA, single-GPU eager correctness scope | Two by default, fixed configured depth |
| Huginn-0125 | [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | NVIDIA CUDA, single-GPU eager correctness scope (L4 and L40S) | Fixed 32 passes |
| Looped Qwen3.8-27B (v3.1) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | NVIDIA CUDA, single-GPU A100 smoke-verified on pinned `0.35.0rc0` + partial 3-wave qualification | Three by default (`1..T`, `T <= 8`) |

## Adaptive Computation

Decode depth can come from the checkpoint, a request's loop budget, or
a learned gate. Prefill and the first generated token use the checkpoint's
configured depth.

| Mode | How later decode depth is chosen |
| --- | --- |
| Fixed depth | Run the configured number of passes. Inkling Fixed Loop requires this depth. |
| Request-level budget | Set `rlt_target_loops` once for a VarLoop, Ouro, or Looped Qwen3.8-27B request. Its later tokens use that budget. |
| Learned exit | Enable Ouro's gate with `rlt_exit_threshold`. The gate may exit at a different depth for each decode token within the selected bounds. |

A shorter decode can change output quality. Use the same checkpoint and
workload to compare actual loop depths, output lengths, and task scores.
[Request parameters](serving.md#request-level-loop-options) ·
[Ouro KV backfill](kv-cache.md#ouro-early-exit) · [Evaluation protocol](performance.md)

## Inkling-2 Mini Fixed Loop

The checkpoint repeats a shared Core between Prelude and Coda. It stores
weights once and executes the recurrent layers three times. The model
provider distributes roughly 20 GB of mixed NVFP4/MXFP8 weights. Budget
additional device memory for attention KV, convolution state, and
temporary buffers. [Fixed model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./inkling-fixed
vllm-rlt serve ./inkling-fixed --served-model-name inkling --language-model-only
```

This full-depth configuration is a correctness starting point. Leave
`rlt_target_loops` unset for normal requests. Setting it to a smaller
value fails validation. Compare eager and graph execution at the same
depth and checkpoint before evaluating their effect on latency.
[Graph startup](serving.md#cuda-graph-startup)

## Inkling-2 Mini VarLoop

VarLoop is a separately trained checkpoint with the same loop stage
structure. Start at its configured depth for correctness and for
native-vLLM-to-plugin comparisons.

```bash
hf download thinkingmachines/TML-d24-varloop-research --local-dir ./inkling-varloop
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only
```

Send `vllm_xargs.rlt_target_loops` in the request body to select one, two,
or three passes for decode after the first token. Prefill and the first
token still use full depth. A lowered target changes the model
computation and can change generated text. Check actual depths and
task quality with the same weights and tokenizer. The Fixed Loop
checkpoint has different training and is a separate model comparison.
[VarLoop model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) ·
[Request example](../examples/README.md)

### Inkling Loop Execution

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/inference/inkling-inference.svg#static">
    <img src="assets/inference/inkling-inference.svg" alt="Inkling runs two prefill chunks and one decode step with per-pass and shared attention KV." width="960">
  </picture>
</p>

The first prompt chunk writes cache, and the last chunk samples the
first output token after Coda. The example's next token uses two Core
passes. It repeats once with distinct attention KV entries for each pass
and once with later passes overwriting shared entries. Short-convolution
history remains per-pass. [KV cache layouts](kv-cache.md#inkling-attention-and-convolution-layouts)

| Knob or feature | What to compare |
| --- | --- |
| Fixed full-depth reference | Use identical prompts, stopping rules, and checkpoint revision. |
| VarLoop depth | Measure quality and actual generated tokens as well as output throughput and latency. |
| CUDA Graphs | Compare against eager at the same depth and record the actual replay coverage. |
| Self-speculation | Use greedy requests, verify target-equivalent outputs, and report acceptance and KV cost. |
| Packed Core | Routing is automatic when the workload and layout qualify. Record physical groups as well as logical dispatches. |

Prefill/decode disaggregation is outside the documented deployment scope.
Block verification and packed mixed execution have per-pass KV and
parallelism gates. [Compatibility](compatibility.md#feature-gates) ·
[Performance protocol](performance.md)

## Ouro-1.4B

Ouro runs recurrent Core passes and exposes the final or exited state
directly for sampling. On decode, its gate can choose an earlier exit.
The adapter backfills skipped cache depths for future tokens. For a first
run, use synchronous eager serving and the checkpoint's full depth.

```bash
hf download ByteDance/Ouro-1.4B --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --local-dir ./ouro
vllm-rlt serve ./ouro --served-model-name ouro --trust-remote-code \
  --dtype bfloat16 --attention-backend TRITON_ATTN --no-async-scheduling --enforce-eager
```

Ouro can accept a fixed `rlt_target_loops` or the learned-exit options
`rlt_exit_threshold`, `rlt_min_loops`, and `rlt_max_loops`. Use the
same checkpoint, task protocol, and generation limits when comparing
depth and accuracy. Inspect committed depth rather than inferring it
from the configured cap. [Ouro evaluation recipe](accuracy.md) ·
[Ouro KV backfill](kv-cache.md#ouro-early-exit)

## Nemotron-Labs-Dory1.0-4B

Dory runs a fixed `n_recurrent_loops` count between Prelude and Coda
(`2` by default for the 4B BF16 checkpoint, with `16` input, `40` recurrent,
and `16` output layers). It has no per-request variable depth or learned
early-exit gate, and supports `per_loop` (default) and `last_loop` KV cache
modes via upstream `DoryAttention`.

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --revision ee517dd388a9b348890ae1e00dacc5eb4d0c750d --local-dir ./dory-4b
vllm-rlt serve ./dory-4b --served-model-name dory --dtype bfloat16 --enforce-eager --no-async-scheduling
```

Current support scope (stage-1 adapter and correctness scope; no performance
recipe yet):

- **Parallelism:** Single-GPU only (`TP=1` enforced by upstream
  `DoryForCausalLM`; `DP=1` and `PP=1` enforced by `LoopWorker`).
- **Loop depth and KV modes:** Fixed `n_recurrent_loops` only; tested against
  native vLLM for `per_loop` (depths `1`, `2`, `4`) and synchronous `last_loop`
  (depth `2`).
- **Prefix caching:** Default `vllm-rlt serve` keeps prefix caching enabled,
  which is not covered by the existing GPU parity evidence (the parity runs used
  `enable_prefix_caching=False`; pass `--no-enable-prefix-caching` to match the
  tested parity setup).
- **Asynchronous chunked prefill:** Default `vllm-rlt serve` enables
  `--async-scheduling`; async chunked prefill lookahead requires the
  `LoopModelRunner` lookahead position-pool allocation fix, so the standalone
  command above passes `--no-async-scheduling`.
- **CUDA Graphs:** Loop CUDA Graph capture is not yet implemented for Dory
  (`--enforce-eager` is recommended; `enforce_eager=False` only warms up
  startup compilation while loop execution remains eager).

## Huginn-0125

Huginn-0125 (`RavenForCausalLM`) runs two Prelude blocks, four Core blocks
repeated for 32 passes, and two Coda blocks. The plugin serves the default
Raven behaviour at a fixed 32 passes in prefill and decode. Each Core pass
keeps its own KV history (132 attention histories with shared weights, about
2.79 MB of BF16 KV per token). It has no per-request variable depth and no
learned early exit.

```bash
hf download tomg-group-umd/huginn-0125 \
  --revision bb6621b65e90b6a4b9b29ef88dc83866d450470c --local-dir ./huginn-0125
vllm-rlt serve ./huginn-0125 --served-model-name huginn --dtype bfloat16 \
  --enforce-eager --no-enable-prefix-caching --no-async-scheduling --max-model-len 4096
```

The config class is registered by the plugin, so the checkpoint's Python files
never run and `trust_remote_code` is not needed. Unsupported options are
refused at startup with a message naming each one.

Current support scope (adapter and correctness scope; no performance recipe):

- **Depth:** Fixed 32 passes only. Other depths are refused.
- **Context length:** `--max-model-len` at most 4096, the checkpoint's RoPE table.
- **Execution:** BF16, single GPU, FlashAttention only (head size 96 was checked
  only there), eager loop execution, synchronous scheduling, no prefix caching.
- **Not supported:** CUDA Graphs, quantization, tensor, pipeline or data
  parallelism, LoRA, speculative decoding, KV transfer, self-speculation.
- **Seeding:** The starting latent is a function of the request `seed` and the
  token position. Without a `seed` it comes from the request ID, so identical
  requests can differ, even with greedy sampling. Pass `seed` for repeatable
  output.
- **Opt-in switches:** `--additional-config '{"huginn_state_reuse": true,
  "huginn_fused_norm": true}'`, both off by default. No speed-up is claimed
  for either.
- **Evidence:** A tiny random model on L4 and the real checkpoint on L4 against
  the pinned Raven module, and throughput on L40S. One real-checkpoint BF16
  parity check, on a 32-token random prompt, exceeds its 5e-2 gate. No
  task-accuracy evaluation was run.

[Compatibility](compatibility.md#feature-gates)

## Looped Qwen3.8-27B (v3.1)

Looped Qwen3.8-27B retrofits a lightweight `v3.1` `gated_workspace` adapter
(`~240 MiB`, `62.8M` parameters) onto frozen `Qwen/Qwen3.8-27B`, splitting the
64 hybrid layers into 24 Prelude (`L0..23`), 16 recurrent Core (`L24..39`, 12
GDN + 4 full attention), and 24 Coda (`L40..63`) layers (`64 / 80 / 96`
effective layers for `1 / 2 / 3` passes). Frozen pass-0 Core weights are shared
by reference across extra passes (zero extra steady-state base-weight VRAM),
while per-pass attention KV caches and GDN recurrent states stay isolated.

```bash
VLLM_PLUGINS=rlt vllm-rlt serve /path/to/Qwen3.8-27B \
  --served-model-name looped-qwen38-27b --dtype bfloat16 \
  --generation-config vllm --seed 0 --async-scheduling \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.93 \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32]}' \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"],"looped_qwen":{"ckpt_path":"/path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors","num_passes":3}}'
```

Configure `looped_qwen.ckpt_path` (and optional fields such as `num_passes`,
`loop_cd_omega`, or `t_max`) via `--hf-overrides` or the model's `config.json`
(`--hf-overrides` merges per field so omitted `config.json` fields are
preserved). Set `VLLM_PLUGINS=rlt` if `vllm_looped_qwen38` is also installed in
the same environment (both register `LoopedQwen3_5ForCausalLM`). Send
`vllm_xargs.rlt_target_loops` (`1..T`) to control per-request decode depth
after the first output token; prefill and the first token always run at full
configured depth, and reduced-depth decode reuses the server's `num_passes`-folded
`rem_idx` gates and Coda LoRAs while gating `LoopCD-Hidden` per token.
Mixed-depth CODA batching is enabled whenever `LoopRuntimeConfig.unified_coda`
is `True` (default) on models with a CODA stage, allowing mixed-depth decode
cohorts to share a single batched `CODA` forward, and the model supports
`FULL_DECODE_ONLY` per-op CUDA Graphs. Single-GPU (`TP=1`) only;
`--no-enable-prefix-caching` is required (`_validate_runtime_config()` rejects
prefix caching because `MambaManager.cache_blocks_on_free()` can still publish
shallow-decode GDN blocks that contaminate a second full-depth continuation),
and RLT self-speculation, ReplaySSM, runtime LoRA, Eagle3, live multi-pass
weight reload, and packed Core are not supported. Live A100 `FULL_DECODE_ONLY`
GPU smoke parity (`128/128` serial + `64/64` post-turnover exact match) is
verified on pinned `vllm==0.35.0rc0`; the archived 3-wave serving benchmark
table used vLLM dev (`0.35.0rc1.dev316`).
[Full A100 qualification recipe](recipes/looped-qwen38-27b.md) ·
[Compatibility](compatibility.md#feature-gates)

## Choosing a Runtime Configuration

For reproducible validation, start with full-depth eager on the target
checkpoint. For graph latency, keep output and depth fixed and compare
a qualified capture configuration. For throughput under load, additionally
measure the natural batching workload. For quality-efficiency tradeoffs,
freeze a quality gate before testing shorter or adaptive depth. The public
recipes document these starting points and the evidence boundary. See
[Performance and Evaluation](performance.md) for recording tuned results.
