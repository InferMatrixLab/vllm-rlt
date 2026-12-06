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

## Adaptive Computation

Decode depth can come from the checkpoint, a request's loop budget, or
a learned gate. Prefill and the first generated token use the checkpoint's
configured depth.

| Mode | How later decode depth is chosen |
| --- | --- |
| Fixed depth | Run the configured number of passes. Inkling Fixed Loop requires this depth. |
| Request-level budget | Set `rlt_target_loops` once for a VarLoop or Ouro request. Its later tokens use that budget. |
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

To serve fixed four-round Ouro-1.4B with packed KV, use the same checkpoint:

```bash
vllm-rlt serve ./ouro --served-model-name ouro --trust-remote-code \
  --dtype bfloat16 --attention-backend TRITON_ATTN --block-size 64 \
  --no-async-scheduling --enforce-eager --no-enable-prefix-caching \
  --no-enable-extensible-kv-cache --max-model-len 16384 --max-num-seqs 32 \
  --rlt-packed-kv
```

[Packed KV configuration](serving.md#ouro-packed-kv)

## Choosing a Runtime Configuration

For reproducible validation, start with full-depth eager on the target
checkpoint. For graph latency, keep output and depth fixed and compare
a qualified capture configuration. For throughput under load, additionally
measure the natural batching workload. For quality-efficiency tradeoffs,
freeze a quality gate before testing shorter or adaptive depth. The public
recipes document these starting points and the evidence boundary. See
[Performance and Evaluation](performance.md) for recording tuned results.
