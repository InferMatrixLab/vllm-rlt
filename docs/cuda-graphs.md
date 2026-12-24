# CUDA Graphs

RLT captures eligible parts of loop execution on the GPU. A graph belongs
to an execution variant and shape. A different stage or layout can use a
different graph or execute eagerly.

## Worker Integration

`LoopWorker` saves the selected graph mode, copies the worker's config, and
sets native graph mode to NONE on that copy. The scheduler retains the
original config. `LoopModelRunner` owns the loop graph manager and uses the
upstream runner lifecycle, CUDA Graph wrappers, attention facilities, and
runtime context. Model-specific capture hooks provide buffers and variant
support.
[Loop worker](../vllm_rlt/worker/gpu_worker.py) · [Graph manager](../vllm_rlt/worker/cuda_graph.py)

## Execution Modes

| Mode | Loop execution |
| --- | --- |
| Eager / NONE | Execute the operation directly. Serves as the reference when checking graph behavior. |
| FULL | Captures supported uniform decode shapes. Block verification has a separate fixed query-width path when eligible. |
| PIECEWISE | Captures supported pieces, including compatible prefill and Core compute. Attention that needs live metadata can run around the captured sections. |
| FULL_AND_PIECEWISE | Combines FULL uniform decode and PIECEWISE mixed/prefill coverage. Eligible models may opt into FULL prefill capacities. |

FULL capture requires compatible metadata and input storage. Prefill
attention can depend on live sequence lengths. Direct entries are keyed by
mode, operation variant, padded token count, and compatible tensor or
metadata layouts. The mixed Core path tries a packed replay when eligible,
then compact graph execution, then eager compact execution. Those graph
paths have model-specific gather, staging, and scatter hooks.
[Inkling capture hooks](../vllm_rlt/models/inkling2/packed_core_graph.py)

## Capture, Warmup, and Replay

During setup the manager derives bounded buckets from the compilation
configuration, token limits, and request limits. Worker warmup prepares
supported per-operation entries and can create compact or packed Core
captures. Some warmup passes only profile memory. A live request receives
a captured entry only when its operation, input and metadata layout,
and padded size satisfy that entry's contract.

Replay reuses persistent storage when required. For other inputs the
manager copies live data into staging buffers allocated for capture.
It checks borrowed tensor addresses and validates metadata layout
before replay. Padding rounds a compatible workload up to a capture size.
It preserves the real token and request counts and excludes padding rows
from KV writes and output commit.
[Model runner input layouts](model-runner.md#input-preparation)

## Choosing a Mode

Use the [serving command](serving.md#cuda-graph-startup) to start with a
small bucket set. Missing entries, mismatched metadata, and unsupported
layouts can run eagerly. Larger buckets reserve more storage and may
perform extra padded work. When comparing modes, inspect startup capture
messages, compare token output with eager, and measure graph coverage
with the actual workload. Padding can change numerical rounding when
nearby logits produce competing token IDs.
[Profiling](profiling.md) · [Troubleshooting](troubleshooting.md#cuda-graphs-and-tracing)

## Automatic padding for Inkling

The existing graph configuration controls padding. With decode buckets
`[1, 2, 4, 8]`, five one-token decode requests can share the width-eight
FULL graph. A prefill chunk containing one token still counts as prefill.
PIECEWISE uses the **total live token count**. For example, 29 prefill
tokens and two decode tokens fit a 32-token graph. Attention keeps the
live query lengths, and only real rows own KV, loop state and sampling slots.

The worker classifies each execution group separately. Inkling Fixed and
VarLoop can use the same buckets, including groups from requests with
different decode budgets. Each Core graph belongs to a specific pass.
For overlapping prefill, the worker binds the scheduled start position
before preparing the graph inputs. Each request needs a single contiguous
query. Verification and packed Core retain their own dispatch rules.

### Tensor parallel execution

After startup capture, the workers exchange completed FULL and PIECEWISE
inventories and graph modes once on the TP CPU group. A bucket must cover every operation
and Core pass with compatible variants and layouts on every rank. Profile
captures do not count. The shared schedule selects the smallest compatible
bucket without a per-step collective. A missing common bucket keeps the
group eager. Check the `RLT shared TP graphs` startup message for coverage.

Once workers select a graph, a local row, input or metadata binding failure
stops the worker so its executor can tear down the group. A peer may already
have launched a captured collective. This applies equally to exact and
padded replay. Physical shape changes can affect floating-point rounding.

The direct path checks the following contracts.

- Per-pass Inkling KV, attention and short convolution must support masked
  slots and the captured metadata layouts. Shared KV and external transfer
  have different ownership rules.
- Context parallelism, split microbatches, fast prefill and speculation
  change token or row routing. Expert parallelism and LoRA add dispatch
  choices the direct graph inventory does not describe.
- The executor must propagate worker death even on a rank that does not
  return an RPC result. The pinned vLLM multiprocessing executor provides
  this monitor. External launchers keep their existing path.
- LoopWorker requires DP=1 and PP=1. Once native DP dispatch synchronizes
  token counts, a worker must preserve that descriptor. Any future DP
  padding needs to participate in the original size agreement.

The single-node checks use Inkling-2 Mini Fixed and Mini VarLoop with
TP2 and TP4. This test matrix does not establish TP8, multi-node or Ray
coverage.

### Optional FULL prefill capacities

With `FULL_AND_PIECEWISE`, add a list of `[tokens, slots]` pairs to
`additional_config`. For example, a worker with PIECEWISE sizes
`[64, 136, 264]` can request these independent capacities.

```json
{"rlt_prefill_capacities": [[64, 1], [128, 2], [256, 2]]}
```

Omitting the list keeps prefill on its existing path. Older launch files
may specify `rlt_prefill_backend` as `auto` with a list or `piecewise`
without one. Each width must be unique and fit the model length, token
budget and largest configured PIECEWISE size. Slots must fit the request
budget. This path requires TP ≥ 2 with the direct graph contracts above.

The worker chooses the smallest shared capacity that fits all live tokens
and requests. It limits padding to twice the live token count and prefers
a strictly smaller PIECEWISE bucket. A 43+73 batch and a single 123-token
prompt can both replay `[128, 2]`. A 129-token prompt uses PIECEWISE 136.
The global and prepared graph caches key FULL prefill by physical capacity
and operation. Only decode and verification use a fixed query width.

Inkling requires BF16 generation, per-pass fixed KV, prefix caching disabled,
and the Triton relative-attention path on SM80+ with SM100 kernels disabled.
It captures equal synthetic queries of at least 33 tokens with the pinned
vLLM version. Live batches may vary in length. Each query must start at zero
and contain at least two tokens, with at least one query reaching the
relative-attention threshold. Mixed batches, continuation chunks and coda
remainders keep the existing fallback path.

### Adding a model

1. Implement `LoopGraphCapture.capacity_prefill()` to return a
   [provider](../vllm_rlt/worker/prefill.py). The default returns `None`.
   Report local restrictions in `validate`. The TP CPU group checks device,
   capacities, fallback sizes and local failures before capture.
2. Implement `supports_batch` using only the shared scheduled spans. The
   worker owns padding policy, graph keys and the inventory intersection.
3. In `create_plan`, supply capture metadata, persistent storage, a scoped
   capture context and a live binding for each new prepared batch. Pass
   `attn_groups` and `kv_cache_config` to `prepare_cached_attn_metadata`.
   Profiling and KV reinitialization release these plans. The
   [Inkling implementation](../vllm_rlt/models/inkling2/capacity_prefill.py)
   owns the convolution row maps and the scoped attention tail guard.

Kernel warmup is independent of this opt-in. When vLLM enables JIT warmup,
the runner calls the model's optional `register_loop_warmup` after binding
KV. Inkling registers compatible attention and eager prefill specializations
with the vLLM registry. These registrations do not add replay capacities.
