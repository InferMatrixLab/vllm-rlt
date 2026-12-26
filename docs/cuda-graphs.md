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

## Optional FULL prefill capacities

To let eligible prefill batches use FULL graphs, set `FULL_AND_PIECEWISE`
and add `[tokens, slots]` pairs to `additional_config`. For example, a
worker with PIECEWISE sizes `[64, 136, 264]` can request these capacities.

```json
{"rlt_prefill_capacities": [[64, 1], [128, 2], [256, 2]]}
```

Each pair reserves a token budget and a number of request slots. Choose
unique token widths within the model length, scheduler token budget and
largest configured PIECEWISE size. The slot count must fit both the token
width and the scheduler request limit. This path requires TP ≥ 2 and the
[direct graph contracts](#tensor-parallel-execution).

Omit the list to keep the existing prefill path. The parser also accepts
the experimental `rlt_prefill_backend` option for compatibility with #293
configurations (`auto` with a list or `piecewise` without one).

By default, the worker selects the smallest shared capacity that fits all
live tokens and requests, limits padding to twice the live token count and
prefers a smaller PIECEWISE bucket. A pair of 43- and 73-token prompts and
a single 123-token prompt can therefore replay the same `[128, 2]` graph.
A 129-token prompt uses PIECEWISE 136. The graph key includes the physical
capacity and operation so a decode graph of the same width stays distinct.

### Inkling eligibility

Inkling requires BF16 generation without early exit or routed expert
outputs, separate fixed KV storage for each pass and prefix caching
disabled. It uses Triton relative attention on SM80+ with SM100 kernels
disabled. The pinned backend needs equal dummy queries of at least 33
tokens each. Live queries may have different lengths as long as each
starts at zero, each contains at least two tokens and at least one reaches
33 tokens. Mixed batches, continuation chunks and coda remainders keep the
existing fallback path.

### Adding a model

1. Implement `supports_tp_graph_padding(runner)` on the model state and
   return true only for layouts that safely mask padded slots. The model's
   `create_loop_graph_capture` must return a `LoopGraphCapture` with
   `supports_piecewise=True` and a working PIECEWISE fallback.
2. Override `capacity_prefill()` on that capture to return a
   [provider](../vllm_rlt/worker/prefill.py). Inherit from `CapacityPrefill`
   for the default policy or declare a constant `PrefillPolicy` with the
   desired `max_padding_ratio` and `prefer_smaller_piecewise` values. Report
   local restrictions in `validate`. Before capture, the TP group checks the
   policy, capacities, fallback sizes, device capability and local errors.
3. Use only the shared scheduled spans in `supports_batch`. The worker
   filters out mixed and decode batches, then applies the policy to the
   capacities that all ranks captured successfully.
4. Return a plan from `create_plan` for each capacity. Declare persistent
   storage and scope any capture-only changes to `capture_scope`. Capture
   and replay both use the token capacity as `max_query_len`, while query
   offsets describe the actual rows. Pass `attn_groups` and `kv_cache_config`
   to `prepare_cached_attn_metadata` so the plan's `bind` can refresh borrowed
   views or call `build()` for native FULL metadata.

Each prepared batch reuses its binding across operations. Failed captures,
discarded profiles, TP pruning and KV replacement release the affected plans.
[Inkling](../vllm_rlt/models/inkling2/capacity_prefill.py) keeps its short
convolution row maps and attention tail guard inside the model adapter.

Kernel warmup is independent of this opt-in. With JIT warmup enabled, the
CUDA runner calls the model's optional `register_loop_warmup` after binding
KV. Inkling skips registration for self-speculation and SM100 kernels.
