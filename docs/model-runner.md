# Model Runner

The scheduler issues a logical stage and span list. The GPU runner groups
that work into physical executions, prepares inputs, and reconciles each
result with the original spans.

## Worker and MRv2 Integration

`LoopWorker` uses the upstream GPU worker lifecycle and constructs
`LoopModelRunner`, a subclass of the MRv2 runner. MRv2 retains its request
table, input buffers, block table, attention preparation, sampling
facilities, and asynchronous output objects. RLT applies worker request and
KV-table deltas once per logical dispatch, even if several execution
groups use them. Unrelated or dummy scheduler outputs use the upstream path.
[Worker](../vllm_rlt/worker/gpu_worker.py) · [Runner](../vllm_rlt/worker/model_runner.py)

## Input Preparation

`LoopInputBuilder` gathers request indices, positions, tokens, slot mappings,
and attention metadata for the active spans. A common contiguous span can
use the usual MRv2 row layout. Some mixed-depth or lookahead paths need
explicit positions and can present different chunks of the same request
at different depths. The builder checks layout eligibility, orders rows
for attention and Core variants, and reuses a prepared buffer only when
the new execution satisfies its layout and lifetime constraints.

A row is a worker-side view of a span position. Graph padding can add
rows beyond the scheduled work. Padding is excluded from real token
commit and receives the appropriate non-writing cache mapping.
[Input builder](../vllm_rlt/worker/input_batch.py)

## GPU Execution Paths

| Mechanism | What the runner does |
| --- | --- |
| [Asynchronous execution](#async-execution-and-resource-lifetime) | Retains device and host state through completion and can feed an eligible decode successor from the device sample. |
| [Packed Core](#mixed-depth-batching) | Packs compatible Inkling rows around shared layer work while retaining per-depth attention state. |
| [CUDA Graphs](cuda-graphs.md) | Replays captured operations for compatible shapes and metadata. |
| [Self-speculative decoding](speculative-decoding.md) | Stores uncommitted Inkling drafts and verifies them against deeper passes. |

The available path depends on the checkpoint, input layout, and serving
configuration. [Feature compatibility](compatibility.md#feature-gates)

## Direct and Packed Batches

| Path | Physical execution |
| --- | --- |
| Direct | Homogeneous groups can use their regular stage input and metadata. Core groups can be keyed by depth, terminal variant, and draft status. |
| Packed/compact Core | The Inkling adapter gathers and partitions compatible mixed-depth rows, executes shared layer work, applies the appropriate per-depth attention, and scatters row results. |
| Grouped | If an eligible packed layout cannot be built, the runner processes separate execution groups. Ouro Core groups by request because its outputs can exit independently. |

A logical dispatch therefore can lead to more than one physical forward.
For example, a mixed-depth Core plan with unsupported explicit positions
can use groups keyed by depth. A compatible Inkling plan can combine
shared layer work on its packed path. Coda separates manual draft and
verification groups and assigns repeated request occurrences to distinct
lanes.
[Group construction](../vllm_rlt/worker/model_runner.py) ·
[Compact Core](../vllm_rlt/models/inkling2/compact_core.py)

### Mixed-Depth Batching

The scheduler can select Core spans at different depths for one logical
dispatch. The packed Inkling path gathers compatible rows and shares
layer work across them. Each row still uses its own token position and
the attention state for its pass. The adapter routes terminal rows toward
Coda and stores continuing rows for the next Core operation.

Mixed-depth execution can include eligible prefill and decode work.
Per-pass KV and supported input layouts are required for packed execution.
If a selected plan cannot use the packed layout, the runner can execute
separate compatible groups. [Feature gates](compatibility.md#feature-gates) ·
[Per-pass KV](kv-cache.md#inkling-attention-and-convolution-layouts)

## State Routing

`LoopExecution` carries the step context through the upstream forward.
The runner maintains intermediate state per request and token start.
Model adapters stage state in appropriate buffers and recover or route it
to the next phase. Inkling separates persistent decode slots, reusable
batch state, and packed row routing. Prepared buffers and graph slots have
their own storage lifetimes. Cancellation, rejected lookahead, and request
finish can invalidate the saved state.
[Execution context](../vllm_rlt/worker/loop_execution.py) ·
[Inkling state](../vllm_rlt/models/inkling2/state.py)

## Sampling

A prefill-only Coda can complete state without producing a token. A
sampling Coda runs the model's output projection and the MRv2 sampler.
Ouro exposes a final or early-exit Core result directly for sampling.
The runner returns per-request tokens or logprobs and aligns exit depths
with submitted spans. Draft samples remain separate until verification.
[Speculative decoding](speculative-decoding.md)

## Async Execution and Resource Lifetime

Device execution and CPU receipt are separate events. With
`--no-async-scheduling`, the scheduler waits for each runner receipt.
An intermediate receipt can arrive while its kernels are still running.

Prefill and decode share the same async queue. Once the worker has the
last pass of a non-final prompt chunk, the scheduler can enqueue the next
chunk in order. This also works without prefill pipelining. The host
publishes each prefix only after its last pass returns. When a stateful
cache needs to preserve a partial block or checkpoint, the next allocation
waits for that receipt.

The final prompt chunk produces the first token. As with later decode
tokens, the worker can already use the device sample for the next position
while the host checks for a stop.

For asynchronous Inkling decode, Coda at position 8 can feed its device
sample directly to Prelude at position 9. With the default queue depth of
two, those operations fill both slots. The host collects the Coda result
and checks for a stop before submitting Core[0] at position 9.

With `--async-scheduling-depth 3`, an eligible request can use the third
slot for Core[0] before the host reads token 43. The compute stream orders
Core[0] after Prelude. Only the host can commit token 43. If it stops the
request, the scheduler drains both early operations before freeing KV.

![Inkling decode at queue depths two and three](assets/inference/inkling-async-depth.svg)

Across loop models, fixed-depth decode without self-speculation can run
one position ahead. The pending sample takes one queue slot. The remaining
slots can hold the next position's passes, including the final Core or Coda
that samples the next token. For example, a single-pass Core-only model
can queue both samples at depth two. With a Prelude, one Core and a Coda,
the same overlap takes four slots.

The device runs the passes in order, including when they share KV. The
host commits samples in order. If the earlier token stops the request or
the request is cancelled, the scheduler discards the later result and
waits for all submitted work to drain before freeing KV.

Measure any remaining gap on the [GPU timeline](profiling.md).

Input source buffers used through unified virtual addressing (UVA) stay
alive through recorded CUDA completion events.
Graph replay stages compatible data into captured buffers, whose addresses
must survive the replay. The runner applies finished-request and discarded
state records before delivering the next operation to the adapter.
[CUDA graphs](cuda-graphs.md) · [KV lifetime](kv-cache.md)
