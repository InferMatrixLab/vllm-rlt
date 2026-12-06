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
| FULL_AND_PIECEWISE | Combines FULL uniform decode and PIECEWISE mixed/prefill coverage. |

FULL capture requires compatible metadata and input storage. Prefill
attention can depend on live sequence lengths. Direct entries are keyed by
mode, operation variant, padded token count, and compatible tensor or
metadata layouts. The mixed Core path tries a packed replay when eligible,
then compact graph execution, then eager compact execution. Those graph
paths have model-specific gather, staging, and scatter hooks.
[Inkling capture hooks](../vllm_rlt/models/inkling2/packed_core_graph.py)

Ouro captures one FULL graph per decode bucket and loop depth. Eligible
CORE batches have one token per request, a common depth, and no adaptive
exit or shallow-terminal KV backfill. Graphs borrow the worker's block
tables and slot mappings and require a fixed KV pool. Prefill and other
CORE batches run eagerly.
[Ouro capture hook](../vllm_rlt/models/ouro_state.py)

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
