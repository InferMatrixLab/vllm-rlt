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
| FULL_AND_PIECEWISE | Uses FULL for uniform decode and eligible Inkling prefill groups. Other compatible prefill and mixed groups use PIECEWISE. Ordinary TP decode can also use PIECEWISE when no FULL bucket fits. |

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

### FULL prefill on one GPU and under TP

With `FULL_AND_PIECEWISE`, Inkling can capture an additional FULL graph
per loop operation for eligible sizes in the resolved
`prefill_cudagraph_capture_token_sizes` grid. This increases startup time
and graph memory. Use a smaller grid to limit that cost. The startup log
lists the captured `(tokens, requests)` pairs under `RLT FULL prefill`.

For each token count the adapter chooses the largest divisor up to
`max_num_seqs` that leaves at least two tokens per dummy query. The bucket
size bounds the longest live query. Every attention layer must select the
prefill kernel at that bound. This path requires BF16 Triton attention,
independent per-pass KV, compatible Short Conv buffers and prefix caching
off. DP, KV transfer and speculative decoding keep their existing paths.

The worker chooses the smallest FULL bucket that fits both dimensions,
up to twice the live token count. A smaller PIECEWISE bucket wins.
For example, a capture with 128 tokens and two request slots can run
`64 + 64`, `43 + 73` or a single 123-token prompt. The worker updates
the convolution row maps and uses the live query offsets, lengths and
KV views. A mixed group, a resumed chunk or a one-token row keeps the
usual dispatch path.

A single GPU checks its own rows before selecting FULL. TP ranks agree
on capture shapes before recording graphs and keep only complete shared
captures. Once TP has selected a width, an incompatible local row stops
the worker. Replacing KV storage invalidates captures and prepared inputs.

### Tensor parallel execution

At startup, TP workers exchange their completed FULL and PIECEWISE
captures and graph modes once on the CPU group. Only buckets with compatible
variants and layouts for every operation and Core pass on every rank survive.
Profile captures do not count. Check the `RLT shared TP graphs` startup log
for the common buckets. Selection needs no per-step collective.

With `FULL_AND_PIECEWISE`, ordinary TP decode first looks for the smallest
shared FULL bucket that fits the request count. If none fits, it tries the
smallest shared PIECEWISE bucket that fits the live tokens. For example, with
FULL sizes `[1, 2, 4]` and PIECEWISE sizes `[8, 16]`, five one-token requests
use PIECEWISE 8, twelve use PIECEWISE 16, and seventeen run eagerly. Adding
FULL 8 makes the five-request batch use FULL 8 again.

Keep FULL buckets for common decode widths. Only FULL decode can reuse
prepared inputs across Core passes. The extra lookup does not capture new
graphs or change TP1, KV transfer, packed Core or verification dispatch.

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
- LoopWorker requires PP=1 globally and DP=1 for all models except GLM-5.4
  CUDA (`LoopDPCudaGraphProxy` + `coordinate_dp_graphs` synchronize stage graph
  modes and padded token widths across DP ranks when `TP=1`, `PP=1`). Once
  native DP dispatch synchronizes token counts, a worker must preserve that
  descriptor.

The single-node checks use Inkling-2 Mini Fixed and Mini VarLoop with
TP2 and TP4. This test matrix does not establish TP8, multi-node or Ray
coverage.
