# KV Cache

vLLM allocates and frees the physical blocks and tracks prefix-cache references.
RLT determines when those slots are needed, which model stage writes them,
and when a span has completed enough work for its prefix to be reused.

## Allocation and Rollback

A scheduler entry can look up computed prefix blocks before a request is
known to the worker and before it has committed progress. A reservation
then uses vLLM's `allocate_slots` with delayed prefix publication. Entry
allocations cover later stages for the span. Reserved Core and Coda work
normally reuses those slots.

A conditional batch can fail after a tentative entry changes its token
count or capacity. An `EntryCheckpoint` restores request progress,
truncates provisional block-table and zeroing changes, and releases added
blocks and copy-on-write references. Existing reservations remain live.
For a resumed preempted request, the scheduler rebuilds progress from
available prefix state and replayable tokens.
[KV reservation](../vllm_rlt/core/kv_reservation.py)

## Inkling Attention and Convolution Layouts

| Layout | Attention KV |
| --- | --- |
| Per-pass | Each recurrent Core pass has its own KV storage for the token positions it processes. |
| Shared | Core passes write the same attention cache positions in sequence. A later pass overwrites the earlier pass in that slot. |

Prelude and Coda retain their stage-specific cache semantics. Inkling's
short-convolution history is separate from attention KV and retains its
own pass-specific state. Shared attention KV does not make those
convolution histories interchangeable. The mixed packed path and block
verification require per-pass attention KV.
[Animated example](model-recipes.md#inkling-loop-execution) · [Feature gates](compatibility.md#feature-gates)

## Chunked Prefill and Prefix Reuse

Prompt chunks occupy successive positions. A later chunk cannot run Core
depth \(d\) before the preceding active chunk has completed Core depth
\(d\). The earlier chunk's key/value entries must be visible to attention
at the required depth. Async submission can exploit known data
dependencies, while the logical prefix advances only with ordered
terminal completions.

At terminal prefill, the scheduler publishes eligible blocks up to the
completed prompt position. Upstream prefix caching determines matching
block hashes and allocates references when enabled. A provisional or
partially executed entry does not publish cache state. Worker bookkeeping
carries new and cached block IDs to MRv2.

The terminal operation also publishes eligible blocks containing generated
tokens. Publication extends through verified positions that ran every Core
pass and stops before the first shallow decode position. The KV coordinator
applies each group's alignment and retention rules to this committed prefix.
For hybrid layouts, vLLM's `prefix_cache_retention_interval` also limits how
far a prefix can be reused. Default sparse retention keeps only prompt
boundaries in Inkling's sliding-window and short-convolution groups. Set the
interval to `None` to retain generated boundaries in these groups and reuse
prior answers. For layouts with a Mamba group, the scheduler publishes only
prompt KV. When loops share one KV cache, a hit reproduces the chunking of
the original decode rather than a single cold prefill.

## Ouro Early Exit

Ouro evaluates the exit gate on decode. At the selected exit depth, the
adapter uses that pass's K/V to backfill deeper caches that the token
skipped. This keeps the history available for later tokens that run
deeper. A fixed request budget uses the same depth for every subsequent
decode token, so only the caches up to that depth receive the new K/V.
Prefix caching publishes the full-depth prompt.
[Ouro adapter](../vllm_rlt/models/ouro/model.py)

## Speculative Writes and Release

A speculative block can reserve extra positions so verification can run
on candidate tokens. Verification advances the committed position by the
accepted prefix plus the replacement or bonus token. Speculative suffix
positions beyond that boundary are invalid for subsequent reads. The
worker discards transient state as required and later work uses the
committed lengths when rewriting slots. This logical invalidation is
separate from physical page reclamation.
[Acceptance and rejection](speculative-decoding.md#acceptance-and-rejection)

On finish or cancellation the scheduler keeps blocks until submitted
work that can access them has completed. KV pressure can also preempt a
replayable request with no in-flight work, freeing its blocks before
restarting admission. A rollback of an unsubmitted reservation does not
wait for a GPU receipt.
