# Scheduling Policy

The scheduler orders requests, selects an operation, and builds a legal batch
for that operation. These decisions use different inputs. Request ordering
is exposed through vLLM's scheduling policy. Stage preference and batch
formation are implementation policy.

## Scheduling Objectives

The policy tries to reduce the number of future dispatches while filling Core
batches with useful work. It also bounds ready-work delay, respects context
dependencies, and keeps progress possible under KV or slot pressure.
[Synchronization and interface](architecture.md#schedulerworker-interface)

## Loop-Level Continuous Batching

An inference request advances as a set of ready operations on token spans.
A dispatch selects one stage and collects eligible spans for that stage.
As requests progress or new work arrives, the next dispatch can have a
different set of spans. For example, a request finishing Core can move
toward Coda while another request enters Core at depth zero. Other ready
spans remain available for the next operation selection.

Compatible Core spans may share a dispatch even when their depths differ.
The scheduler still tracks each span's own depth, token positions, and
dependencies. The runner decides which of those rows can share a physical
forward. [CDB illustration](../README.md#how-rlt-works) ·
[Mixed-depth execution](model-runner.md#mixed-depth-batching)

## Request and Span Lifecycle

A waiting or preempted request can enter when an active slot and KV capacity
are available. An entry can be considered before it has a reservation. An
admitted span advances through the stages permitted by its layout. The
request stores committed progress separately from working spans and in-flight
submissions. A newly eligible operation records the current dispatch counter
for aging.

## Ready Queue Organization

The scheduler builds `ReadyQueueView` from authoritative request and span
state for a dispatch. It may rebuild it after a failed admission. The view
groups ready work by stage and within each stage by prefill or decode.
Core has an additional depth index.

```mermaid
flowchart LR
    READY["Dispatch-local ReadyQueueView"]
    READY --> P["Prelude: prefill / decode"]
    READY --> C["Core indexed by depth"]
    READY --> O["Coda: prefill / decode"]
    C --> C0["Depth 0: prefill / decode"]
    C --> C1["Depth 1: prefill / decode"]
    C --> CN["Further depths as configured"]
```

Each view keeps an ordered work list alongside its prefill/decode split. Coda
also groups eligible work by execution class, including speculation shape or
sampler kind when applicable.
[Ready view and statistics](../vllm_rlt/core/ready_queue.py)

## Request Ordering

`--scheduling-policy fcfs` uses arrival order within the scheduler's
eligibility groups. `--scheduling-policy priority` compares the request
priority first, with smaller values favored. The ready view sorts by its
priority key, arrival time, and chunk ID. Exact ties preserve insertion
order. A running request keeps precedence for admission and resource
ownership where the relevant candidate predicate requires it.

## Queue Statistics

| Field | Role |
| --- | --- |
| `num_ready_tokens` and `num_ready_spans` | Token and span counts used when assessing capacity and candidate size |
| `num_known_exit_tokens` and `num_known_exit_spans` | Ready Core work with a known terminal outcome or draft transition |
| `oldest_ready_dispatch` | Earliest ready timestamp in dispatch units |

Known Inkling exits are grouped by compatible Coda class. A final Ouro
Core can also count as a known exit. An unresolved learned gate cannot
promise an exit. Aging counts issued nonempty dispatches. The normal cutoff is 16
dispatches and falls to four when self-speculation is enabled. Block decode
has an additional allowance for its draft and target stages. Age can pick
overdue work without reordering the view.

## Operation Selection

The default `policy_a` tries the following rules from highest to lowest
priority. Each rule looks for a legal candidate and can yield to the next.

| Order | Rule | Intent |
| --- | --- | --- |
| 1 | `AGING_SUBMIT` | Submit overdue eligible work |
| 2 | `SAME_DEPTH_CORE_FULL` | Fill a same-depth Core batch |
| 3 | `CROSS_DEPTH_CORE_FULL` | Fill a compatible Core batch across depths |
| 4 | `CORE_FOR_CODA_MERGE` | Advance known exits when doing so can save a future Coda dispatch |
| 5 | `PRELUDE_FOR_CORE_REFILL` | Use Prelude to refill Core at depth zero |
| 6 | `CODA_FOR_PRELUDE_MERGE` | Advance Coda when its known successor can save a Prelude dispatch |
| 7 | `CODA_SUBMIT` | Submit a ready Coda cohort |
| 8 | `CORE_BEST_EFFORT` | Submit the best eligible Core batch |
| 9 | `PRELUDE_SUBMIT` | Submit a ready Prelude cohort |

Block speculation can reorder the final fallback rules, for example to
dispatch a leading pure-decode cohort with more eligible spans at the
highest competing priority. Internal tests compare `policy_b`, `policy_c`,
and `policy_d`. The service exposes FCFS and Priority, while the
operation-order alternatives stay internal. [Policy definition](../vllm_rlt/core/scheduling_policy.py)

## Batch Construction

Candidates respect both scheduled token and sequence-slot budgets. A batch
can be full on either limit. Compatibility also depends on the stage,
model capabilities, attention layout, and draft or verification class.
Best-effort Core considers the largest count of eligible spans and can
prefer a deeper batch on otherwise comparable candidates. Merge rules
check whether the successor can actually fit alongside waiting work.
Some reserved spans are indivisible. A token-total estimate alone cannot
establish a feasible merge.
[Batch builder](../vllm_rlt/core/batch_builder.py)

## Prefill Admission and Progress

The chunk limit comes from vLLM's scheduled token budget and long-prefill
threshold. The prefill window accounts for outstanding prompt tokens
weighted by their remaining Core passes. Under pressure it throttles new
prompt entry while letting admitted spans finish. Compatible prompt chunks
can run at different depths once their predecessors have finished the
required Core passes. The later chunk must see valid earlier KV at the
same depth.

## KV Reservation and Preemption

An entry acquires KV only when considered for dispatch. Conditional
optimizations recheck candidate legality after admission and undo
provisional entries when the expected batch no longer fits. Plain
submissions can fall back to another entry. In resource pressure the
scheduler can try a one-token prefill entry. After non-preempting choices
have failed, eligible running work can reclaim KV from a replayable
victim with no in-flight operations. [KV cache](kv-cache.md)

## Asynchronous Progress

Async scheduling publishes deterministic successors early. Sampling
introduces a placeholder and can make a next Prelude eligible for
ordinary decode. Exit decisions and valid output length remain
completion-dependent. A receipt for an already-advanced span cannot
enqueue the same successor again.
[Async implementation](../vllm_rlt/core/async_scheduler.py)

## Scheduling Examples

- With room for two Core rows, a compatible row at depth one and another
  at depth two can fill the batch if no eligible same-depth group fills it.
  The runner can choose packed or grouped execution.
- A partially filled Core depth-zero cohort can justify a Prelude
  dispatch when its successors can fill that cohort. Prelude cannot
  refill a deeper Core group directly.
- A ready span held back by repeated full Core work becomes an aging
  candidate when its dispatch cutoff is reached.
- When a prefix hit changes the admitted size and invalidates a
  conditional batch, rollback leaves live blocks intact so a simpler
  batch can run.

## Correctness Invariants

Every nonempty plan has one stage and valid ordered spans. Each span sees
its required predecessor state and owns the KV positions it can write.
Commit advances one contiguous prefix. An abort discards ready work and
waits for needed receipts before releasing live resources. Candidate
rollback leaves block tables, references, and request progress consistent.
[Scheduler tests](testing.md#cpu-regressions)
