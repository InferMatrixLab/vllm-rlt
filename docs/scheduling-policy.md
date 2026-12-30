# Scheduling Policy

vLLM-RLT exposes recurrent operations as independent scheduling units. The
scheduler decides which eligible work should advance next, and constructs a
legal batch for that work. Its two optimization objectives are to reduce
unnecessary dispatches and keep Core batches as wide as possible.

The implementation and test references in this guide are pinned to
`7ef24ba9066d56bdc9fca6f737ef2435fb6f3f7e`. The figures illustrate local
scheduling decisions. Measured execution and comparison protocols are
described in [Evaluation](#evaluation).

## Motivation

In conventional token-level scheduling, a model forward advances the selected
tokens through the model. A recurrent model can execute the same Core weights
multiple times, and different requests can have different target depths or exit
decisions. Treating the whole token forward as an indivisible scheduling unit
hides the intermediate batching opportunities. For example, in a cohort whose
target depths are 1, 2, 3 and 3, the number of useful rows at successive Core
depths is 4, 3 and 2. A runtime may compact or mask the remaining rows, but
cannot admit new work at these boundaries without exposing them to scheduling.

### Loop-Level Continuous Batching

Loop-level continuous batching (CDB) makes those boundaries visible. Once
compatible work becomes ready, a scheduler can fill a Core batch with spans at
the same or different depths. Each span retains its own position, depth and
state dependencies. This creates new opportunities, but also introduces more
dispatch boundaries and additional state-management work. Merely allowing
cross-depth batching is therefore insufficient: fragmented Prelude, Core and
Coda dispatches may erase the gain from adaptive computation.

![Token-level scheduling versus operation-level continuous batching](assets/scheduler/01-loop-level-batching.svg)

Both panels use the same seven requests, arrival order, target depths,
and budget of four Core rows. R1–R4 start together, and R5–R7 arrive
while the first token batch is in flight. The token-level path admits
R5–R7 in the next token batch. Once R5 is Core-ready, the loop-level
path can run its Core[0] together with R2–R4 at Core[1]. The third
Core dispatch combines Core-ready R6 and R7 at Core[0] with R3 and R4
at Core[2].

Both paths perform 12 useful Core visits. The upper columns are Core
passes within token batches, and the lower columns are scheduler
dispatches. The example isolates Core packing. Prelude, Coda, physical
forwards, and wall-clock timing are outside the figure.

## Scheduling Objectives

### Fill a Core batch

The **Core fullness** rules increase the useful width of the **current
Core dispatch**. They select already-ready Core spans at one depth or
across compatible depths. Same-depth execution can directly use the
KV layout for that pass. Packing across depths adds input and KV
routing work. The admitted batch is full when it reaches either its
token budget or its span budget.

![Same-depth and cross-depth Core work filling the current dispatch](assets/scheduler/core-full-overview.svg)

### Merge Coda or Prelude work

The **Coda and Prelude merge** rules reduce the number of **later
target-stage dispatches**. The scheduler first advances a producer
whose known successor can join compatible work already ready at the
target stage. A final Core pass can feed a Coda merge, and a sampling
Coda with a known continuation can feed a Prelude merge. The combined
target batch can remain partial.

![Coda and Prelude merge examples, each reducing three total dispatches to two](assets/scheduler/stage-merge-overview.svg)

Each example shows three local dispatches if the target work is submitted
separately, and two if it is merged. Both sequences include one producer
dispatch. The target stage itself goes from two dispatches to one.

**Core refill** is a distinct rule. It advances Prelude to add work to a
later Core[0] batch. It can improve Core width even when the resulting
batch stays below both budgets.

The objectives can conflict. A full Core batch may be available now
while another Core batch could produce a future Coda merge. The
scheduler uses ordered rules over current work and a few aggregate
counts. Dependencies, execution compatibility, capacities, and KV
lifetime constrain the available choices. Aging protects eligible
work using the dispatch counter.

## Scheduling Abstraction

![Scheduling state, ready work, rule selection and batch construction](assets/scheduler/02-scheduling-abstraction.svg)

### Request and Span Lifecycle

`LoopLayout` defines the model's operation boundaries, number of passes and
adaptive-depth capabilities. `LoopSpan` identifies a contiguous range of token
positions, its depth, prefill/decode role and relevant terminal or sampling
semantics. Depth is zero-based internally. Inkling has Prelude, repeated Core,
and Coda. Ouro has Core without separate Prelude or Coda; its learned gate can
decide the exit depth.

The authoritative state distinguishes committed request progress, working spans
and in-flight submissions. A new entry can be eligible before it acquires a KV
reservation. An already-reserved span advances only when its required
predecessors are satisfied. Completion commits a contiguous valid prefix;
tentative or in-flight work must not be mistaken for committed output.

Three separate decisions are involved:

| Decision | Meaning | Implementation |
| --- | --- | --- |
| Request ordering | Which requests are entitled to precede others within eligible groups? | `ReadyWork.request_sort_key`, vLLM FCFS/priority |
| Operation selection | Which scheduling rule should be attempted first? | `ScheduleOp`, `policy_order` |
| Batch construction | Which compatible spans fit and can legally execute? | `LoopBatchBuilder`, reservation and revalidation |

`LoopOp` names the three model operations, Prelude, Core, and Coda.
`ScheduleOp` names the nine rules used to choose work. For example,
`CORE_FOR_CODA_MERGE` selects a Core dispatch using an opportunity
at its successor stage. The executor and runner decide the physical
forward groups for the selected spans.

### Ready Queue Organization

For each dispatch, the scheduler constructs a `ReadyQueueView` from
authoritative request/span state. It can rebuild the view after a failed
admission. These are dispatch-local logical queues, not persistent independently
maintained physical queues.

For a model with L Core passes, the conceptual queue set is

$$
\mathcal Q=\{Q_{\mathrm{prelude}}, Q_{\mathrm{core}}^0,\ldots,Q_{\mathrm{core}}^{L-1},Q_{\mathrm{coda}}\}.
$$

Each stage/depth view separates prefill and decode work, $Q_i=(Q_i^P,Q_i^D)$, and also retains ordered work. Coda has additional compatibility groups keyed by depth (unless unified), speculative width and sampler class. A model without a boundary stage does not generate work for that stage.

![Dispatch-local queues by stage, depth and prefill/decode role](assets/scheduler/03-ready-queues.svg)

### Request Ordering

The public vLLM `--scheduling-policy fcfs` uses arrival order
within eligibility groups. `priority` compares request priority first,
favoring smaller values. The ready view sorts by priority key, arrival
time, and chunk ID, preserving insertion order for exact ties.
Eligibility and admission can distinguish running and waiting requests.
Aging can select an overdue span while keeping the view's ordering.
Request ordering controls precedence. The selected rule and packer
determine which other spans share the dispatch.

### Queue Statistics

| Field | Symbol | Use |
| --- | --- | --- |
| `num_ready_tokens` | $T$ | Token demand and capacity screening |
| `num_ready_spans` | $S$ | Span demand and capacity screening |
| `oldest_ready_dispatch` | $D_{old}$ | Dispatch-based aging |

The view aggregates these counts while organizing current ready work.
Token and span totals let the scheduler reject obviously underfilled groups
and screen merge opportunities before packing. For layouts with a Coda stage
and merging enabled, the view also indexes known Core exits by compatible
Coda key (`exits_by_coda`) so `CORE_FOR_CODA_MERGE` can identify possible
successors directly, while layouts without Coda or runs with merging disabled
skip that per-span exit indexing; the oldest dispatch identifies overdue work.
This uses information available to the scheduler without timing the GPU or
forecasting a gate outcome.

Core work counts as a known exit when it will produce a draft or when a
non-adaptive span is at its terminal depth. The merge rule further checks the successor
class and commit position. Ouro can have a terminal Core without a separate
Coda stage. An unresolved learned gate leaves the exit unknown.

## Decision Metrics

### Batch Capacity

Let $B_T$ and $B_S$ be the maximum scheduled tokens and spans per
dispatch. The scheduler takes the smaller of the configured scheduled
token limit (or `max_num_batched_tokens` when unset) and
`max_num_batched_tokens`. Its span budget comes from `max_num_seqs`. A
single request can contribute more than one eligible span in some layouts.
The active-request limit and the worker's padded row count are separate.

For a **single candidate batch** $b$, let $t_b$ and $s_b$ be its token and span counts. Its capacity constraints are

$$
t_b\le B_T,\qquad s_b\le B_S.
$$

For a legal nonempty batch, fullness means

$$
\operatorname{Full}(b)=(t_b=B_T)\lor(s_b=B_S).
$$

The implementation uses `>=` to screen aggregate work before packing.
A legal batch meets a budget exactly when it is full. Compatibility and
resource eligibility are checked separately.

### Estimated Dispatch Count

For a **group of work** $Q$, define $T(Q)=\sum_{i\in Q}t_i$ and $S(Q)=|Q|$. Unlike the counts of a single batch, these totals can exceed one dispatch's budget. The capacity-based lower bound on the number of dispatches required is

$$
\widehat N(Q)=\max\left(\left\lceil\frac{T(Q)}{B_T}\right\rceil,\left\lceil\frac{S(Q)}{B_S}\right\rceil\right).
$$

An empty group has a bound of zero. For example, if $B_T=64$ and span capacity is nonbinding, 160 tokens require at least three dispatches (64 + 64 + 32 if feasible). The formula does not solve the actual constrained packing problem.

### Estimated Dispatch Savings

Let $Q$ contain ready work at a target stage and $I$ be the distinct, predicted compatible successor work created by a candidate operation. The capacity-only merge estimate is

$$
\Delta\widehat N(Q,I)=\widehat N(Q)+\widehat N(I)-\widehat N(Q\uplus I),
$$

where $\uplus$ denotes disjoint concatenation of work items (not deduplication or a change in request state). A positive difference screens for a potential merge. Because this is a
**difference of lower bounds**, actual savings depend on legal packing.
The metric estimates target-stage submissions. It does not measure
the producing operation's GPU cost or the eventual overall schedule.

![Estimated dispatch savings and an indivisible-span counterexample](assets/scheduler/04-dispatch-metrics.svg)

In example A, 80 ready tokens and 48 incoming tokens have separate lower
bounds of two and one. Their combined bound is two. The pictured merge
requires spans that fit the indicated split.

### Packing Feasibility

In example B, the token budget is 10 and the span budget is nonbinding.
Waiting Coda spans have sizes 6 and 6, and incoming Coda spans have sizes
4 and 4. The aggregate estimates give $2+1-2=1$. An ideal packing pairs
each 6 with a 4. When both 4-token spans come first in FCFS order, greedy
packing instead produces `[4,4]`, `[6]`, and `[6]`. The saving disappears.

For Core-to-Coda merge, the builder checks the compatibility class and
distinct owners, then tests whole spans in future request order. For the
Prelude merge and Core refill rules, it checks the actual successor
pack and any applicable reservation-adjusted budgets. The count estimate
filters candidates before these checks.

## Operation Selection

Six rules look for a specific opportunity. Three fallbacks submit work
when no higher-priority rule yields a legal batch. All candidates must
pass packing and admission checks.

For a successor stage $X$, write $\Delta N_X$ for the
[estimated dispatch savings](#estimated-dispatch-savings)
$\Delta\widehat N(Q_X,I_X)$. Here $Q_X$ is ready work at that stage and
$I_X$ is the compatible work the candidate would make ready.

### Aging Submit

**Prevent starvation.** A ready span becomes overdue when its wait in
dispatches reaches the [threshold](#aging), $D-D_{\mathrm{ready},i}\ge \tau_i$.
**Submit** the oldest eligible overdue span as a required member of its
stage's batch. Other compatible work can share the batch.

![Starvation prevention: R1 reaches the waiting threshold and must be included in the dispatch](assets/scheduler/aging-submit.svg)

### Same-depth Core Full

**Trigger.** $\operatorname{Full}(b)$ and every span in $b$ is at the
**same Core depth**. **Submit** that Core batch. The direct path can
reuse the existing KV layout for that depth and use the normal attention
metadata preparation. Fullness is checked on the admitted batch.

![Core depth 1 fills the batch and can directly use its existing KV layout](assets/scheduler/05-same-depth-core-full.svg)

### Cross-depth Core Full

**Trigger.** $\operatorname{Full}(b)$ and $b$ contains **at least two
Core depths**. **Submit** one compatible logical Core batch when
cross-depth execution is enabled. The packed path does extra work to
gather rows and route each row to the KV state for its pass. For
example, Inkling can remap block tables and slot mappings over existing
KV blocks. The runner can also split the batch into separate execution
groups. [Mixed-depth execution](model-runner.md#mixed-depth-batching)

![Three depth groups fill one CORE dispatch. The packed path prepares the KV routing for their combined rows.](assets/scheduler/06-cross-depth-core-full.svg)

### Core for Coda Merge

**Trigger.** Ready Coda and known Core exits share a Coda class, and

$$
\Delta N_{\mathrm{coda}}>0.
$$

**Submit CORE first.** Count terminal or draft exits that own the next
commit position. Verify that the Coda spans have distinct owners and fit
as whole spans in the future queue order.

![Advance known Core exits so five incoming Coda tokens join three ready Coda tokens, giving estimated savings of one](assets/scheduler/07-core-for-coda-merge.svg)

### Prelude for Core Refill

**Trigger.** The nonempty Core[0] ready queue is below both budgets and
$\Delta N_{\mathrm{core}[0]}>0$. **Submit PRELUDE first.** Its eligible
successors must fit with the waiting Core[0] spans. Check chunk
dependencies and revalidate the combined pack after entry reservation.

![Two Prelude tokens refill a three-token Core[0] group, producing a wider batch that remains partial at five of eight](assets/scheduler/08-prelude-for-core-refill.svg)

### Coda for Prelude Merge

**Trigger.** The ready Prelude pack is partial, Coda has a known
continuation, and $\Delta N_{\mathrm{prelude}}>0$. **Submit CODA first.**
Each known continuation contributes one next-token Prelude span. The
combined pack must fit after prefill extensions and decode reservation.
EOS, stop conditions, and speculative state can exclude a continuation.
[Continuation predicate](../vllm_rlt/core/batch_builder.py)

![Sampling Coda provides one next-token Prelude span to join seven ready Prelude tokens, giving estimated savings of one](assets/scheduler/09-coda-for-prelude-merge.svg)

### Fallback Operations

Each fallback needs a legal nonempty batch. The usual order is
`CODA_SUBMIT` → `CORE_BEST_EFFORT` → `PRELUDE_SUBMIT`.

| Rule | Submit |
| --- | --- |
| `CODA_SUBMIT` | Ready spans from one compatible Coda class |
| `CORE_BEST_EFFORT` | Ready Core spans, including other depths where supported |
| `PRELUDE_SUBMIT` | Ready Prelude spans within admission and decode-reservation budgets |

![Three fallback rules submit eligible work at their own stage, even when each shown batch uses only two of eight slots](assets/scheduler/fallback-operations.svg)

[Fallback order under speculation](#fallback-order-under-speculation)

## Operation Priority

Several rules can have a legal candidate on the same dispatch. The
scheduler tries them in order and submits the first candidate that
passes validation and admission.

### Why the Default Uses This Order

1. **Prevent starvation first.** `AGING_SUBMIT` gives overdue eligible
   work a chance before a stream of full batches and merge opportunities
   can displace it again.
2. **Fill the current Core batch.** Try `SAME_DEPTH_CORE_FULL` before
   `CROSS_DEPTH_CORE_FULL`. Both can use a full batch budget, and the
   same-depth direct path can use the pass's existing KV layout. Packed
   cross-depth execution adds row and KV routing work. Both full-Core
   rules come before successor rules because policy A favors capacity
   used in the current dispatch over a saving in a later dispatch.
3. **Improve a successor batch.** Try `CORE_FOR_CODA_MERGE`, then
   `PRELUDE_FOR_CORE_REFILL`, then `CODA_FOR_PRELUDE_MERGE`. This order
   gives the first opportunity to combine downstream Coda work, the next
   to widen Core[0], and the last to reduce Prelude submissions. A
   rationale is to consolidate work closest to commit and feed the
   recurrent compute stage before optimizing input preparation.
   The fixed order sets the priority between rules. $\Delta N>0$ screens
   individual candidates at their own target stages. The relative
   order is a design hypothesis that needs a matched workload comparison.
4. **Keep work moving when the above rules yield.** The default fallback
   first submits ready Coda so a completed Core span can commit and
   produce a token when sampling is due. It then tries a Core batch of
   any legal width to advance active spans. Prelude comes last because
   it adds input to Core[0]. A Prelude that can improve an existing
   Core[0] batch already has a chance to run under the refill rule.

### Alternative Orders

The alternative orders test where to place successor rules relative to
full Core candidates. All four keep the same relative order among the
three successor rules. Comparing those three would require varying their
order on the same workload.

| Abbreviation | Rule |
| --- | --- |
| SF | SAME_DEPTH_CORE_FULL |
| CF | CROSS_DEPTH_CORE_FULL |
| CM | CORE_FOR_CODA_MERGE |
| PR | PRELUDE_FOR_CORE_REFILL |
| PM | CODA_FOR_PRELUDE_MERGE |

| Internal policy | Middle rule order | Design hypothesis |
| --- | --- | --- |
| A (`policy_a`, default) | SF → CF → CM → PR → PM | Current Core fullness first |
| B (`policy_b`) | SF → CM → PR → PM → CF | Preserve same-depth full, then favor merge and refill |
| C (`policy_c`) | CM → PR → PM → SF → CF | Prioritize merge and refill opportunities |
| D (`policy_d`) | SF → CM → PR → CF → PM | Allow Coda merge and Core refill before cross-depth full |

All four start with Aging and finish with basic submissions, subject to
the [speculation exceptions](#fallback-order-under-speculation). The
policy order and ablation switches are internal. The public
`--scheduling-policy` flag controls FCFS or request priority. The RLT parser accepts only the trace and
self-speculation keys described in [Serving](serving.md#launch-flags).
[Policy source](../vllm_rlt/core/scheduling_policy.py) ·
[Runtime configuration](../vllm_rlt/config.py)

![Policy orders and competing candidates](assets/scheduler/10-policy-priority.svg)

With a token capacity of eight, Core[0] and Core[1] each have four
tokens, Core[2] has three known exits, and Coda has five waiting tokens.
Policy A selects Core[0] plus Core[1] for eight tokens in the current
dispatch. Policies B, C, and D select the three known exits plus Core[0]
for seven tokens, creating a Coda merge opportunity of five plus three.
The regression checks the first dispatch. The realized benefit depends
on subsequent candidates and physical execution.
[Policy conflict tests](../tests/plugin/test_scheduler_merging.py)

### Fallback Order Under Speculation

- With the internal decode pipeline and no ready Coda, Prelude can
  precede Core if an eligible lookahead draft has at least the head
  Core's request priority.
- With block speculation and no ready Coda, a full Prelude pack
  containing prefill can precede an absent Core pack or a partial
  Core pack of equal or lower request priority.
- Otherwise, with block speculation and work ready at multiple stages,
  consider the pure-decode packs at the best head priority. If any
  contains an active block, try the pack with the most spans first.
  Ties follow the usual fallback order.

[Fallback implementation](../vllm_rlt/core/batch_builder.py) ·
[Speculation modes](speculative-decoding.md)

## Batch Construction

Once a rule identifies a candidate, the packer applies token and span
budgets, stage and depth restrictions, execution class, ownership,
dependencies, and prefill entry capacity. Request priority gives
eligible work precedence within those constraints. Spare capacity can
still serve other requests.

### Decode Reservation

With decode reservation enabled, the packer can keep token and span
space for compatible single-token decode owners. The local reservation
reduces the share available to prefill within the same dispatch. An
unreserved prefill entry can be shortened to fit. In eligible Prelude
packing, the downstream reservation reduces the current Prelude
budgets to leave room for ordinary decode already ready at Core[0].
Those downstream spans belong to requests outside the Prelude candidate.

![Decode reservation leaves room for compatible decode](assets/scheduler/11-decode-reservation.svg)

For example, a 1,024-token unreserved prompt and two one-token decode
spans can share a dispatch as 1,022 plus one plus one, given sufficient
span slots and a legal layout. The remaining two prompt tokens are
available for a future entry. The figure illustrates the first choice
under those assumptions.

### Entry Bounds and Revalidation

Already-reserved spans retain their planned length on the ordinary
packing paths. Splitting reserved prefill Coda is a separate internal
path and is disabled by default. Spare Prelude capacity can admit
consecutive prompt chunks when ownership, chunk bounds, and the prefill
window permit it. Their Core[0] operations still respect predecessor
dependencies.

The batch builder proposes work. `LoopScheduler` reserves new entries,
accounts for prefix hits, and revalidates the resulting batch before
dispatch. Existing reserved Core and Coda work reuses its KV slots.
[Batch builder](../vllm_rlt/core/batch_builder.py) ·
[KV lifetime](kv-cache.md)

## Scheduling Workflow

![Candidate selection, validation, reservation and resource-pressure fallback](assets/scheduler/12-scheduling-workflow.svg)

This pseudocode follows one scheduler call. The fallback sequence is
chosen on reaching the fallback rules, using the current builder.

```python
capacity = compute_prefill_capacity()
ready = collect_ready_work(capacity)
builder = build_candidate_view(ready, capacity)
failed = {}
fallback = None

for rule in policy_order(options, layout):
    if rule == CODA_SUBMIT and speculative_fallback_enabled:
        fallback = iter(builder.fallback_order())
    if fallback is not None:
        rule = next(fallback)
    while True:
        previous_failures = len(failed)
        for candidate in builder.candidates(rule):
            # candidates() yields only pre-reservation valid batches.
            batch = reserve_and_revalidate(rule, candidate, failed)
            if batch:
                return make_dispatch(batch)
            if len(failed) != previous_failures:
                break
        if len(failed) == previous_failures:
            break
        builder = rebuild_view_excluding_failed_entries(capacity, failed)
        if rule not in (AGING_SUBMIT, PRELUDE_SUBMIT, CORE_BEST_EFFORT):
            break

return try_minimum_prefill_then_eligible_preemption(failed)
```

`builder.candidates(rule)` validates each candidate against the current queue
and budget before yielding it. `reserve_and_revalidate` acquires KV entries
and calls `builder.is_candidate_valid` only when reservation drops or shortens
entries (or changes a refill candidate's reserved execution class). When
admission fails, rebuilding the view can expose another waiter for the unused
slot. `AGING_SUBMIT`, `PRELUDE_SUBMIT` and `CORE_BEST_EFFORT` can retry after
rebuilding. Other rules move on when they lose the candidate's admission. If a
candidate fails post-reservation revalidation without a new failed entry, the
scheduler can try the next candidate from the current view.

After exhausting the ordinary choices, the scheduler tries a one-token
entry for a blocked larger prefill. It then considers eligible running
work that can reclaim KV from a replayable victim. Without a legal
candidate it returns an empty plan.

A successful `LoopSchedulerOutput` carries one operation and ordered
spans. The runner translates it into physical execution groups, and
completion updates the recorded submission. The next dispatch builds a
new view. [Scheduler–worker interface](architecture.md#schedulerworker-interface)

## Progress and Resource Constraints

### Prefill Admission and Progress

Admission controls new prompt entries. Span progress controls ready operations
for admitted work. The prefill window counts outstanding Core token-visits.

$$
W_{\mathrm{outstanding}}=\sum_{i\in P}t_i\,(L_i-d_i-1),
$$

Here $P$ is the set of working prefill spans, $L_i$ is the span's
depth limit, and $d_i$ is its recorded completed depth. Before the
first Core pass, $d_i=-1$. With model depth $L$ and scheduled token
capacity $B_T$, the default window and token allowance are

$$
W_{\max}=2 B_T L,\qquad
C_P=\max\left(0,\left\lfloor\frac{W_{\max}-W_{\mathrm{outstanding}}}{L}\right\rfloor\right).
$$

$C_P$ is a token allowance for entry. Active-request slots, KV
capacity, and the chunk limit also apply. The base limit is the smaller
of $B_T$ and the configured long-prefill threshold. A zero or unset
threshold uses $B_T$.

With chunked prefill enabled, opt in to adaptive prefill with
`--long-prefill-token-threshold-adaptive`. The scheduler raises the base
limit to at least the integer share of `max_num_batched_tokens` per
unfinished request. The effective limit cannot exceed $B_T$ or
$\lfloor W_{\max}/L\rfloor$. Waiting and preempted requests count
towards the share. A finished request awaiting a worker receipt retains
its slot and KV until release, but no longer receives a share.

With adaptive prefill off, selection uses the configured chunk limit.
Selection, retries and reservations use the same limit throughout a dispatch.
The remaining window still constrains admission.

The scheduler sets its blocked flag when capacity reaches zero and
clears it at $\min(B_T,\lfloor W_{\max}/L\rfloor)$. While the flag is
set, ready reserved work takes precedence over new prefill. If there is
positive capacity and no ready reserved work, a legal prefill entry can
still advance. Existing chunks also obey their per-depth dependencies.
A later chunk's Core at depth $d$ becomes ready only after the
preceding active chunk completes at least depth $d$.

### Aging

This rule prevents starvation when repeated full-batch or merge
opportunities keep displacing otherwise eligible work.

Let $D$ count issued nonempty dispatches, and $D_{ready,i}$ be the
dispatch counter when work became eligible. Then $A_i=D-D_{ready,i}$.
Empty plans leave $D$ unchanged. Entry work that loses eligibility
has its readiness stamp cleared.

The base cutoff $A_0$ is 16 dispatches, or four with self-speculation.
When the configured draft count $K$ exceeds one, the cutoff for decode
is $A_0 + L_d(K-1) + (L-1)$. Here $L_d$ counts the draft stages
(one Core plus Prelude and Coda where present) and $L$ is the configured
Core depth. With $K=4$ and a three-pass Inkling layout, that gives 15
dispatches for decode while prefill keeps the base of four. Aging
still requires legal packing and resources. For layouts with
`prefer_running_core=True` under FCFS (Ouro and GLM-5.4), only already
admitted `RUNNING` work enters aging so unadmitted `WAITING` prompts do
not preempt in-flight chunked prefills or ready `CODA`; under `DP > 1`
stage lockstep, `_dp_stage_proposal` mirrors that filter and excludes
locally stalled ops (`DPStageCoordinator.stalled_ops`) from both aged and
preferred votes. When a rank has only stalled work, it casts a zero vote
(`None`); if all ranks cast zero votes (`chosen_op is None`), `schedule()`
clears `stalled_ops` so the stalled op retries on the next step rather than
livelocking on repeated local reservation failures.

### KV Reservation and Preemption

The scheduler reuses the vLLM KV manager. During entry reservation,
a prefix hit can shorten the actual span. For the two full-Core rules
and Prelude refill, the scheduler checkpoints new entries. If the
admitted work loses the required property, it restores those
provisional entries in reverse order. A basic submission can retain
successful reservations and skip failed entries if its candidate is
still legal.

Preemption is a resource-pressure fallback for eligible running work.
The scheduler considers a running victim only if it can replay the
victim, its spans have no in-flight operations, and it is outside the
selected batch. In particular, requests with committed output are ineligible
for replay when custom loop parameters reduce decode depth below
`layout.num_loops` or enable adaptive early exit (`exit_threshold < 1.0`).
[KV cache](kv-cache.md)

### Asynchronous Progress

`LoopAsyncScheduler` can make a deterministic successor ready on
submission, while the submitted operation is still in flight. Its
receipt is matched to the recorded submission, which indicates
whether the span already advanced. A learned exit and the committed
output length still depend on completion.

Eligible ordinary decode can submit its next Prelude using the previous
Coda's device sample before the CPU receives it. This requires one
outstanding sample and room within the length limits. Subsequent
operations of the new span wait for the parent Coda receipt to resolve
the dependency. Cancellation removes ready work and holds resources
needed by in-flight operations until their receipts arrive.
[Architecture](architecture.md#synchronous-and-asynchronous-execution) ·
[Model runner](model-runner.md)

## Scheduling Examples

These are synchronous examples from scheduler regressions. Each row
describes the ready view before one dispatch and what the receipt
makes eligible.

### Core Exits Join a Waiting Coda

Under internal policy C with a 64-token budget, 48 tokens on the last
Core depth can produce Coda work compatible with 16 tokens already
waiting there. Another 48-token Core span and a 64-token Prelude
entry are ready. The merge rule gives the known exit a chance before
the basic submissions.

| Dispatch | Ready work that matters | Rule | Emitted operation and spans | After completion |
| --- | --- | --- | --- | --- |
| First | Core[2] exit 48 and Coda 16 | `CORE_FOR_CODA_MERGE` | `CORE`, exit 48 | The exit span is ready for Coda in the target class. |
| Next | Coda 16 and the new Coda 48 | `CODA_SUBMIT` | `CODA`, waiting 16 plus exit 48 | Both spans commit their terminal work. |

The producer advance creates one legal 64-token Coda batch. The separate
Core and Prelude work remains eligible for subsequent dispatches.
[Core-to-Coda regression](../tests/plugin/test_scheduler_merging.py#L10)

### A Continuing Decode Joins Prelude

With capacity eight, the ready view contains a seven-token entry and
a decode at sampling Coda with known continuation.

| Dispatch | Ready work that matters | Rule | Emitted operation and spans | After completion |
| --- | --- | --- | --- | --- |
| First | Prelude entry 7 and Coda decode 1 | `CODA_FOR_PRELUDE_MERGE` | `CODA`, decode 1 | The sample becomes the next decode input, adding a one-token Prelude. |
| Next | Prelude entry 7 and Prelude decode 1 | `PRELUDE_SUBMIT` | `PRELUDE`, entry 7 plus decode 1 | Their successor Core operations become eligible. |

With this optimization disabled, the Coda fallback makes the same initial
choice in this fixture and the merge still occurs. Rule selection and
subsequent batch contents are separate assertions. A useful ablation
needs workloads where competing legal candidates actually select
different operations. [Coda continuation
regression](../tests/plugin/test_scheduler_merging.py#L77)

### A Prefix Hit Changes the Batch

In the rollback regression, an eight-token Ouro prompt initially fills
each four-pass Core dispatch at capacity eight. A repeat request can
reuse the first four cached positions. The admitted four-token suffix
no longer makes the full candidate valid, so the scheduler rolls it
back and admits the suffix via best-effort Core. Completion returns
the free-block count to its starting value in both cases.
[Prefix-hit regression](../tests/plugin/test_scheduler_rollback.py#L114)

## Evaluation

### Proposed Operation Ablation

The following matrix is proposed and has no measurements. Use the internal
configuration overrides in the scheduler tests to exercise the matrix.

| Group | Full rules | Merge and refill rules | Decode reservation |
| --- | --- | --- | --- |
| Baseline (normal fallback) | Off | Off | Off |
| Full only | On | Off | Off |
| Merge and refill only | Off | On | Off |
| Full + merge and refill | On | On | Off |
| Complete policy | On | On | On |

All arms keep dependency checks, aging, and KV safeguards. Record the
effective switches for every arm. For example, disabling the full-Core
rules also disables cross-depth best-effort packing. Compare A/B/C/D
with the same remaining settings. The internal Coda-to-Prelude switch
can provide a separate comparison for that particular merge rule.

### Measurement Protocol

Start with an equal-work deterministic CPU replay of stage dispatches,
Core width, and rule selections. Matching the checkpoint, workload,
and execution settings helps isolate scheduling changes across GPUs.
See [performance comparisons](performance.md#comparison) for guidance
on hardware and repetitions. Capture profiles separately.
Keep anomalous waves and report variability and failed
requests. Count physical forwards separately from logical dispatches
and report padding separately from useful rows. For variable depth,
record actual recurrent work and compare output quality.

| Metric | Interpretation |
| --- | --- |
| Prelude / Core / Coda dispatch count | Direct evidence for submission reduction |
| Effective Core batch width | Useful scheduled rows/spans per nonempty Core dispatch; define separate pure-decode and mixed populations |
| Physical forward count and actual useful rows | Whether logical batching maps to efficient GPU execution |
| Output throughput (tokens/s) | End-to-end result |
| TTFT / TPOT / ITL | Auxiliary latency diagnostics, not direct scheduling inputs |
| Actual Core visits, output agreement and task accuracy | Work and quality controls |

Use the native vLLM fixed-depth, RLT fixed-depth, and RLT variable-depth
comparison where appropriate. The fixed arms use the same checkpoint,
precision, loop depth, and resources. The variable arm also records
the actual depth distribution and first-token and prefill behavior.

The [W1–W7 workload definitions](../benchmarks/README.md#serving-benchmarks)
and [serving script](../benchmarks/run-serving.sh) give a reproduction
entry point. A report needs the software commit, checkpoint, hardware,
workload identity, baseline, effective configuration, and correctness
results. Publish matched results in [Performance](performance.md). The
operation ablations and GPU comparisons on this page are proposed.

## Implementation and Correctness

| Source | Responsibility |
| --- | --- |
| [`core/loop_types.py`](../vllm_rlt/core/loop_types.py), [`core/state.py`](../vllm_rlt/core/state.py) | Layout, spans and authoritative progress |
| [`core/ready_queue.py`](../vllm_rlt/core/ready_queue.py) | Dispatch-local ready views, classes, stats and aging |
| [`core/scheduling_policy.py`](../vllm_rlt/core/scheduling_policy.py) | Rule definitions, integer metrics and priority order |
| [`core/batch_builder.py`](../vllm_rlt/core/batch_builder.py) | Candidate generation and concrete feasibility checks |
| [`core/scheduler.py`](../vllm_rlt/core/scheduler.py) | Selection, reservation, dispatch, receipt and commit lifecycle |
| [`core/kv_reservation.py`](../vllm_rlt/core/kv_reservation.py) | Entry reservation checkpoint and rollback |
| [`core/async_scheduler.py`](../vllm_rlt/core/async_scheduler.py) | Early successor eligibility and placeholders |
| [`config.py`](../vllm_rlt/config.py) | Internal defaults and capability predicates |

### Correctness Invariants

Every nonempty dispatch has one stage and legal ordered spans.
Each span has valid predecessor state and owns its KV writes. The
scheduler commits a contiguous valid prefix and associates receipts
with the submitted spans. Cancellation and rollback preserve state
still in use and leave block references consistent. A candidate
whose actual reservation invalidates the local opportunity yields.

### Regression Cases

| What to inspect | Existing cases |
| --- | --- |
| Integer bounds and policy switches | `test_integer_metrics_and_slot_limit` and `test_ablation_switches` in [policy tests](../tests/plugin/test_scheduler_policy.py) |
| Conflicting choices | `test_policy_same_depth_full_vs_exit_merge` and `test_policy_cross_depth_full_vs_exit_merge` in [merge tests](../tests/plugin/test_scheduler_merging.py) |
| Full and partial refill, eligible depth | `test_c5_c6_prefill_refills_core` and `test_prelude_does_not_refill_a_deeper_core_even_when_cross_depth_fits` in [merge tests](../tests/plugin/test_scheduler_merging.py) |
| Real packing and predicted continuation | `test_coda_saving_uses_future_fcfs_order_for_indivisible_chunks`, `test_op5_requires_known_continuation`, and `test_op5_checks_successor_reservation_as_well_as_raw_capacity` in [merge tests](../tests/plugin/test_scheduler_merging.py) |
| Decode reservation and aging | `test_c10_prelude_decode_reservation_and_aging` and `test_c11_aging_under_sustained_full_core_counts_only_dispatches` in [aging tests](../tests/plugin/test_scheduler_aging.py), with downstream reservation in [batching tests](../tests/plugin/test_scheduler_batching.py) |
| Reservations, retirement, and late receipts | [Rollback](../tests/plugin/test_scheduler_rollback.py), [request lifecycle](../tests/plugin/test_scheduler_lifecycle.py), and [async regressions](../tests/plugin/test_scheduler_async.py) |

These cases check the behavior of specific fixtures. See the [CPU regression
setup](testing.md#cpu-regressions) for running them.

For execution-path details see [model runner](model-runner.md), [CUDA
graphs](cuda-graphs.md), [KV cache](kv-cache.md), and [speculative
decoding](speculative-decoding.md).
