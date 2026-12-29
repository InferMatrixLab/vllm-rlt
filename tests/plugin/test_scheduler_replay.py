"""Deterministic scheduling replay baseline for structural and policy changes (P1).

Keeps all replay recording strictly in test code: plain tuples, stable per-instance
request identities, logical dispatch vs diagnostic policy separation, and drain checks.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from tests.plugin._scheduler_helpers import aborted, request


class ReplayTrace(NamedTuple):
    dispatches: tuple[tuple[Any, ...], ...]
    policy_labels: tuple[tuple[int, Any], ...]
    commits: tuple[tuple[Any, ...], ...]
    drain: tuple[Any, ...]


def _span_record(span: Any, instance_id: tuple[str, int]) -> tuple[Any, ...]:
    return (
        instance_id,
        span.chunk_id,
        span.token_start,
        span.token_count,
        span.depth,
        span.prefill,
        span.last_core,
        span.sample,
        span.check_exit,
        span.propose_draft,
        span.draft_coda,
        span.block_start,
    )


def _dispatch_record(
    sub_id: int, plan: Any, span_instances: tuple[tuple[str, int], ...]
) -> tuple[Any, ...]:
    from vllm_rlt.core.output import can_run_transfer_only

    cached = plan.scheduled_cached_reqs
    cached_deltas = tuple(
        (rid, tuple(len(g) for g in blocks) if blocks else (), num_comp)
        for rid, blocks, num_comp in zip(
            cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True
        )
    )
    new_reqs = tuple(
        (r.req_id, tuple(len(g) for g in r.block_ids)) for r in plan.scheduled_new_reqs
    )
    return (
        sub_id,
        plan.op,
        tuple(
            _span_record(span, inst) for span, inst in zip(plan.spans, span_instances, strict=True)
        ),
        plan.requires_async_masking,
        plan.force_eager,
        new_reqs,
        cached_deltas,
        tuple(sorted(plan.finished_req_ids)),
        tuple(sorted(plan.discarded_states.items())),
        can_run_transfer_only(plan),
    )


def _default_result(sub_id: int, plan: Any, _instances: tuple[tuple[str, int], ...]) -> Any:
    from vllm_rlt.core.output import LoopModelRunnerOutput

    req_ids = [span.request_id for span in plan.spans]
    sampled: list[list[int]] = []
    draft_tokens: dict[str, int] = {}
    for idx, span in enumerate(plan.spans):
        tok = 40 + ((sub_id * 7 + idx) % 19)
        if span.draft_coda:
            sampled.append([])
            draft_tokens[span.request_id] = tok
        elif span.sample:
            if span.verifies_block:
                # Deterministic partial/full acceptance bounded by block width.
                width = span.token_count
                accept = max(1, min(width, (sub_id % width) + 1))
                sampled.append([tok + j for j in range(accept)])
            else:
                sampled.append([tok])
        else:
            sampled.append([])
    return LoopModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        draft_tokens=draft_tokens,
    )


def replay_scheduler(
    scheduler: Any,
    events: list[tuple[int, str, Any]],
    *,
    queue_depth: int = 1,
    make_result: Callable[[int, Any, tuple[tuple[str, int], ...]], Any] | None = None,
    max_steps: int = 400,
) -> ReplayTrace:
    """Run deterministic arrivals, aborts, KV pressure, and receipts to full drain."""
    result_fn = make_result or _default_result
    pending_events = deque(sorted(events, key=lambda e: e[0]))
    in_flight: deque[tuple[int, Any, tuple[tuple[str, int], ...]]] = deque()
    generations: dict[str, int] = {}
    active_instance: dict[str, tuple[str, int]] = {}
    arrival_seq = 0
    dispatches: list[tuple[Any, ...]] = []
    policy_labels: list[tuple[int, Any]] = []
    commits: list[tuple[Any, ...]] = []
    sub_id = 0
    step = 0
    pool = scheduler._kv_cache_manager.block_pool

    def consume_one_receipt() -> None:
        sid, plan, span_instances = in_flight.popleft()
        inst_by_req = {
            span.request_id: inst for span, inst in zip(plan.spans, span_instances, strict=True)
        }
        outputs = scheduler.update_from_output(plan, result_fn(sid, plan, span_instances))
        committed = tuple(
            (
                inst_by_req.get(
                    out.request_id, active_instance.get(out.request_id, (out.request_id, -1))
                ),
                tuple(out.new_token_ids),
                out.finish_reason,
            )
            for client_out in outputs.values()
            for out in client_out.outputs
        )
        live_after = tuple(
            (
                active_instance[rid],
                st.request.num_computed_tokens,
                len(st.request.output_token_ids),
                st.request.num_output_placeholders,
                st.num_in_flight_spans,
                tuple(
                    (cid, w.completed_depth, w.next_op, w.next_depth) for cid, w in st.spans.items()
                ),
            )
            for rid, st in scheduler._request_states.items()
        )
        commits.append((sid, committed, live_after, pool.get_num_free_blocks()))

    while step < max_steps and (
        pending_events
        or scheduler.has_requests()
        or in_flight
        or scheduler._req_ids_to_remove_from_worker
    ):
        while pending_events and pending_events[0][0] <= step:
            _, kind, payload = pending_events.popleft()
            if kind == "add":
                req = payload()
                req.arrival_time = float(arrival_seq)
                arrival_seq += 1
                gen = generations.get(req.request_id, 0)
                generations[req.request_id] = gen + 1
                active_instance[req.request_id] = (req.request_id, gen)
                scheduler.add_request(req)
            elif kind == "abort":
                scheduler.finish_requests([payload], aborted())
            else:
                raise ValueError(f"Unknown replay event kind {kind!r}")

        scheduled_spans = False
        if len(in_flight) < queue_depth and (
            scheduler.has_requests() or scheduler._req_ids_to_remove_from_worker
        ):
            plan = scheduler.schedule()
            has_activity = bool(
                plan.spans
                or plan.finished_req_ids
                or plan.discarded_states
                or plan.kv_connector_metadata is not None
                or plan.has_pending_kv_transfers
            )
            if has_activity:
                span_instances = tuple(active_instance[span.request_id] for span in plan.spans)
                dispatches.append(_dispatch_record(sub_id, plan, span_instances))
                policy_labels.append((sub_id, scheduler.last_selected_op))
                if plan.spans:
                    in_flight.append((sub_id, plan, span_instances))
                    scheduled_spans = True
                sub_id += 1

        if in_flight and (
            len(in_flight) >= queue_depth or not scheduled_spans or not scheduler.has_requests()
        ):
            consume_one_receipt()
        step += 1

    while in_flight:
        consume_one_receipt()
    if scheduler._req_ids_to_remove_from_worker:
        cleanup = scheduler.schedule()
        if cleanup.finished_req_ids or cleanup.discarded_states:
            dispatches.append(_dispatch_record(sub_id, cleanup, ()))
            policy_labels.append((sub_id, scheduler.last_selected_op))

    drain = (
        scheduler.has_requests(),
        len(scheduler._request_states),
        pool.get_num_free_blocks(),
        pool.num_gpu_blocks - 1,
        tuple(sorted(scheduler._req_ids_to_remove_from_worker)),
        len(scheduler._submissions_by_output_id),
        len(scheduler._cow_retained_by_output_id),
    )
    return ReplayTrace(tuple(dispatches), tuple(policy_labels), tuple(commits), drain)


def first_trace_diff(
    left: ReplayTrace, right: ReplayTrace, *, include_policy_labels: bool = False
) -> tuple[str, int, Any, Any, Any] | None:
    """Return ``(section, index, preceding, left_item, right_item)`` for first mismatch."""
    sections = ["dispatches", "commits"]
    if include_policy_labels:
        sections.append("policy_labels")
    for name in sections:
        seq_l = getattr(left, name)
        seq_r = getattr(right, name)
        for idx in range(max(len(seq_l), len(seq_r))):
            item_l = seq_l[idx] if idx < len(seq_l) else None
            item_r = seq_r[idx] if idx < len(seq_r) else None
            if item_l != item_r:
                prev = seq_l[idx - 1] if idx > 0 and idx - 1 < len(seq_l) else None
                return (name, idx, prev, item_l, item_r)
    if left.drain != right.drain:
        return ("drain", 0, None, left.drain, right.drain)
    return None


def _assert_clean_drain(trace: ReplayTrace) -> None:
    has_reqs, live, free, usable, pending_fin, subs, cow = trace.drain
    assert not has_reqs and live == 0
    assert free == usable
    assert pending_fin == () and subs == 0 and cow == 0


def _make_ouro_triton_scheduler(scheduler_config_factory, *, speculative_tokens: int = 2):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

    cfg, kv = scheduler_config_factory(
        async_scheduling=True,
        ouro=True,
        speculate=True,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        additional_config={"rlt_speculative_tokens": speculative_tokens},
    )
    cfg.parallel_config.world_size = 1
    cfg.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.TRITON_ATTN, backend_per_kind={}
    )
    return LoopAsyncScheduler(cfg, kv, None, 4, 4)


def _scenario_specs(scheduler_factory, scheduler_config_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)

    def make_req(rid: str, **kwargs):
        return lambda: request(rid, **kwargs)

    def make_temp_req(rid: str, temperature: float, **kwargs):
        def _build():
            req = request(rid, **kwargs)
            req.sampling_params.temperature = temperature
            return req

        return _build

    def ouro_early_exit_result(sub_id, plan, _instances):
        from vllm_rlt.core.output import LoopModelRunnerOutput

        sampled = []
        for idx, span in enumerate(plan.spans):
            tok = 50 + ((sub_id + idx) % 13)
            if span.request_id == "A" and span.check_exit and span.depth == 1:
                sampled.append([tok])  # Deterministic early exit at CORE[1].
            elif span.sample:
                if span.verifies_block:
                    sampled.append([tok, tok + 1])
                else:
                    sampled.append([tok])
            else:
                sampled.append([])
        return LoopModelRunnerOutput(
            req_ids=[sp.request_id for sp in plan.spans],
            sampled_token_ids=sampled,
        )

    return {
        "sync_staggered_mixed_depth_chunked": lambda: (
            scheduler_factory(
                async_scheduling=False,
                long_prefill_token_threshold=4,
                max_num_seqs=4,
                max_num_batched_tokens=8,
            ),
            [
                (0, "add", make_req("r1", loops=3, prompt=[1, 2, 3, 4, 5, 6], max_tokens=2)),
                (1, "add", make_req("r2", loops=1, prompt=[7, 8, 9], max_tokens=2)),
                (3, "add", make_req("r3", loops=2, prompt=[10, 11, 12, 13, 14], max_tokens=2)),
            ],
            1,
            None,
        ),
        "async_staggered_mixed_depth_chunked": lambda: (
            scheduler_factory(
                async_scheduling=True,
                prefill_lookahead=True,
                long_prefill_token_threshold=4,
                max_num_seqs=4,
                max_num_batched_tokens=8,
            ),
            [
                (0, "add", make_req("r1", loops=3, prompt=[1, 2, 3, 4, 5, 6], max_tokens=3)),
                (1, "add", make_req("r2", loops=1, prompt=[7, 8, 9], max_tokens=2)),
                (4, "add", make_req("r3", loops=2, prompt=[10, 11, 12, 13, 14], max_tokens=2)),
            ],
            2,
            None,
        ),
        "priority_and_aging": lambda: (
            scheduler_factory(
                async_scheduling=False,
                policy="priority",
                max_num_seqs=3,
                max_num_batched_tokens=2,
            ),
            [
                (0, "add", make_req("low", loops=3, prompt=[1, 2], max_tokens=2, priority=10)),
                (0, "add", make_req("hi1", loops=3, prompt=[3, 4], max_tokens=5, priority=0)),
                (0, "add", make_req("hi2", loops=2, prompt=[5, 6], max_tokens=5, priority=0)),
            ],
            1,
            None,
        ),
        "ouro_early_exit_and_p0_mixed_block": lambda: (
            _make_ouro_triton_scheduler(scheduler_config_factory, speculative_tokens=2),
            [
                (0, "add", make_req("A", threshold=0.5, prompt=[1, 2, 3], max_tokens=3)),
                (0, "add", make_req("B", loops=4, prompt=[4, 5, 6], max_tokens=3)),
            ],
            2,
            ouro_early_exit_result,
        ),
        "inkling_block_k2": lambda: (
            scheduler_factory(
                async_scheduling=True,
                speculate=True,
                additional_config={"rlt_speculative_tokens": 2},
                max_num_seqs=4,
                max_num_batched_tokens=16,
            ),
            [
                (0, "add", make_req("b1", loops=3, prompt=[1, 2, 3], max_tokens=4)),
                (2, "add", make_req("b2", loops=3, prompt=[4, 5, 6], max_tokens=3)),
            ],
            2,
            None,
        ),
        "inkling_piggyback_k1": lambda: (
            scheduler_factory(
                async_scheduling=True,
                speculate=True,
                additional_config={"rlt_piggyback_draft_coda": True},
                max_num_seqs=4,
                max_num_batched_tokens=16,
            ),
            [
                (0, "add", make_temp_req("g1", 0.0, loops=3, prompt=[1, 2, 3], max_tokens=4)),
                (0, "add", make_temp_req("s1", 0.7, loops=3, prompt=[4, 5, 6], max_tokens=4)),
                (1, "add", make_temp_req("bus", 0.0, loops=1, prompt=[7, 8, 9], max_tokens=4)),
            ],
            2,
            None,
        ),
        "prefix_cache_hits": lambda: (
            scheduler_factory(
                async_scheduling=False,
                ouro=True,
                prefix=True,
                max_num_seqs=4,
                max_num_batched_tokens=8,
            ),
            [
                (
                    0,
                    "add",
                    make_req("warm", prompt=list(range(8)), max_tokens=2, block_hasher=hasher),
                ),
                (
                    8,
                    "add",
                    make_req("hit", prompt=list(range(8)), max_tokens=2, block_hasher=hasher),
                ),
            ],
            1,
            None,
        ),
        "kv_pressure_retry_and_preemption": lambda: (
            scheduler_factory(
                async_scheduling=True,
                max_num_seqs=4,
                max_num_batched_tokens=8,
                block_size=4,
                num_kv_blocks=3,  # 2 usable pages: forces 1-token retry and preemption.
                reserve_full_input=False,
            ),
            [
                (0, "add", make_req("p1", loops=2, prompt=[1, 2, 3, 4], max_tokens=3)),
                (1, "add", make_req("p2", loops=2, prompt=[7, 8, 9, 10, 11, 12], max_tokens=2)),
            ],
            2,
            None,
        ),
        "async_cancellation_and_id_reuse": lambda: (
            scheduler_factory(
                async_scheduling=True,
                max_num_seqs=4,
                max_num_batched_tokens=8,
            ),
            [
                (0, "add", make_req("reuse", loops=3, prompt=[1, 2, 3], max_tokens=5)),
                (0, "add", make_req("peer", loops=2, prompt=[4, 5, 6], max_tokens=3)),
                (3, "abort", "reuse"),
                (12, "add", make_req("reuse", loops=2, prompt=[9, 10], max_tokens=2)),
            ],
            2,
            None,
        ),
    }


SCENARIO_NAMES = (
    "sync_staggered_mixed_depth_chunked",
    "async_staggered_mixed_depth_chunked",
    "priority_and_aging",
    "ouro_early_exit_and_p0_mixed_block",
    "inkling_block_k2",
    "inkling_piggyback_k1",
    "prefix_cache_hits",
    "kv_pressure_retry_and_preemption",
    "async_cancellation_and_id_reuse",
)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_scheduler_replay_is_deterministic_and_drains_cleanly(
    scheduler_factory, scheduler_config_factory, name
):
    specs = _scenario_specs(scheduler_factory, scheduler_config_factory)

    def run_once() -> ReplayTrace:
        sched, events, depth, result_fn = specs[name]()
        return replay_scheduler(sched, events, queue_depth=depth, make_result=result_fn)

    first = run_once()
    second = run_once()
    assert first_trace_diff(first, second, include_policy_labels=True) is None
    assert first.dispatches and first.commits
    _assert_clean_drain(first)

    if name == "priority_and_aging":
        from vllm_rlt.core.scheduling_policy import ScheduleOp

        assert any(lbl is ScheduleOp.AGING_SUBMIT for _, lbl in first.policy_labels)

    if name == "inkling_piggyback_k1":
        assert any(sp[10] for disp in first.dispatches for sp in disp[2])  # draft_coda fired
        assert any(
            sp[11] is not None and sp[3] > 1 for disp in first.dispatches for sp in disp[2]
        )  # stochastic width-2 verify fired

    if name == "prefix_cache_hits":
        assert any(
            sp[0][0] == "hit" and sp[5] and sp[2] == 4
            for disp in first.dispatches
            for sp in disp[2]
        )

    if name == "kv_pressure_retry_and_preemption":
        from vllm_rlt.core.loop_types import LoopOp

        # Tight KV forces BOTH a 1-token prefill retry AND preemption + recompute of p2.
        p2_preludes = [
            (sp[2], sp[3])
            for disp in first.dispatches
            if disp[1] is LoopOp.PRELUDE
            for sp in disp[2]
            if sp[0][0] == "p2" and sp[5]
        ]
        assert any(count == 1 for _, count in p2_preludes)
        assert sum(start == 0 for start, _ in p2_preludes) >= 2

    if name == "async_cancellation_and_id_reuse":
        seen_instances = {
            span[0] for disp in first.dispatches for span in disp[2] if span[0][0] == "reuse"
        }
        assert seen_instances == {("reuse", 0), ("reuse", 1)}
        committed_gen1 = [
            toks
            for _, committed, _, _ in first.commits
            for inst, toks, _ in committed
            if inst == ("reuse", 1)
        ]
        assert sum(len(t) for t in committed_gen1) == 2

    if name == "ouro_early_exit_and_p0_mixed_block":
        # P0 invariant: no dispatch may require masking while also carrying Block draft/verify.
        assert any(disp[3] for disp in first.dispatches)
        assert any(
            any(sp[8] for sp in disp[2]) and any(sp[9] or sp[11] is not None for sp in disp[2])
            for disp in first.dispatches
        )
        for disp in first.dispatches:
            spans, requires_masking = disp[2], disp[3]
            if requires_masking:
                assert all(not sp[9] and sp[11] is None for sp in spans)
        # Early exit commits A's tokens without leaking placeholders or KV.
        committed_a = sum(
            len(toks)
            for _, committed, _, _ in first.commits
            for inst, toks, _ in committed
            if inst == ("A", 0)
        )
        assert committed_a == 3


def test_first_trace_diff_locates_first_mismatch_and_ignores_policy_labels_by_default():
    base = ReplayTrace(
        dispatches=((0, "core", (("a", 0),)), (1, "coda", (("a", 0),))),
        policy_labels=((0, "core_best_effort"), (1, "coda_submit")),
        commits=((0, (), (), 10), (1, ((("a", 0), (42,), None),), (), 10)),
        drain=(False, 0, 10, 10, (), 0, 0),
    )
    relabeled = base._replace(policy_labels=((0, "same_depth_core_full"), (1, "coda_submit")))
    assert first_trace_diff(base, relabeled) is None
    assert first_trace_diff(base, relabeled, include_policy_labels=True) == (
        "policy_labels",
        0,
        None,
        (0, "core_best_effort"),
        (0, "same_depth_core_full"),
    )

    diverged = base._replace(
        dispatches=((0, "core", (("a", 0),)), (1, "core", (("a", 0),))),
    )
    assert first_trace_diff(base, diverged) == (
        "dispatches",
        1,
        (0, "core", (("a", 0),)),
        (1, "coda", (("a", 0),)),
        (1, "core", (("a", 0),)),
    )
