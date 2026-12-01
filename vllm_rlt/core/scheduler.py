"""Schedule one loop operation using vLLM's request and KV interfaces."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import CachedRequestData, IterationDetails, NewRequestData
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_rlt.config import (
    LoopRuntimeConfig,
    supports_cross_depth_decode,
    supports_prefill_pipeline,
)
from vllm_rlt.core.batch_builder import Candidate, CodaKey, V1BatchBuilder
from vllm_rlt.core.loop import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.core.ready_queue import ReadyQueueView, ReadyWork
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduling_policy import ScheduleOp, policy_order

logger = init_logger("vllm.rlt.loop_scheduler")


@dataclass(slots=True)
class _SpeculativeBlock:
    start: int
    width: int


@dataclass(slots=True)
class _SpanProgress:
    start: int
    token_count: int
    depth_limit: int
    prefill: bool
    produces_token: bool
    adaptive: bool
    next_op: LoopOp | None
    next_depth: int = 0
    completed_depth: int = -1
    draft_coda: bool = False
    draft_token: int | None = None
    input_token: int | None = None
    tentative: bool = False
    awaiting_coda_at: int | None = None
    coda_tail: bool = False
    chunk_id: int = 0
    ready_since: int = 0
    skips: int = 0
    block: _SpeculativeBlock | None = None
    ready_dispatch: int | None = None


@dataclass(slots=True)
class _RequestState:
    request: LoopRequest
    spans: dict[int, _SpanProgress] = field(default_factory=dict)
    known_to_worker: bool = False
    in_flight: int = 0
    newly_allocated: tuple[list[int], ...] | None = None
    next_chunk_id: int = 0
    entry_ready_since: int = 0
    entry_skips: int = 0
    ready_dispatch: int | None = None


ScheduledSpans = list[tuple[_RequestState, LoopSpan]]


@dataclass(slots=True)
class _Batch:
    op: LoopOp
    work: list[ReadyWork]
    full: bool
    entry_candidates: list[ReadyWork] | None = None
    ready_first_core_decodes: int = 0


@dataclass(slots=True)
class _Submission:
    state: _RequestState
    work: _SpanProgress
    span: LoopSpan
    advanced: bool


@dataclass(slots=True)
class _EntryCheckpoint:
    state: _RequestState
    status: RequestStatus
    computed: int
    chunk: int
    ready_dispatch: int | None
    newly_allocated: tuple[list[int], ...] | None
    group_lengths: list[tuple[int, int, int]]

    @classmethod
    def before(cls, kv: KVCacheManager, state: _RequestState) -> _EntryCheckpoint:
        req = state.request
        lengths = [
            (
                len(m.req_to_blocks.get(req.request_id, ())),
                len(m.new_block_ids),
                len(m._pending_cow_copies),
            )
            for m in kv.coordinator.single_type_managers
        ]
        return cls(
            state,
            req.status,
            req.num_computed_tokens,
            state.next_chunk_id,
            state.ready_dispatch,
            state.newly_allocated,
            lengths,
        )

    def rollback(self, kv: KVCacheManager, work: _SpanProgress) -> None:
        state = self.state
        req = state.request
        # Inkling/Ouro use full and sliding attention tables. Extending a live
        # request appends pages; an admission can also take shared prefix refs.
        # Delayed caching keeps unwritten pages out of the prefix cache.
        if self.status != RequestStatus.RUNNING:
            kv.free(req)
        for manager, (size, zeros, copies) in zip(
            kv.coordinator.single_type_managers, self.group_lengths, strict=True
        ):
            if self.status == RequestStatus.RUNNING:
                table = manager.req_to_blocks[req.request_id]
                kv.block_pool.free_blocks(reversed(table[size:]))
                del table[size:]
            del manager.new_block_ids[zeros:]
            for endpoints in manager._pending_cow_copies[copies:]:
                kv.block_pool.free_blocks(endpoints)
            del manager._pending_cow_copies[copies:]
        del state.spans[work.start]
        req.status, req.num_computed_tokens = self.status, self.computed
        state.next_chunk_id, state.ready_dispatch = self.chunk, self.ready_dispatch
        state.newly_allocated = self.newly_allocated


class LoopScheduler(SchedulerInterface):
    """Coordinate loop dispatch and apply completions in submission order."""

    connector = None
    ec_connector = None

    def __init__(
        self,
        vllm_config,
        kv_cache_config,
        structured_output_manager,
        block_size,
        hash_block_size,
        mm_registry=MULTIMODAL_REGISTRY,
        include_finished_set=False,
        log_stats=False,
    ):
        config = vllm_config.scheduler_config
        self.layout = LoopLayout.from_model_config(vllm_config.model_config)
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_active_seqs = getattr(config, "max_num_active_seqs", None) or self.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_num_scheduled_tokens = min(
            getattr(config, "max_num_scheduled_tokens", None) or self.max_num_batched_tokens,
            self.max_num_batched_tokens,
        )
        self.options = options = LoopRuntimeConfig.from_additional_config(
            vllm_config.additional_config
        )
        self._v1_ops = policy_order(options) if options.scheduler_policy == "v1" else ()
        self._dispatch_step = 0
        self._last_selected_op: ScheduleOp | None = None
        self.prefill_chunk_size = min(
            self.max_num_scheduled_tokens,
            options.prefill_chunk_size or self.max_num_scheduled_tokens,
            getattr(config, "long_prefill_token_threshold", 0) or self.max_num_scheduled_tokens,
        )
        self.prefill_window = options.prefill_window or (
            2 * self.max_num_scheduled_tokens * self.layout.num_loops
        )
        if self.prefill_window < self.prefill_chunk_size * self.layout.num_loops:
            raise ValueError("RLT prefill window must fit a full chunk through all CORE rounds")
        self._prefill_window_blocked = False
        self._priority_policy = getattr(config, "policy", "fcfs") == "priority"
        self.self_speculation = options.self_speculation
        self.speculative_tokens = options.speculative_tokens
        self.trace_steps = options.trace_steps
        self.decode_pipeline = options.decode_pipeline
        self.async_prefill_lookahead = options.async_prefill_lookahead
        ordinary_tokens = not (self.self_speculation or self.decode_pipeline)
        self.split_prefill_coda = (
            options.split_prefill_coda and ordinary_tokens and self.layout.has_coda
        )
        self._mixed_prefill_core = supports_prefill_pipeline(vllm_config, options)
        self._cross_depth_decode = supports_cross_depth_decode(vllm_config, options)
        self._unified_coda = options.unified_coda and self._mixed_prefill_core
        if self.decode_pipeline and (
            not self.self_speculation
            or not config.async_scheduling
            or getattr(vllm_config.model_config.hf_text_config, "loop_share_cache", False)
        ):
            raise ValueError("rlt_decode_pipeline requires async self-speculation and per-pass KV")
        if self.self_speculation and not self.layout.has_coda:
            raise ValueError("rlt self-speculation requires Inkling's Coda")
        if self.speculative_tokens > 1 and (
            not self.layout.has_coda
            or vllm_config.parallel_config.tensor_parallel_size != 1
            or getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "data_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1) != 1
            or vllm_config.kv_transfer_config is not None
            or vllm_config.lora_config is not None
            or vllm_config.speculative_config is not None
            or getattr(vllm_config.model_config, "logits_processors", None)
            or getattr(vllm_config.model_config.hf_text_config, "loop_share_cache", False)
        ):
            raise ValueError("rlt block speculation requires single-GPU Inkling with per-pass KV")
        if options.silu_and_mul and not self.layout.early_exit:
            raise ValueError("rlt_silu_and_mul requires an Ouro model")
        self.log_stats = log_stats
        self.kv = KVCacheManager(
            kv_cache_config,
            self.max_model_len,
            block_size,
            hash_block_size or block_size,
            enable_caching=vllm_config.cache_config.enable_prefix_caching,
            log_stats=log_stats,
        )
        self._states: dict[str, _RequestState] = {}
        self._schedule_step = 0
        self._in_flight: dict[int, tuple[_Submission, ...]] = {}
        self._finished: set[str] = set()
        self._discarded_states: dict[str, tuple[int, ...]] = {}
        self._finished_by_client: dict[int, set[str]] = defaultdict(set)
        self._rejected_by_client: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        self._include_finished_set = include_finished_set
        self._pause_state = PauseState.UNPAUSED

    @property
    def last_selected_op(self) -> ScheduleOp | None:
        return self._last_selected_op

    def add_request(self, request: LoopRequest) -> None:
        try:
            self._validate_request(request)
        except VLLMValidationError as error:
            self._rejected_by_client[request.client_index].append(
                EngineCoreOutput(
                    request.request_id,
                    [],
                    finish_reason=FinishReason.ERROR,
                    error=RequestError(code="validation_error", message=str(error)),
                )
            )
            return
        self._states[request.request_id] = _RequestState(request)

    def _validate_request(self, request: LoopRequest) -> None:
        if request.request_id in self._states:
            raise VLLMValidationError(f"duplicate request ID {request.request_id}")
        if (
            request.sampling_params is None
            or request.mm_features
            or request.prompt_embeds is not None
        ):
            raise VLLMValidationError("rlt accepts text generation requests with prompt token IDs")
        if request.num_tokens < 1:
            raise VLLMValidationError("rlt requires a nonempty prompt")
        sampling = request.sampling_params
        if sampling.prompt_logprobs is not None or sampling.prompt_logprob_token_ids is not None:
            raise VLLMValidationError("prompt logprobs are not supported by the rlt scheduler")
        params = request.loop_params
        limits = (params.target_loops, params.min_loops, params.max_loops)
        if any(limit is not None and limit > self.layout.num_loops for limit in limits):
            raise VLLMValidationError(f"loop limits must be at most {self.layout.num_loops}")
        if (
            params.target_loops not in (None, self.layout.num_loops)
            and not self.layout.variable_depth
        ):
            raise VLLMValidationError("the checkpoint requires its configured fixed loop depth")
        if not self.layout.early_exit and any(
            value is not None
            for value in (params.exit_threshold, params.min_loops, params.max_loops)
        ):
            raise VLLMValidationError("the checkpoint has no adaptive exit gate")
        if request.use_structured_output:
            raise VLLMValidationError("structured output is not yet supported by the rlt scheduler")
        if self.self_speculation and request.sampling_params.temperature != 0:
            raise VLLMValidationError("rlt one-token self-speculation currently requires greedy")

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._schedule_step += 1
        capacity = self._prefill_capacity()
        ready = self._ready_work(throttle_prefills, capacity)
        if self._v1_ops:
            selected, selected_op = self._select_v1(ready, capacity, throttle_prefills)
        else:
            selected, selected_op = [], None
            failed = set()
            for batch in self._batches(ready, capacity):
                selected = self._reserve_batch(batch, capacity, failed)
                if selected:
                    selected_op = batch.op
                    self._remember_skips(ready, selected, failed)
                    break

        output = (
            LoopSchedulerOutput.for_step(selected_op, (span for _, span in selected))
            if selected_op is not None
            else LoopSchedulerOutput.make_empty()
        )
        output.finished_req_ids, self._finished = self._finished, set()
        output.discarded_states, self._discarded_states = self._discarded_states, {}
        cached = output.scheduled_cached_reqs
        context_requests = 0
        context_tokens = 0
        submissions = []
        emitted_requests = set()
        for state, span in selected:
            request = state.request
            work = state.spans[span.token_start]
            if span.request_id not in emitted_requests:
                if not state.known_to_worker:
                    output.scheduled_new_reqs.append(
                        NewRequestData.from_request(
                            request,
                            self.kv.get_block_ids(span.request_id),
                            list(request.all_token_ids),
                        )
                    )
                    state.known_to_worker = True
                else:
                    self._append_cached_request(
                        cached,
                        state,
                        span.token_start if work.awaiting_coda_at is not None else None,
                    )
                state.newly_allocated = None
                emitted_requests.add(span.request_id)
            if span.prefill:
                context_requests += 1
                context_tokens += span.token_count
            state.in_flight += 1
            assert selected_op is not None
            work.ready_since = 0
            work.skips = 0
            if self._v1_ops:
                work.ready_dispatch = None
            advanced = self._on_submit(state, work, selected_op, span)
            submissions.append(_Submission(state, work, span, advanced))
        if submissions:
            self._in_flight[id(output)] = tuple(submissions)
            self._dispatch_step += 1
        output.iteration_details = IterationDetails(
            num_prefill_requests=context_requests,
            num_prefill_tokens=context_tokens,
            num_decode_requests=len(selected) - context_requests,
            num_decode_tokens=output.total_num_scheduled_tokens - context_tokens,
        )
        return output

    def _select_v1(
        self, ready: list[ReadyWork], capacity: int, throttle_prefills: bool
    ) -> tuple[ScheduledSpans, LoopOp | None]:
        self._last_selected_op = None
        if not ready:
            return [], None
        failed = {}
        builder = V1BatchBuilder(self, ReadyQueueView(self, ready), capacity)
        fallback = None
        for op in self._v1_ops:
            if op is ScheduleOp.CODA_SUBMIT and (
                self.speculative_tokens > 1 or self.decode_pipeline
            ):
                fallback = iter(builder.fallback_order())
            if fallback is not None:
                op = next(fallback)
            while True:
                before = len(failed)
                for candidate in builder.candidates(op):
                    if not builder.valid(op, candidate, candidate.work):
                        continue
                    selected = self._reserve_v1_batch(builder, op, candidate, failed)
                    if selected:
                        self._last_selected_op = op
                        return selected, candidate.work[0].op
                    if len(failed) != before:
                        break
                if len(failed) == before:
                    break
                # A failed admission leaves an active-request slot available
                # for the next waiter, even if the first view had only one slot.
                available = self._ready_work(throttle_prefills, capacity, failed)
                builder = V1BatchBuilder(self, ReadyQueueView(self, available), capacity)
                # A basic submission can still run another entry from the same
                # queue. An optimization that lost its witness yields priority.
                if op not in (ScheduleOp.PRELUDE_SUBMIT, ScheduleOp.CORE_BEST_EFFORT):
                    break

        # A smaller legal entry can make progress under page pressure. Evict
        # only for running requests, after all non-preempting choices failed.
        blocked = sorted(failed.values(), key=ReadyWork.request_order)
        minimum = ((i, 1, False) for i in blocked if i.prefill and i.token_count > 1)
        reclaim = (
            (i, i.token_count, True)
            for i in blocked
            if i.state.request.status == RequestStatus.RUNNING
            and not (i.prefill and i.state.spans)
            and self._pending_coda(i.state) is None
        )
        for item, size, preempt in chain(minimum, reclaim):
            state = item.state
            work = self._reserve_span(state, size, [], allow_preemption=preempt)
            if work is None:
                if state.request.status != RequestStatus.RUNNING:
                    self.kv.free(state.request)
                continue
            self._last_selected_op = (
                ScheduleOp.PRELUDE_SUBMIT
                if item.op is LoopOp.PRELUDE
                else ScheduleOp.CORE_BEST_EFFORT
            )
            return [(state, self._make_span(state.request, work, item.op))], item.op
        return [], None

    def _reserve_v1_batch(
        self,
        builder: V1BatchBuilder,
        op: ScheduleOp,
        candidate: Candidate,
        failed: dict[str, ReadyWork],
    ) -> ScheduledSpans:
        # Reserved CORE/CODA spans need no additional KV. Only conditional
        # operations with new entries need an undo log.
        conditional = op in (
            ScheduleOp.SAME_DEPTH_CORE_FULL,
            ScheduleOp.CROSS_DEPTH_CORE_FULL,
            ScheduleOp.PRELUDE_FOR_CORE_REFILL,
        )
        undo = []
        actual = []
        prefill_reserved = 0
        for item in candidate.work:
            work = item.progress
            if work is None:
                state = item.state
                checkpoint = _EntryCheckpoint.before(self.kv, state) if conditional else None
                work = self._reserve_span(state, item.token_count, [], allow_preemption=False)
                if work is None:
                    failed[item.request_id] = item
                    if state.request.status != RequestStatus.RUNNING:
                        self.kv.free(state.request)  # Drop empty admission block tables.
                    if candidate.required is not None and item.state is candidate.required.state:
                        break
                    continue
                if checkpoint is not None:
                    undo.append((checkpoint, work))
                if work.prefill:
                    prefill_reserved += work.token_count
                item = ReadyWork(
                    state,
                    work,
                    item.op,
                    item.depth,
                    work.token_count,
                    work.prefill,
                    item.rank,
                    item.since,
                )
            actual.append(item)
        changed = undo or len(actual) != len(candidate.work)
        if not actual or (changed and not builder.valid(op, candidate, actual)):
            for checkpoint, work in reversed(undo):
                checkpoint.rollback(self.kv, work)
            return []
        selected = [(i.state, self._make_span(i.state.request, i.progress, i.op)) for i in actual]
        if actual[0].op is LoopOp.PRELUDE:
            # These contiguous chunks cannot reach CORE[0] before their
            # predecessor, so appending them preserves an immediate refill.
            capacity = builder.prefill_capacity - prefill_reserved
            for item, count in builder.prelude_extensions(actual, capacity, candidate.required):
                if item.request_id in failed:
                    continue
                tail = self._reserve_span(item.state, count, selected, allow_preemption=False)
                if tail is None:
                    failed[item.request_id] = item
                else:
                    span = self._make_span(item.state.request, tail, LoopOp.PRELUDE)
                    selected.append((item.state, span))
        elif actual[0].op is LoopOp.CODA and self.split_prefill_coda:
            budget = self.max_num_scheduled_tokens - sum(item.token_count for item in actual)
            self._fill_coda_budget(selected, actual, budget)
        return selected

    def _ready_reserved_spans(self) -> list[tuple[_RequestState, _SpanProgress]]:
        if self._pause_state == PauseState.PAUSED_ALL:
            return []
        return [
            (state, work)
            for state in self._states.values()
            if state.request.status == RequestStatus.RUNNING
            and state.spans
            and not (self.decode_pipeline and state.in_flight)
            for work in self._ready_spans(state)
            if work is not None and work.next_op is not None
        ]

    def _prefill_capacity(self) -> int:
        outstanding = sum(
            work.token_count * (work.depth_limit - work.completed_depth - 1)
            for state in self._states.values()
            for work in state.spans.values()
            if work.prefill
        )
        loops = self.layout.num_loops
        available = (self.prefill_window - outstanding) // loops
        refill = min(self.max_num_scheduled_tokens, self.prefill_window // loops)
        if available <= 0:
            self._prefill_window_blocked = True
        elif available >= refill:
            self._prefill_window_blocked = False
        return max(available, 0)

    def _rank(self, state, work, op, prefill, since, skips):
        if skips >= 2:
            return 0, since
        if not prefill:
            tier = {LoopOp.CODA: 1, LoopOp.CORE: 3, LoopOp.PRELUDE: 4}[op]
        elif (
            work is not None
            and work.produces_token
            and (
                op is LoopOp.CODA
                or not self.layout.has_coda
                and work.next_depth + 1 == work.depth_limit
            )
        ):
            tier = 5
        else:
            tier = 6
        return tier, state.request.priority if self._priority_policy else 0

    def _ready_work(
        self, throttle_prefills: bool, prefill_capacity: int, failed_entries: Collection[str] = ()
    ) -> list[ReadyWork]:
        ready, entries = [], []
        for state in self._schedule_candidates(throttle_prefills, failed_entries):
            if self.decode_pipeline and state.in_flight:
                continue
            for work in self._ready_spans(state):
                if work is None:
                    if state.request.request_id in failed_entries:
                        continue
                    entry = self._entry_work(state, prefill_capacity)
                    if entry is not None:
                        entries.append(entry)
                    elif self._v1_ops:
                        state.ready_dispatch = None
                elif work.next_op is not None:
                    if self._v1_ops:
                        if work.ready_dispatch is None:
                            work.ready_dispatch = self._dispatch_step
                        ready.append(
                            self._v1_ready(
                                state,
                                work,
                                work.next_op,
                                work.next_depth,
                                work.token_count,
                                work.prefill,
                                work.ready_dispatch,
                            )
                        )
                        continue
                    if not work.ready_since:
                        work.ready_since = self._schedule_step
                    ready.append(
                        ReadyWork(
                            state,
                            work,
                            work.next_op,
                            work.next_depth,
                            work.token_count,
                            work.prefill,
                            self._rank(
                                state,
                                work,
                                work.next_op,
                                work.prefill,
                                work.ready_since,
                                work.skips,
                            ),
                            work.ready_since,
                        )
                    )
        if self._prefill_window_blocked and ready:
            if self._v1_ops:
                for entry in entries:
                    if entry.prefill:
                        entry.state.ready_dispatch = None
            entries = [entry for entry in entries if not entry.prefill]
        ready.extend(entries)
        if self._v1_ops:
            for entry in entries:
                entry.state.ready_dispatch = entry.since
            return ready
        # FCFS is request arrival order, including across stages and CORE depths.
        ready.sort(
            key=lambda item: (
                item.rank,
                item.state.request.arrival_time,
                item.progress.chunk_id if item.progress is not None else item.state.next_chunk_id,
            )
        )
        return ready

    def _v1_ready(
        self,
        state: _RequestState,
        work: _SpanProgress | None,
        op: LoopOp,
        depth: int,
        token_count: int,
        prefill: bool,
        since: int,
    ) -> ReadyWork:
        priority = state.request.priority if self._priority_policy else 0
        return ReadyWork(state, work, op, depth, token_count, prefill, (priority, 0), since)

    def _entry_work(self, state: _RequestState, prefill_capacity: int) -> ReadyWork | None:
        request = state.request
        last = next(reversed(state.spans.values()), None)
        start = request.num_computed_tokens if last is None else last.start + last.token_count
        prefill = start < request.num_prompt_tokens or not state.known_to_worker
        available = request.num_tokens - start
        pipeline_entry = (
            not prefill
            and self.decode_pipeline
            and len(state.spans) == 1
            and start >= request.num_tokens
            and self._lookahead_token(state) is not None
        )
        if not prefill and (self._pending_coda(state) is not None or pipeline_entry):
            available = 1
        rows = min(available, self.max_num_scheduled_tokens)
        if prefill:
            rows = min(rows, self.prefill_chunk_size, prefill_capacity)
        if rows <= 0:
            return None
        if self._v1_ops:
            since = self._dispatch_step if state.ready_dispatch is None else state.ready_dispatch
            return self._v1_ready(state, None, self.layout.first_op, 0, rows, prefill, since)
        if not state.entry_ready_since:
            state.entry_ready_since = self._schedule_step
        op = self.layout.first_op
        rank = self._rank(state, None, op, prefill, state.entry_ready_since, state.entry_skips)
        if pipeline_entry and rank[0] > 0:
            # An explicit decode pipeline prepares the draft successor before
            # validating it with the current token's deeper CORE.
            rank = 2, rank[1]
        return ReadyWork(
            state,
            None,
            op,
            0,
            rows,
            prefill,
            rank,
            state.entry_ready_since,
        )

    def _take_work(self, candidates, prefill_capacity, initial=()):
        chosen = list(initial)
        budget = self.max_num_scheduled_tokens - sum(item.token_count for item in chosen)
        keys = {(item.state.request.request_id, item.depth) for item in chosen}
        for item in candidates:
            if not budget or len(chosen) == self.max_num_seqs:
                break
            key = item.state.request.request_id, item.depth
            if key in keys:
                continue
            rows = item.token_count
            if item.progress is None:
                rows = min(rows, budget, prefill_capacity) if item.prefill else min(rows, budget)
            if not 0 < rows <= budget:
                continue
            keys.add(key)
            chosen.append(item if rows == item.token_count else replace(item, token_count=rows))
            budget -= rows
            if item.progress is None and item.prefill:
                prefill_capacity -= rows
        return chosen, budget == 0 or len(chosen) == self.max_num_seqs

    def _batches(self, ready, prefill_capacity):
        queues = defaultdict(list)
        for item in ready:
            queues[item.op].append(item)

        batches = []
        for op, queue in queues.items():
            if op is LoopOp.CORE:
                work, full = self._pack_core(queue, prefill_capacity)
            else:
                candidates = queue
                if op is LoopOp.CODA:
                    if self.speculative_tokens > 1:
                        anchor = self._block_batch_key(queue[0])
                        candidates = [
                            item for item in candidates if self._block_batch_key(item) == anchor
                        ]
                    if not self._unified_coda:
                        candidates = [item for item in candidates if item.depth == queue[0].depth]
                work, full = self._take_work(candidates, prefill_capacity)
            if work:
                entries = queue if op is LoopOp.PRELUDE else None
                ready_decodes = 0
                if entries is not None and self._mixed_prefill_core:
                    ready_decodes = sum(
                        item.depth == 0 and self._ordinary_decode(item)
                        for item in queues.get(LoopOp.CORE, ())
                    )
                batches.append(_Batch(op, work, full, entries, ready_decodes))

        if not batches:
            return
        batches.sort(key=lambda batch: (batch.work[0].rank, batch.work[0].since))
        stage = self._select_stage(batches)
        yield stage
        yield from (batch for batch in batches if batch is not stage)

    @staticmethod
    def _block_batch_key(item: ReadyWork) -> tuple[int, bool] | None:
        work = item.progress
        if work is None or work.block is None:
            return None
        # Draft and verification Coda use different samplers. Verification
        # graphs require uniform query widths and CORE terminal variants.
        if item.op is LoopOp.CODA:
            return item.token_count, work.draft_coda
        return item.token_count, item.depth + 1 == work.depth_limit

    def _coda_key(self, item: ReadyWork, draft: bool) -> CodaKey:
        # CORE and CODA block keys both carry their query width. The
        # successor's sampler can differ even for single-token speculation.
        block = self._block_batch_key(item)
        return (
            None if self._unified_coda else item.depth,
            None if block is None else block[0],
            draft,
        )

    def _pack_core(self, queue, prefill_capacity):
        depth = queue[0].depth
        block_key = None
        if self.speculative_tokens > 1:
            block_key = self._block_batch_key(queue[0])
            queue = [item for item in queue if self._block_batch_key(item) == block_key]
        same_depth = [item for item in queue if item.depth == depth]
        if self._mixed_prefill_core and queue[0].prefill:
            same_depth = self._prioritize_batch_decodes(same_depth, depth)
        direct, full = self._take_work(same_depth, prefill_capacity)
        if full or len(same_depth) == len(queue) or block_key is not None:
            return direct, full

        if self.decode_pipeline:
            # The tentative successor may share the validation batch of its own request.
            owners = {item.state.request.request_id for item in direct}
            successors = [
                item
                for item in queue
                if item.depth != depth
                and item.progress is not None
                and item.progress.tentative
                and item.state.request.request_id in owners
            ]
            return self._take_work(successors, prefill_capacity, direct)
        if not self._mixed_prefill_core:
            return direct, full

        compatible = [
            item
            for item in queue
            if item.depth == depth or (item.progress is not None and not item.progress.draft_coda)
        ]
        if queue[0].prefill:
            compatible = self._prioritize_batch_decodes(compatible, depth)
        work, packed_full = self._take_work(compatible, prefill_capacity)
        if len(work) < len(compatible) and any(not item.prefill for item in work):
            ordered = self._order_core_prefills(compatible, depth)
            if ordered is not compatible:
                selected, packed_full = self._take_work(ordered, prefill_capacity)
                selected_ids = {id(item) for item in selected}
                work = [item for item in compatible if id(item) in selected_ids]
                compatible = ordered
        if any(item.prefill for item in work) or (
            self._cross_depth_decode and all(self._ordinary_decode(item) for item in work)
        ):
            return work, packed_full

        # A prefill row can make cross-depth execution compatible even when
        # the first pass filled the remaining capacity with pure decode.
        with_prefill, full = self._take_work(
            (item for item in compatible if item.depth != depth and item.prefill),
            prefill_capacity,
            direct,
        )
        if not full and len(with_prefill) > len(direct):
            return self._take_work(compatible, prefill_capacity, with_prefill)
        return with_prefill, full

    def _prioritize_batch_decodes(self, queue, depth):
        anchor = queue[0]
        peers = queue[1:]
        decodes = [item for item in peers if item.depth == depth and self._ordinary_decode(item)]
        if not decodes:
            return queue
        picked = {id(item) for item in decodes}
        return [anchor, *decodes, *(item for item in peers if id(item) not in picked)]

    @staticmethod
    def _order_core_prefills(candidates, anchor_depth):
        # The ready queue is ordered by rank. Reuse only non-aged Prefill
        # slots so Decode and promoted work keep their original precedence.
        slots = [
            index for index, item in enumerate(candidates) if item.prefill and item.rank[0] != 0
        ]
        if len(slots) < 2:
            return candidates

        def completion_rank(index):
            item = candidates[index]
            work = item.progress
            assert work is not None
            final_chunk = work.start + work.token_count >= item.state.request.num_prompt_tokens
            return (
                item.rank,
                item.depth != anchor_depth,
                not final_chunk,
                work.depth_limit - work.next_depth,
            )

        ordered_slots = sorted(slots, key=completion_rank)
        if ordered_slots == slots:
            return candidates
        ordered = list(candidates)
        for destination, source in zip(slots, ordered_slots, strict=True):
            ordered[destination] = candidates[source]
        return ordered

    @staticmethod
    def _ordinary_decode(item: ReadyWork) -> bool:
        work = item.progress
        return (
            not item.prefill
            and item.token_count == 1
            and work is not None
            and not (work.adaptive or work.tentative or work.draft_coda)
            and work.block is None
        )

    def _select_stage(self, batches):
        first = batches[0]
        if self.speculative_tokens > 1 and first.work[0].rank[0] != 0 and not first.work[0].prefill:
            same_service_priority = [
                batch
                for batch in batches
                if not any(item.prefill for item in batch.work)
                and (
                    not self._priority_policy
                    or batch.work[0].state.request.priority <= first.work[0].state.request.priority
                )
            ]
            if any(
                item.progress is not None and item.progress.block is not None
                for batch in same_service_priority
                for item in batch.work
            ):
                return max(same_service_priority, key=lambda batch: len(batch.work))
        if first.work[0].rank[0] == 0 or not self._mixed_prefill_core:
            return first

        by_op = {batch.op: batch for batch in batches}
        core = by_op.get(LoopOp.CORE)
        if core is None:
            return first

        if first.op is LoopOp.CODA and self._unified_coda:
            if self._priority_policy and (
                core.work[0].state.request.priority > first.work[0].state.request.priority
            ):
                return first
            if (core.full and not core.work[0].prefill) or (
                LoopOp.PRELUDE not in by_op and self._can_merge_coda(first, core)
            ):
                return core
        elif first.op is LoopOp.CORE and not core.full:
            prelude = by_op.get(LoopOp.PRELUDE)
            if (
                prelude is not None
                and prelude.work[0].rank[0] == 4
                and (
                    not self._priority_policy
                    or prelude.work[0].state.request.priority <= core.work[0].state.request.priority
                )
            ):
                return prelude
        return first

    def _can_merge_coda(self, coda, core):
        if not all(self._ordinary_decode(item) for item in coda.work):
            return False
        incoming = [
            item
            for item in core.work
            if self._ordinary_decode(item) and item.depth + 1 == item.progress.depth_limit
        ]
        if not incoming:
            return False
        combined = (*coda.work, *incoming)
        capacity = min(self.max_num_seqs, self.max_num_scheduled_tokens)
        return len(combined) <= capacity and len(
            {item.state.request.request_id for item in combined}
        ) == len(combined)

    def _share_prelude_capacity(self, batch, prefill_capacity):
        candidates = batch.entry_candidates or batch.work
        slots = self.max_num_seqs
        if not self._mixed_prefill_core or not any(item.prefill for item in batch.work):
            return candidates, prefill_capacity, slots

        room = min(slots, self.max_num_scheduled_tokens) - 1
        decodes = [item for item in candidates if not item.prefill and item.token_count == 1][:room]
        # Decode PRELUDE entries produce first-round CORE work. Already-ready
        # ordinary CORE rows at that depth can use the same capacity.
        decode_rows = min(room, len(decodes) + batch.ready_first_core_decodes)
        if not decode_rows:
            return candidates, prefill_capacity, slots

        anchor = candidates[0]
        picked = {id(anchor), *(id(item) for item in decodes)}
        ordered = [
            anchor,
            *(item for item in decodes if item is not anchor),
            *(item for item in candidates if id(item) not in picked),
        ]
        return (
            ordered,
            min(prefill_capacity, self.max_num_scheduled_tokens - decode_rows),
            slots - decode_rows,
        )

    def _reserve_batch(self, batch, prefill_capacity, failed):
        selected = []
        budget = self.max_num_scheduled_tokens
        candidates = batch.entry_candidates or batch.work
        prefill_slots = self.max_num_seqs
        if batch.op is LoopOp.PRELUDE:
            candidates, prefill_capacity, prefill_slots = self._share_prelude_capacity(
                batch,
                prefill_capacity,
            )
        for item in candidates:
            if not budget or len(selected) == self.max_num_seqs:
                break
            if batch.op is LoopOp.PRELUDE and item.prefill and not prefill_slots:
                continue
            state, work = item.state, item.progress
            if work is not None and state.spans.get(work.start) is not work:
                continue
            if work is None:
                rows = (
                    min(item.token_count, budget, prefill_capacity)
                    if item.prefill
                    else item.token_count
                )
                if not rows:
                    continue
                work = self._reserve_span(
                    state,
                    rows,
                    selected,
                    allow_preemption=not (item.prefill and state.spans),
                )
                if work is None:
                    failed.add(state.request.request_id)
                    continue
                if work.prefill:
                    prefill_capacity -= work.token_count
                    prefill_slots -= 1
            selected.append((state, self._make_span(state.request, work, batch.op)))
            budget -= work.token_count
        if batch.op is LoopOp.PRELUDE and self._mixed_prefill_core:
            owners = [state for state, span in selected if span.prefill]
            while owners and budget and prefill_capacity:
                remaining = []
                for state in owners:
                    if not budget or not prefill_capacity:
                        break
                    if not self._prefill_window_open(state):
                        continue
                    limit = min(budget, prefill_capacity)
                    work = self._reserve_span(state, limit, selected, allow_preemption=False)
                    if work is None:
                        continue
                    selected.append((state, self._make_span(state.request, work, batch.op)))
                    budget -= work.token_count
                    prefill_capacity -= work.token_count
                    remaining.append(state)
                owners = remaining
        if batch.op is LoopOp.CODA and self.split_prefill_coda:
            self._fill_coda_budget(selected, batch.work, budget)
        return selected

    def _fill_coda_budget(
        self, selected: ScheduledSpans, batch_work: list[ReadyWork], budget: int
    ) -> None:
        if not budget or len(selected) >= self.max_num_seqs:
            return
        picked = {item.request_id for item in batch_work}
        depth = batch_work[0].depth
        for state, work in self._ready_reserved_spans():
            if (
                work.next_op is LoopOp.CODA
                and work.token_count > budget
                and state.request.request_id not in picked
                and (self._unified_coda or work.next_depth == depth)
                and self._can_split_prefill_coda(state, work)
            ):
                selected.append((state, self._split_prefill_coda(state, work, budget)))
                break

    def _remember_skips(self, ready, selected, failed):
        positions = {(span.request_id, span.token_start) for _, span in selected}
        for item in ready:
            state, work = item.state, item.progress
            request_id = state.request.request_id
            if work is None:
                if state.entry_ready_since and request_id not in failed:
                    state.entry_skips = min(state.entry_skips + 1, 2)
            elif (request_id, work.start) not in positions:
                work.skips = min(work.skips + 1, 2)

    def _schedule_candidates(
        self, throttle_prefills: bool, failed_entries: Collection[str] = ()
    ) -> Iterator[_RequestState]:
        if self._pause_state == PauseState.PAUSED_ALL:
            return
        running, waiting = [], []
        for state in self._states.values():
            if state.request.status == RequestStatus.RUNNING:
                running.append(state)
            elif (
                state.request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                and state.request.request_id not in failed_entries
            ):
                waiting.append(state)

        # A running request can preempt a later candidate while extending its KV.
        for state in running:
            if state.request.status == RequestStatus.RUNNING:
                yield state
        num_running = sum(state.request.status == RequestStatus.RUNNING for state in running)
        available = max(0, self.max_num_active_seqs - num_running)
        if self._pause_state == PauseState.PAUSED_NEW or (throttle_prefills and num_running):
            available = 0
        if self._v1_ops and len(waiting) > available:
            if available:
                waiting.sort(
                    key=lambda state: (
                        state.request.priority if self._priority_policy else 0,
                        state.request.arrival_time,
                    )
                )
            # A throttled or capacity-blocked admission is no longer ready.
            for state in waiting[available:]:
                state.ready_dispatch = None
        elif available and not self._v1_ops and self._priority_policy:
            waiting.sort(
                key=lambda state: (
                    state.entry_skips < 2,
                    state.entry_ready_since if state.entry_skips >= 2 else state.request.priority,
                    state.request.arrival_time,
                )
            )
        yield from waiting[:available]

    def _prefill_window_open(self, state: _RequestState) -> bool:
        if len(state.spans) >= self.layout.num_loops:
            return False
        last = next(reversed(state.spans.values()))
        return last.start + last.token_count < state.request.num_prompt_tokens

    def _ready_spans(self, state: _RequestState) -> Iterator[_SpanProgress | None]:
        if not state.spans:
            yield None
            return
        active = tuple(state.spans.values())
        if self._mixed_prefill_core and self._prefill_window_open(state):
            yield None
        elif self.decode_pipeline and len(active) == 1 and self._lookahead_token(state) is not None:
            yield None
        elif self._pending_coda(state) is not None:
            yield None
        previous = None
        for work in active:
            if work.awaiting_coda_at is None and (
                previous is None
                or (work.next_op is LoopOp.CORE and previous.completed_depth >= work.next_depth)
            ):
                yield work
            previous = work

    def _make_span(self, request: LoopRequest, work: _SpanProgress, op: LoopOp) -> LoopSpan:
        last_core = op is LoopOp.CORE and work.next_depth + 1 == work.depth_limit
        block = work.block
        return LoopSpan(
            request.request_id,
            work.start,
            work.token_count,
            work.next_depth,
            prefill=work.prefill,
            last_core=last_core,
            sample=work.produces_token
            and not work.draft_coda
            and (op is LoopOp.CODA or (last_core and not self.layout.has_coda)),
            exit_threshold=(
                request.loop_params.exit_threshold if op is LoopOp.CORE and work.adaptive else None
            ),
            min_loops=request.loop_params.min_loops or 1,
            propose_draft=op is LoopOp.CORE and self._proposes_draft(work),
            draft_coda=work.draft_coda,
            input_token=work.input_token,
            chunk_id=work.chunk_id,
            explicit_position=block is not None
            or (work.prefill and work.start != request.num_computed_tokens),
            block_start=block.start if block is not None else None,
        )

    def _proposes_draft(self, work: _SpanProgress) -> bool:
        block = work.block
        return (
            self.self_speculation
            and not work.prefill
            and work.next_depth == 0
            and not work.tentative
            and work.depth_limit > 1
            and (
                self.speculative_tokens == 1
                or block is not None
                and work.start < block.start + block.width - 1
            )
        )

    @staticmethod
    def _can_split_prefill_coda(state: _RequestState, work: _SpanProgress) -> bool:
        return (
            work.prefill
            and not work.coda_tail
            and state.in_flight == 0
            and len(state.spans) == 1
            and work.start == state.request.num_computed_tokens
            and work.start + work.token_count <= state.request.num_prompt_tokens
            and work.completed_depth + 1 == work.depth_limit
        )

    def _split_prefill_coda(
        self, state: _RequestState, work: _SpanProgress, count: int
    ) -> LoopSpan:
        tail = replace(
            work,
            start=work.start + count,
            token_count=work.token_count - count,
            awaiting_coda_at=work.start,
            coda_tail=True,
            ready_dispatch=None,
        )
        state.spans[tail.start] = tail
        work.token_count = count
        work.produces_token = False
        return replace(
            self._make_span(state.request, work, LoopOp.CODA),
            coda_remainder=tail.token_count,
        )

    def _lookahead_token(self, state: _RequestState) -> int | None:
        request = state.request
        first = next(iter(state.spans.values()))
        if (
            first.prefill
            or first.tentative
            or request.num_output_tokens + 1 >= request.max_tokens
            or first.start + first.token_count >= self.max_model_len
        ):
            return None
        return first.draft_token

    def _pending_coda(self, state: _RequestState) -> _SpanProgress | None:
        return None

    def _entry_progress(
        self, state: _RequestState, budget: int, start: int, pending: _SpanProgress | None
    ) -> _SpanProgress | None:
        """Describe the entry without taking KV or advancing the request."""
        request = state.request
        input_token = (
            self._lookahead_token(state)
            if self.decode_pipeline and start >= request.num_tokens and len(state.spans) == 1
            else None
        )
        produces_token = input_token is not None or (pending is not None and not pending.prefill)
        count = 1 if produces_token else min(budget, request.num_tokens - start)
        if start < request.num_prompt_tokens:
            count = min(count, self.prefill_chunk_size)
        if count < 1:
            return None
        prefill = start < request.num_prompt_tokens or not state.known_to_worker
        params = request.loop_params
        depth_limit = self.layout.num_loops
        adaptive = False
        if not prefill:
            depth_limit = params.target_loops or params.max_loops or depth_limit
            adaptive = params.exit_threshold is not None and params.exit_threshold < 1.0
        block = None
        if (
            self.speculative_tokens > 1
            and not prefill
            and not adaptive
            and depth_limit > 1
            and count == 1
            and self._can_sample_block(request)
        ):
            width = min(
                self.speculative_tokens + 1,
                self.max_num_scheduled_tokens,
                request.max_tokens - request.num_output_tokens,
                self.max_model_len - start,
            )
            if width > 1:
                block = _SpeculativeBlock(start, width)
        return _SpanProgress(
            start,
            count,
            depth_limit,
            prefill,
            produces_token or start + count == request.num_tokens,
            adaptive,
            self.layout.first_op,
            input_token=input_token,
            tentative=input_token is not None,
            awaiting_coda_at=pending.start if pending is not None else None,
            chunk_id=state.next_chunk_id,
            block=block,
        )

    def _reserve_span(
        self,
        state: _RequestState,
        budget: int,
        selected: Sequence[tuple[_RequestState, LoopSpan]],
        *,
        allow_preemption: bool = True,
    ) -> _SpanProgress | None:
        request = state.request
        start = request.num_computed_tokens
        hit_blocks, hit_count = self.kv.empty_kv_cache_blocks, 0
        if state.spans:
            last = next(reversed(state.spans.values()))
            start = last.start + last.token_count
        elif not state.known_to_worker and start == 0:
            hit_blocks, hit_count, _ = self.kv.get_computed_blocks(request)
        start += hit_count
        pending = self._pending_coda(state)
        work = self._entry_progress(state, budget, start, pending)
        if work is None:
            return None
        block, count = work.block, work.token_count
        reserve = start + (block.width if block is not None else count)
        reserve -= request.num_computed_tokens + hit_count
        blocks = self.kv.allocate_slots(
            request,
            reserve,
            num_new_computed_tokens=hit_count,
            new_computed_blocks=hit_blocks,
            delay_cache_blocks=True,
        )
        if blocks is None and block is not None:
            # Speculative positions are optional. Keep decode moving under KV pressure.
            reserve -= block.width - count
            work.block = None
            blocks = self.kv.allocate_slots(
                request,
                reserve,
                num_new_computed_tokens=hit_count,
                new_computed_blocks=hit_blocks,
                delay_cache_blocks=True,
            )
        if (
            blocks is None
            and allow_preemption
            and pending is None
            and request.status == RequestStatus.RUNNING
            and self._preempt_for(state, selected)
        ):
            blocks = self.kv.allocate_slots(
                request,
                reserve,
                num_new_computed_tokens=hit_count,
                new_computed_blocks=hit_blocks,
                delay_cache_blocks=True,
            )
        if blocks is None:
            return None

        request.num_computed_tokens += hit_count
        request.status = RequestStatus.RUNNING
        new_blocks = blocks.get_block_ids()
        if state.newly_allocated is not None:
            new_blocks = tuple(
                old + new for old, new in zip(state.newly_allocated, new_blocks, strict=True)
            )
        state.newly_allocated = new_blocks
        state.spans[start] = work
        state.ready_dispatch = None
        state.next_chunk_id += 1
        state.entry_ready_since = 0
        state.entry_skips = 0
        return state.spans[start]

    @staticmethod
    def _can_sample_block(request: LoopRequest) -> bool:
        params = request.sampling_params
        return (
            params is not None
            and params.temperature == 0
            and params.presence_penalty == params.frequency_penalty == 0
            and params.repetition_penalty == 1
            and params.logprobs is None
            and params.prompt_logprobs is None
            and params.structured_outputs is None
            and getattr(params, "thinking_token_budget", None) is None
            and not (
                params.min_tokens
                or params.allowed_token_ids
                or params.bad_words
                or params.logit_bias
                or params.logprob_token_ids
                or getattr(params, "trace_decode_token_ids", None)
            )
        )

    def _preempt_for(
        self, waiting: _RequestState, selected: Sequence[tuple[_RequestState, LoopSpan]]
    ) -> bool:
        selected_ids = {span.request_id for _, span in selected}
        for victim in reversed(self._states.values()):
            request = victim.request
            if (
                victim is waiting
                or request.status != RequestStatus.RUNNING
                or victim.in_flight
                or request.request_id in selected_ids
                or not self._can_replay(request)
            ):
                continue
            self._preempt(victim)
            return True
        return False

    @staticmethod
    def _can_replay(request: LoopRequest) -> bool:
        return not request.num_output_tokens or request.loop_params == type(request.loop_params)()

    def _preempt(self, state: _RequestState) -> None:
        request = state.request
        self.kv.free(request)
        if state.known_to_worker:
            self._finished.add(request.request_id)
        state.known_to_worker = False
        state.ready_dispatch = None
        state.spans.clear()
        state.next_chunk_id = 0
        request.num_computed_tokens = 0
        request.status = RequestStatus.PREEMPTED
        request.num_preemptions += 1

    @staticmethod
    def _append_cached_request(
        cached: CachedRequestData, state: _RequestState, position: int | None
    ) -> None:
        request = state.request
        cached.req_ids.append(request.request_id)
        cached.new_block_ids.append(state.newly_allocated)
        cached.num_computed_tokens.append(
            request.num_computed_tokens if position is None else position
        )
        cached.num_output_tokens.append(request.num_output_tokens)

    def _on_submit(
        self, state: _RequestState, work: _SpanProgress, op: LoopOp, span: LoopSpan
    ) -> bool:
        work.next_op = None
        return False

    def _advance(
        self, state: _RequestState, work: _SpanProgress, op: LoopOp, span: LoopSpan, exited: bool
    ) -> None:
        if op is LoopOp.PRELUDE:
            work.next_op = LoopOp.CORE
        elif op is LoopOp.CORE:
            if span.propose_draft:
                work.draft_coda = True
                work.next_op = LoopOp.CODA
            elif span.last_core or exited:
                work.next_op = LoopOp.CODA if self.layout.has_coda else None
            else:
                if work.block is not None and span.depth == 0:
                    # L1 for the bonus position is enqueued. The target now
                    # consumes the L1 states for every position in the block.
                    del state.spans[work.start]
                    work.start = work.block.start
                    work.token_count = work.block.width
                    state.spans[work.start] = work
                work.next_depth += 1
                work.next_op = LoopOp.CORE
        elif span.draft_coda:
            work.draft_coda = False
            if work.block is not None:
                del state.spans[work.start]
                work.start += 1
                work.next_depth = 0
                work.completed_depth = -1
                work.next_op = LoopOp.PRELUDE
                state.spans[work.start] = work
            else:
                work.next_depth = 1
                work.next_op = LoopOp.CORE

    def update_from_output(
        self, scheduler_output: LoopSchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        submissions = self._in_flight.pop(id(scheduler_output), ())
        grouped, self._rejected_by_client = self._rejected_by_client, defaultdict(list)
        token_rows = dict(zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids))
        row_indices = (
            {request_id: i for i, request_id in enumerate(model_runner_output.req_ids)}
            if model_runner_output.logprobs is not None
            else {}
        )
        exit_depths = (
            model_runner_output.exit_depths
            if isinstance(model_runner_output, LoopModelRunnerOutput)
            else ()
        )
        draft_tokens = getattr(model_runner_output, "draft_tokens", None) or {}
        if exit_depths and len(exit_depths) != len(submissions):
            raise RuntimeError("rlt exit results do not match the submitted spans")
        op = scheduler_output.op
        for index, submission in enumerate(submissions):
            state, work, span = submission.state, submission.work, submission.span
            request = state.request
            if self._states.get(span.request_id) is not state:
                continue
            state.in_flight -= 1
            if request.is_finished():
                self._release_finished(state)
                continue

            assert op is not None
            if op is LoopOp.CORE:
                work.completed_depth = span.depth
            exited = bool(exit_depths) and exit_depths[index] is not None
            if span.draft_coda and span.block_start is None:
                work.draft_token = draft_tokens.get(span.request_id)
                if work.draft_token is None:
                    raise RuntimeError(f"rlt draft Coda dropped request {span.request_id}")
            terminal = (op is LoopOp.CODA and not span.draft_coda) or (
                op is LoopOp.CORE and (span.last_core or exited) and not self.layout.has_coda
            )
            if not submission.advanced:
                self._advance(state, work, op, span, exited)
            if not terminal:
                continue
            if request.num_computed_tokens != span.token_start:
                raise RuntimeError("rlt completed a token span ahead of its committed prefix")
            if span.verifies_block:
                emitted = len(token_rows.get(span.request_id, ()))
                if not 0 < emitted <= span.token_count:
                    raise RuntimeError("invalid committed length for an rlt speculative block")
                request.num_computed_tokens = span.token_start + emitted
                if self.trace_steps:
                    logger.info(
                        "rlt block verdict request=%s drafted=%d accepted=%d",
                        span.request_id,
                        span.token_count - 1,
                        emitted - 1,
                    )
            else:
                request.num_computed_tokens = span.token_end
            if work.prefill:
                self.kv.cache_blocks(request, min(span.token_end, request.num_prompt_tokens))
            del state.spans[span.token_start]
            if work.produces_token:
                tokens = token_rows.get(span.request_id, [])
                if not tokens:
                    raise RuntimeError(f"rlt final op did not sample request {span.request_id}")
                if work.draft_token is not None:
                    accepted = work.draft_token == tokens[0]
                    if self.trace_steps:
                        logger.info(
                            "rlt draft verdict request=%s accepted=%s", span.request_id, accepted
                        )
                    if accepted:
                        tokens[0] = work.draft_token
                if self.trace_steps and not self.layout.has_coda:
                    logger.info(
                        "rlt commit request=%s position=%d depth=%d",
                        span.request_id,
                        span.token_end,
                        work.completed_depth + 1,
                    )
                logprobs = None
                assert request.sampling_params is not None
                if request.sampling_params.num_logprobs is not None:
                    if isinstance(model_runner_output, LoopModelRunnerOutput):
                        logprobs = model_runner_output.logprobs_by_request.get(span.request_id)
                    elif model_runner_output.logprobs is not None:
                        logprobs = model_runner_output.logprobs.slice_request(
                            row_indices[span.request_id], len(tokens)
                        )
                if self.decode_pipeline and (lookahead := state.spans.get(span.token_end)):
                    retained = lookahead.input_token == tokens[0]
                    if self.trace_steps:
                        logger.info(
                            "rlt pipeline request=%s position=%d retained=%s",
                            span.request_id,
                            span.token_end,
                            retained,
                        )
                    if retained:
                        lookahead.tentative = False
                    else:
                        del state.spans[span.token_end]
                        self._discarded_states[span.request_id] = (span.token_end,)
                self._commit_tokens(request, tokens, grouped, logprobs=logprobs)
            lookahead = state.spans.get(span.token_end)
            if (
                lookahead is not None
                and lookahead.awaiting_coda_at == span.token_start
                and not request.is_finished()
            ):
                lookahead.awaiting_coda_at = None
            self._release_finished(state)

        clients = grouped.keys() | self._finished_by_client.keys()
        results = {
            client: EngineCoreOutputs(
                outputs=grouped.get(client, []),
                finished_requests=self._finished_by_client.get(client),
            )
            for client in clients
        }
        self._finished_by_client.clear()
        return results

    def _commit_tokens(
        self,
        request: LoopRequest,
        tokens: list[int],
        grouped: dict[int, list[EngineCoreOutput]],
        *,
        logprobs: LogprobsLists | None,
    ) -> None:
        accepted = []
        self._resolve_output_placeholder(request)
        for token in tokens:
            request.append_output_token_ids(token)
            accepted.append(token)
            if check_stop(request, self.max_model_len):
                break
        grouped[request.client_index].append(
            EngineCoreOutput(
                request.request_id,
                accepted,
                new_logprobs=(
                    logprobs.slice_request(0, len(accepted)) if logprobs is not None else None
                ),
                finish_reason=request.get_finished_reason(),
                stop_reason=request.stop_reason,
            )
        )

    def _resolve_output_placeholder(self, request: LoopRequest) -> None:
        pass

    def _release_finished(self, state: _RequestState) -> None:
        request = state.request
        if not request.is_finished() or state.in_flight:
            return
        self.kv.free(request)
        self._states.pop(request.request_id)
        if state.known_to_worker:
            self._finished.add(request.request_id)
        if self._include_finished_set:
            self._finished_by_client[request.client_index].add(request.request_id)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[LoopRequest]:
        if request_ids is None:
            request_ids = tuple(self._states)
        elif isinstance(request_ids, str):
            request_ids = (request_ids,)
        finished = []
        for request_id in request_ids:
            state = self._states.get(request_id)
            if state is not None and not state.request.is_finished():
                state.request.status = finished_status
                finished.append(state.request)
                self._release_finished(state)
        return finished

    def has_request(self, request_id: str) -> bool:
        return request_id in self._states

    def get_num_unfinished_requests(self) -> int:
        return sum(not state.request.is_finished() for state in self._states.values())

    def has_finished_requests(self) -> bool:
        return bool(self._finished or self._rejected_by_client)

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        if reset_running_requests:
            running = [
                state
                for state in self._states.values()
                if state.request.status == RequestStatus.RUNNING
            ]
            if self._in_flight or any(not self._can_replay(state.request) for state in running):
                return False
            for state in running:
                self._preempt(state)
        return self.kv.reset_prefix_cache()

    def reset_encoder_cache(self) -> None:
        pass

    def get_request_counts(self) -> tuple[int, int]:
        running = sum(
            state.request.status == RequestStatus.RUNNING for state in self._states.values()
        )
        return running, self.get_num_unfinished_requests() - running

    def get_kv_cache_usage(self) -> float:
        return self.kv.usage

    def make_stats(self) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        running, waiting = self.get_request_counts()
        return SchedulerStats(
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            kv_cache_usage=self.kv.usage,
        )

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def update_draft_token_ids(self, draft_token_ids):
        pass

    def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
        pass

    def shutdown(self) -> None:
        for state in self._states.values():
            self.kv.free(state.request)
        self._states.clear()
        self._in_flight.clear()
