"""Schedule one loop operation using vLLM's request and KV interfaces."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, cast

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    IterationDetails,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import DraftTokenIds, LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_rlt.config import (
    LoopRuntimeConfig,
    coalesce_adaptive_batches,
    supports_prefill_pipeline,
)
from vllm_rlt.core.batch_builder import BatchCandidate, LoopBatchBuilder
from vllm_rlt.core.kv_reservation import (
    EntryCheckpoint,
    LoopKVCacheManager,
    commit_reservation,
    discard_failed_entry,
    reserve_slots,
    reset_preempted_request,
)
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.core.ready_queue import CodaKey, ReadyQueueView, ReadyWork, block_batch_key, coda_key
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduling_policy import ScheduleOp, is_full, policy_order
from vllm_rlt.core.state import (
    ScheduledSpans,
    _RequestState,
    _SpanProgress,
    _SpeculativeBlock,
    _Submission,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal import MultiModalRegistry
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

logger = init_logger("vllm.rlt.loop_scheduler")

_Selection = tuple[ScheduledSpans, LoopOp | None, set[str]]


class LoopScheduler(SchedulerInterface):
    """Coordinate loop dispatch and apply completions in submission order."""

    connector = None
    ec_connector = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
    ) -> None:
        config = vllm_config.scheduler_config
        model_config = vllm_config.model_config
        assert model_config is not None
        self.layout = LoopLayout.from_model_config(model_config)
        self.max_model_len = model_config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_active_seqs = getattr(config, "max_num_active_seqs", None) or self.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_num_scheduled_tokens = min(
            getattr(config, "max_num_scheduled_tokens", None) or self.max_num_batched_tokens,
            self.max_num_batched_tokens,
        )
        self._reserve_full_input = (
            self.layout.full_input_admission and config.scheduler_reserve_full_isl
        )
        self.options = options = LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], vllm_config.additional_config)
        )
        self._coalesce_adaptive_batches = coalesce_adaptive_batches(vllm_config, kv_cache_config)
        self._schedule_ops = policy_order(options)
        self._num_dispatches = 0
        self._last_selected_op: ScheduleOp | None = None
        self.prefill_chunk_size = min(
            self.max_num_scheduled_tokens,
            getattr(config, "long_prefill_token_threshold", 0) or self.max_num_scheduled_tokens,
        )
        self.prefill_window = options.prefill_window or (
            2 * self.max_num_scheduled_tokens * self.layout.num_loops
        )
        if self.prefill_window < self.prefill_chunk_size * self.layout.num_loops:
            raise ValueError("RLT prefill window must fit a full chunk through all CORE rounds")
        self._prefill_window_blocked = False
        self._priority_policy = getattr(config, "policy", "fcfs") == "priority"
        self._core_fcfs = self.layout.prefer_running_core and not self._priority_policy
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
        self._cross_depth_decode = options.cross_depth_decode and self._mixed_prefill_core
        self._unified_coda = options.unified_coda and self.layout.has_coda
        if self.decode_pipeline and (
            not self.self_speculation
            or self.speculative_tokens > 1
            or not config.async_scheduling
            or getattr(model_config.hf_text_config, "loop_share_cache", False)
        ):
            raise ValueError(
                "Decode pipelining requires async single-draft speculation and per-pass KV"
            )
        if self.self_speculation and not (self.layout.has_coda and self.layout.self_speculation):
            raise ValueError("This model does not support RLT self-speculation.")
        if self.speculative_tokens > 1 and (
            vllm_config.parallel_config.tensor_parallel_size != 1
            or getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "data_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1) != 1
            or getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1) != 1
            or vllm_config.kv_transfer_config is not None
            or vllm_config.lora_config is not None
            or vllm_config.speculative_config is not None
            or getattr(model_config, "logits_processors", None)
            or getattr(model_config.hf_text_config, "loop_share_cache", False)
        ):
            raise ValueError("rlt block speculation requires single-GPU Inkling with per-pass KV")
        self.collect_stats = collect_stats
        self._num_preempted_reqs = 0
        self._kv_cache_manager: KVCacheManager = LoopKVCacheManager(
            kv_cache_config,
            self.max_model_len,
            block_size,
            hash_block_size or block_size,
            enable_caching=vllm_config.cache_config.enable_prefix_caching,
            collect_stats=collect_stats,
        )
        self._needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self.connector = None
        if vllm_config.kv_transfer_config is not None:
            from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
            from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

            self.connector = KVConnectorFactory.create_connector(
                config=vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=kv_cache_config,
            )
        # Mamba publishes from its cursor on free and tracks one pending range per request.
        self._publish_generated_prefix = not any(
            is_mamba_group(group) for group in kv_cache_config.kv_cache_groups
        )
        self._request_states: dict[str, _RequestState] = {}
        # Count queued and in-flight prefill spans until commit, rollback or release.
        self._num_active_prefill_spans = 0
        self._submissions_by_output_id: dict[int, tuple[_Submission, ...]] = {}
        self._cow_retained_by_output_id: dict[int, list[KVCacheBlock]] = {}
        self._req_ids_to_remove_from_worker: set[str] = set()
        self._discarded_states: dict[str, tuple[int, ...]] = {}
        self._deferred_connector_frees: dict[str, tuple[_RequestState, bool]] = {}
        self._remote_admission_ids: set[str] = set()
        self._remote_first_tokens: dict[str, int] = {}
        self._finished_req_ids_by_client: dict[int, set[str]] = defaultdict(set)
        self._rejected_outputs_by_client: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        self._include_finished_set = include_finished_set
        self._pause_state = PauseState.UNPAUSED

    def get_kv_connector(self):
        """Expose the V1 connector to EngineCore's scheduler boundary."""

        return self.connector

    @property
    def last_selected_op(self) -> ScheduleOp | None:
        return self._last_selected_op

    def add_request(self, request: Request) -> None:
        # The plugin request patch gives EngineCore a LoopRequest.
        request = cast(LoopRequest, request)
        try:
            self._validate_request(request)
        except VLLMValidationError as error:
            self._rejected_outputs_by_client[request.client_index].append(
                EngineCoreOutput(
                    request.request_id,
                    [],
                    finish_reason=FinishReason.ERROR,
                    error=RequestError(code="validation_error", message=str(error)),
                )
            )
            return
        self._request_states[request.request_id] = _RequestState(request)
        if self.collect_stats:
            request.record_event(EngineCoreEventType.QUEUED)

    def _validate_request(self, request: LoopRequest) -> None:
        if request.request_id in self._request_states:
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
        self._kv_cache_manager.new_step_starts()
        self._start_remote_admissions()
        capacity = self._prefill_capacity()
        ready = self._collect_ready_work(throttle_prefills, capacity)
        selected, selected_op, admitted_ids = self._select_and_reserve_batch(
            ready, capacity, throttle_prefills
        )

        output = LoopSchedulerOutput.make_empty()
        output.op = selected_op
        output.finished_req_ids, self._req_ids_to_remove_from_worker = (
            self._req_ids_to_remove_from_worker,
            set(),
        )
        output.discarded_states, self._discarded_states = self._discarded_states, {}
        cached = output.scheduled_cached_reqs
        context_requests = 0
        context_tokens = 0
        submissions = []
        spans = []
        counts = output.num_scheduled_tokens
        for state, span in selected:
            request = state.request
            work = state.spans[span.token_start]
            request_id = span.request_id
            previous = counts.get(request_id)
            if previous is None:
                counts[request_id] = span.token_count
                if request_id in admitted_ids:
                    if self.collect_stats:
                        request.record_event(EngineCoreEventType.SCHEDULED)
                    # On dispatch, the reservation has succeeded and advanced only by
                    # the cache hit. The response's prefill stats use the first admission.
                    hit = request.num_computed_tokens
                    self._kv_cache_manager.record_prefix_cache_stats(request, hit)
                    if request.prefill_stats is not None and request.num_preemptions == 0:
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=hit,
                            num_external_cached_tokens=0,
                        )
                    output.scheduled_new_reqs.append(
                        NewRequestData.from_request(
                            request,
                            self._kv_cache_manager.get_block_ids(request_id),
                            list(request.all_token_ids),
                        )
                    )
                else:
                    cached.req_ids.append(request_id)
                    cached.new_block_ids.append(state.new_block_ids)
                    cached.num_computed_tokens.append(
                        span.token_start
                        if work.awaiting_commit_at is not None
                        else request.num_computed_tokens
                    )
                    cached.num_output_tokens.append(request.num_output_tokens)
                state.new_block_ids = None
            else:
                counts[request_id] = previous + span.token_count
            if span.prefill:
                context_requests += 1
                context_tokens += span.token_count
            state.num_in_flight_spans += 1
            assert selected_op is not None
            work.ready_since_dispatch = None
            advanced_after_schedule = self._update_span_after_schedule(
                state, work, selected_op, span
            )
            spans.append(span)
            submissions.append(_Submission(state, work, span, advanced_after_schedule))
        for request_id in self._remote_admission_ids:
            state = self._request_states[request_id]
            request = state.request
            new_request = NewRequestData.from_request(
                request,
                self._kv_cache_manager.get_block_ids(request_id),
                list(request.all_token_ids),
            )
            # The remote prefill does not send its sampled token.  The first
            # Decode forward therefore consumes the final prompt token while
            # attending to the transferred prompt KV, just like a local
            # prefill-to-decode transition.
            new_request.rlt_remote_prefill = True
            output.scheduled_new_reqs.append(new_request)
            state.new_block_ids = None
        self._remote_admission_ids.clear()
        if submissions:
            self._submissions_by_output_id[id(output)] = tuple(submissions)
            self._num_dispatches += 1
        new_block_ids = self._kv_cache_manager.take_new_block_ids()
        if self._needs_kv_cache_zeroing and new_block_ids:
            output.new_block_ids_to_zero = new_block_ids
        kv_cache_block_copies, cow_retained_blocks = (
            self._kv_cache_manager.take_kv_cache_block_copies()
        )
        if kv_cache_block_copies:
            output.kv_cache_block_copies = kv_cache_block_copies
            if submissions:
                self._cow_retained_by_output_id[id(output)] = cow_retained_blocks
            else:
                self._kv_cache_manager.block_pool.free_blocks(cow_retained_blocks)
        output.spans = tuple(spans)
        output.total_num_scheduled_tokens = sum(counts.values())
        output.iteration_details = IterationDetails(
            num_prefill_requests=context_requests,
            num_prefill_tokens=context_tokens,
            num_decode_requests=len(selected) - context_requests,
            num_decode_tokens=output.total_num_scheduled_tokens - context_tokens,
        )
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        return output

    def _select_and_reserve_batch(
        self, ready: list[ReadyWork], capacity: int, throttle_prefills: bool
    ) -> _Selection:
        self._last_selected_op = None
        if not ready:
            return [], None, set()
        if (
            len(ready) == 1
            and len(self._request_states) == 1
            and (single := self._select_single_request(ready[0])) is not None
        ):
            return single
        failed: dict[str, ReadyWork] = {}
        ops = self._schedule_ops
        uniform_op = self._uniform_batch_op(ready)
        if uniform_op is not None:
            ready.sort(key=ReadyWork.request_sort_key)
            stage = ready[0].op
            if stage is not LoopOp.PRELUDE:
                self._last_selected_op = uniform_op
                return self._make_reserved_spans(ready), stage, set()
            selected = self._reserve_decode_preludes(ready, failed)
            if selected:
                self._last_selected_op = uniform_op
                return selected, stage, set()
            # Match the failed PRELUDE_SUBMIT retry, including reconsidering
            # waiting entries and reclaiming pages after all ordinary choices.
            ready = self._collect_ready_work(throttle_prefills, capacity, failed)
            ops = (uniform_op,)
        builder = LoopBatchBuilder(self, ReadyQueueView(self, ready), capacity)
        fallback = None
        for op in ops:
            if op is ScheduleOp.CODA_SUBMIT and (
                self.speculative_tokens > 1 or self.decode_pipeline
            ):
                fallback = iter(builder.fallback_order())
            if fallback is not None:
                op = next(fallback)
            while True:
                before = len(failed)
                for candidate in builder.candidates(op):
                    if not builder.is_candidate_valid(op, candidate, candidate.batch_work):
                        continue
                    selected, admitted_ids = self._reserve_batch(builder, op, candidate, failed)
                    if selected:
                        self._last_selected_op = op
                        return selected, candidate.batch_work[0].op, admitted_ids
                    if len(failed) != before:
                        break
                if len(failed) == before:
                    break
                # A failed admission leaves an active-request slot available
                # for the next waiter, even if the first view had only one slot.
                available = self._collect_ready_work(throttle_prefills, capacity, failed)
                builder = LoopBatchBuilder(self, ReadyQueueView(self, available), capacity)
                # A basic submission can still run another entry from the same
                # queue. An optimization that lost its witness yields priority.
                if op not in (ScheduleOp.PRELUDE_SUBMIT, ScheduleOp.CORE_BEST_EFFORT):
                    break

        return self._retry_blocked_entries(failed.values())

    def _select_single_request(self, item: ReadyWork) -> _Selection | None:
        if (
            not self.layout.has_prelude
            or self.self_speculation
            or self.split_prefill_coda
            or item.ready_since_dispatch
            <= self._num_dispatches - self.options.scheduler_aging_steps
            or not 0 < item.token_count <= self.max_num_scheduled_tokens
        ):
            return None
        state, work = item.state, item.progress
        admitted_ids: set[str] = set()
        if item.op is LoopOp.PRELUDE:
            if work is not None:
                return None
            if item.prefill and self._mixed_prefill_core:
                last = next(reversed(state.spans.values()), None)
                start = (
                    last.token_start + last.token_count
                    if last
                    else state.request.num_computed_tokens
                )
                if start + item.token_count < state.request.num_prompt_tokens:
                    return None  # The builder may append another prompt chunk.
            admitting = state.request.status != RequestStatus.RUNNING
            work = self._reserve_span(state, item.token_count, [], allow_preemption=False)
            if work is None:
                discard_failed_entry(self._kv_cache_manager, state)
                # The sole failed entry was the last ordinary policy option.
                return self._retry_blocked_entries((item,))
            if admitting:
                admitted_ids.add(item.request_id)
            op = ScheduleOp.PRELUDE_SUBMIT
        elif work is None:
            return None
        elif item.op is LoopOp.CODA:
            op = ScheduleOp.CODA_SUBMIT
        elif self.options.scheduler_enable_full_core and is_full(
            item.token_count, 1, self.max_num_scheduled_tokens, self.max_num_seqs
        ):
            op = ScheduleOp.SAME_DEPTH_CORE_FULL
        else:
            op = ScheduleOp.CORE_BEST_EFFORT
        self._last_selected_op = op
        return [(state, self._make_span(state.request, work, item.op))], item.op, admitted_ids

    def _uniform_batch_op(self, ready: list[ReadyWork]) -> ScheduleOp | None:
        if self.decode_pipeline or len(ready) > self.max_num_seqs:
            return None
        first = ready[0]
        stage = first.op
        cutoff = self._num_dispatches - self.options.scheduler_aging_steps
        if stage is LoopOp.PRELUDE:
            if len(ready) <= self.max_num_scheduled_tokens and all(
                i.op is stage
                and not i.prefill
                and i.progress is None
                and i.token_count == 1
                and i.ready_since_dispatch > cutoff
                for i in ready
            ):
                # Readiness exposes at most one new entry per request.
                return ScheduleOp.PRELUDE_SUBMIT
            return None

        if first.progress is None:
            return None
        blockwise = self.speculative_tokens > 1
        depth = first.depth
        first_key: CodaKey | tuple[int, bool] | None = None
        if stage is LoopOp.CODA:
            first_key = coda_key(first, first.progress.draft_coda, unified=self._unified_coda)
        elif blockwise:
            first_key = block_batch_key(first)
        tokens = 0
        owners = set()
        for item in ready:
            work = item.progress
            if (
                item.op is not stage
                or work is None
                or item.ready_since_dispatch <= cutoff
                or item.token_count <= 0
            ):
                return None
            if stage is LoopOp.CODA:
                if coda_key(item, work.draft_coda, unified=self._unified_coda) != first_key:
                    return None
            elif item.depth != depth or (blockwise and block_batch_key(item) != first_key):
                return None
            owner = item.state.request.request_id
            if owner in owners:
                return None
            owners.add(owner)
            tokens += item.token_count
        if tokens > self.max_num_scheduled_tokens:
            return None

        # Every row fits the same execution class. A single stage provides
        # no merge target, and there is no overdue work to promote.
        if stage is LoopOp.CODA:
            return ScheduleOp.CODA_SUBMIT
        if self.options.scheduler_enable_full_core and is_full(
            tokens, len(ready), self.max_num_scheduled_tokens, self.max_num_seqs
        ):
            return ScheduleOp.SAME_DEPTH_CORE_FULL
        return ScheduleOp.CORE_BEST_EFFORT

    def _reserve_decode_preludes(
        self, ready: list[ReadyWork], failed: dict[str, ReadyWork]
    ) -> ScheduledSpans:
        selected: ScheduledSpans = []
        for item in ready:
            state = item.state
            work = self._reserve_span(state, 1, selected, allow_preemption=False)
            if work is None:
                failed[item.request_id] = item
            else:
                selected.append((state, self._make_span(state.request, work, LoopOp.PRELUDE)))
        return selected

    def _retry_blocked_entries(self, failed: Iterable[ReadyWork]) -> _Selection:
        # A smaller legal entry can make progress under page pressure. Evict
        # only for running requests, after all non-preempting choices failed.
        blocked = sorted(failed, key=ReadyWork.request_sort_key)
        minimum = ((i, 1, False) for i in blocked if i.prefill and i.token_count > 1)
        reclaim = (
            (i, i.token_count, True)
            for i in blocked
            if i.state.request.status == RequestStatus.RUNNING
            and not (i.prefill and i.state.spans)
            and self._get_pending_span_for_lookahead(i.state) is None
        )
        for item, size, preempt in chain(minimum, reclaim):
            state = item.state
            admitting = state.request.status != RequestStatus.RUNNING
            work = self._reserve_span(state, size, [], allow_preemption=preempt)
            if work is None:
                discard_failed_entry(self._kv_cache_manager, state)
                continue
            self._last_selected_op = (
                ScheduleOp.PRELUDE_SUBMIT
                if item.op is LoopOp.PRELUDE
                else ScheduleOp.CORE_BEST_EFFORT
            )
            admitted_ids = {item.request_id} if admitting else set()
            return [(state, self._make_span(state.request, work, item.op))], item.op, admitted_ids
        return [], None, set()

    def _reserve_batch(
        self,
        builder: LoopBatchBuilder,
        op: ScheduleOp,
        candidate: BatchCandidate,
        failed: dict[str, ReadyWork],
    ) -> tuple[ScheduledSpans, set[str]]:
        if candidate.batch_work[0].op is not self.layout.first_op:
            return self._make_reserved_spans(candidate.batch_work), set()
        # Only conditional operations at the entry stage need an undo log.
        conditional = op in (
            ScheduleOp.SAME_DEPTH_CORE_FULL,
            ScheduleOp.CROSS_DEPTH_CORE_FULL,
            ScheduleOp.PRELUDE_FOR_CORE_REFILL,
        )
        undo = []
        selected_work: list[ReadyWork] = []
        admitted_ids: set[str] = set()
        prefill_reserved = 0
        preempted = False
        for item in candidate.batch_work:
            state = item.state
            running = state.request.status == RequestStatus.RUNNING
            if preempted and not running:
                continue
            if item.progress is not None:
                selected_work.append(item)
                continue

            checkpoint = (
                EntryCheckpoint.capture(self._kv_cache_manager, state) if conditional else None
            )
            work = self._reserve_span(state, item.token_count, [], allow_preemption=False)
            fcfs_entry = self._core_fcfs and not state.num_in_flight_spans
            if work is None and fcfs_entry and running and not conditional:
                protected = {entry.request_id for entry in selected_work}
                while work is None and self._try_preempt_for_kv(state, protected):
                    preempted = True
                    work = self._reserve_span(state, item.token_count, [], allow_preemption=False)

            if work is None:
                discard_failed_entry(self._kv_cache_manager, state)
                if fcfs_entry and conditional:
                    # Roll back and let best effort reconsider the original queue.
                    selected_work.clear()
                    break
                if (
                    fcfs_entry
                    and not running
                    and (
                        selected_work
                        or any(
                            other.request.status == RequestStatus.RUNNING
                            or other.num_in_flight_spans
                            for other in self._request_states.values()
                        )
                    )
                ):
                    # Keep the blocked waiter at the head and dispatch work already selected.
                    break
                failed[item.request_id] = item
                if (
                    candidate.required_work is not None
                    and item.state is candidate.required_work.state
                ):
                    break
                continue

            if checkpoint is not None:
                undo.append((checkpoint, work))
            if not running:
                admitted_ids.add(item.request_id)
            if work.prefill:
                prefill_reserved += work.token_count
            selected_work.append(
                ReadyWork(
                    state,
                    work,
                    item.op,
                    item.depth,
                    work.token_count,
                    work.prefill,
                    item.priority_key,
                    item.ready_since_dispatch,
                )
            )
        changed = undo or len(selected_work) != len(candidate.batch_work)
        if not selected_work or (
            changed and not builder.is_candidate_valid(op, candidate, selected_work)
        ):
            for checkpoint, work in reversed(undo):
                checkpoint.rollback(self._kv_cache_manager, work)
                self._num_active_prefill_spans -= work.prefill
            return [], set()
        selected_spans = self._make_reserved_spans(selected_work)
        if selected_work[0].op is LoopOp.PRELUDE:
            # These contiguous chunks cannot reach CORE[0] before their
            # predecessor, so appending them preserves an immediate refill.
            capacity = builder.prefill_capacity - prefill_reserved
            for item, count in builder.prelude_extensions(
                selected_work, capacity, candidate.required_work
            ):
                if item.request_id in failed:
                    continue
                tail = self._reserve_span(item.state, count, selected_spans, allow_preemption=False)
                if tail is None:
                    failed[item.request_id] = item
                else:
                    span = self._make_span(item.state.request, tail, LoopOp.PRELUDE)
                    selected_spans.append((item.state, span))
        return selected_spans, admitted_ids

    def _make_reserved_spans(self, ready: list[ReadyWork]) -> ScheduledSpans:
        stage = ready[0].op
        # Every entry either had a reservation or acquired one during selection.
        selected = [
            (item.state, self._make_span(item.state.request, item.progress, stage))  # type: ignore[arg-type]
            for item in ready
        ]
        if stage is LoopOp.CODA and self.split_prefill_coda:
            budget = self.max_num_scheduled_tokens - sum(item.token_count for item in ready)
            self._append_split_prefill_coda(selected, ready, budget)
        return selected

    def _ready_reserved_spans(self) -> list[tuple[_RequestState, _SpanProgress]]:
        if self._pause_state == PauseState.PAUSED_ALL:
            return []
        return [
            (state, work)
            for state in self._request_states.values()
            if state.request.status == RequestStatus.RUNNING
            and state.spans
            and not (self.decode_pipeline and state.num_in_flight_spans)
            for work in self._ready_spans(state)
            if work is not None
        ]

    def _prefill_capacity(self) -> int:
        outstanding = 0
        if self._num_active_prefill_spans:
            outstanding = sum(
                work.token_count * (work.depth_limit - work.completed_depth - 1)
                for state in self._request_states.values()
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

    def _ready_work_hold_filter(
        self,
    ) -> Callable[[_RequestState, _SpanProgress | None, bool], bool] | None:
        return None

    def _iter_ready_work(
        self,
        throttle_prefills: bool,
        prefill_capacity: int,
        failed_entries: Collection[str] = (),
        *,
        update_ready_since: bool = False,
        is_held: Callable[[_RequestState, _SpanProgress | None, bool], bool] | None = None,
    ) -> Iterator[ReadyWork]:
        dispatch = self._num_dispatches
        is_held_waiting = (
            (lambda state: is_held(state, None, True)) if is_held is not None else None
        )
        for state in self._iter_schedulable_requests(
            throttle_prefills,
            failed_entries,
            update_ready_since=update_ready_since,
            is_held_waiting=is_held_waiting,
        ):
            if self.decode_pipeline and state.num_in_flight_spans:
                continue
            for work in self._ready_spans(state):
                if work is None:
                    if state.request.request_id in failed_entries:
                        continue
                    entry = self._get_ready_entry_work(state, prefill_capacity)
                    if entry is None:
                        if update_ready_since:
                            state.ready_since_dispatch = None
                        continue
                    if (
                        is_held is not None
                        and state.request.status == RequestStatus.RUNNING
                        and is_held(state, None, entry.prefill)
                    ):
                        continue
                    if update_ready_since:
                        state.ready_since_dispatch = entry.ready_since_dispatch
                    yield entry
                else:
                    if is_held is not None and is_held(state, work, work.prefill):
                        continue
                    ready_since = (
                        dispatch if work.ready_since_dispatch is None else work.ready_since_dispatch
                    )
                    if update_ready_since and work.ready_since_dispatch is None:
                        work.ready_since_dispatch = ready_since
                    priority_key = (state.request.priority, 0) if self._priority_policy else (0, 0)
                    # _ready_spans only yields progress with a ready successor.
                    yield ReadyWork(
                        state,
                        work,
                        work.next_op,  # type: ignore[arg-type]
                        work.next_depth,
                        work.token_count,
                        work.prefill,
                        priority_key,
                        ready_since,
                    )

    def _collect_ready_work(
        self, throttle_prefills: bool, prefill_capacity: int, failed_entries: Collection[str] = ()
    ) -> list[ReadyWork]:
        ready, entries = [], []
        for item in self._iter_ready_work(
            throttle_prefills,
            prefill_capacity,
            failed_entries,
            update_ready_since=True,
            is_held=self._ready_work_hold_filter(),
        ):
            if item.progress is None:
                entries.append(item)
            else:
                ready.append(item)
        if self._prefill_window_blocked and ready:
            for entry in entries:
                if entry.prefill:
                    entry.state.ready_since_dispatch = None
            entries = [entry for entry in entries if not entry.prefill]
        ready.extend(entries)
        return ready

    def _get_ready_entry_work(
        self, state: _RequestState, prefill_capacity: int
    ) -> ReadyWork | None:
        request = state.request
        last = next(reversed(state.spans.values())) if state.spans else None
        start = request.num_computed_tokens if last is None else last.token_start + last.token_count
        prefill = (
            start < request.num_prompt_tokens and not state.remote_decode
        ) or request.status != RequestStatus.RUNNING
        available = request.num_tokens - start
        # Readiness has already qualified a decode with a live span as a one-token lookahead.
        if not prefill and last is not None:
            available = 1
        elif state.remote_decode and not prefill and request.num_output_tokens < request.max_tokens:
            # A remote prefill supplies the complete prompt KV.  The upstream
            # request has not produced an output token yet, so its current
            # token count still ends at the prompt even though decode can run.
            available = 1
        num_tokens = min(available, self.max_num_scheduled_tokens)
        if prefill:
            num_tokens = min(num_tokens, self.prefill_chunk_size, prefill_capacity)
        if num_tokens <= 0:
            return None
        ready_since_dispatch = (
            self._num_dispatches
            if state.ready_since_dispatch is None
            else state.ready_since_dispatch
        )
        priority_key = (request.priority, 0) if self._priority_policy else (0, 0)
        return ReadyWork(
            state,
            None,
            self.layout.first_op,
            0,
            num_tokens,
            prefill,
            priority_key,
            ready_since_dispatch,
        )

    def _append_split_prefill_coda(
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

    def _iter_schedulable_requests(
        self,
        throttle_prefills: bool,
        failed_entries: Collection[str] = (),
        *,
        update_ready_since: bool = True,
        is_held_waiting: Callable[[_RequestState], bool] | None = None,
    ) -> Iterator[_RequestState]:
        if self._pause_state == PauseState.PAUSED_ALL:
            return
        num_running = 0
        num_draining = 0
        waiting = []
        for state in self._request_states.values():
            status = state.request.status
            if status == RequestStatus.RUNNING:
                num_running += 1
                yield state
            elif (
                status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                and state.request.request_id not in failed_entries
            ):
                waiting.append(state)
            elif status == RequestStatus.WAITING_FOR_REMOTE_KVS or state.num_in_flight_spans:
                # Worker slots stay occupied until the finished request's receipts drain.
                num_draining += 1

        # Candidates are collected before any KV reservation or preemption.
        if not waiting:
            return
        worker_slots = self.max_num_seqs - num_running - num_draining
        available = max(0, min(self.max_num_active_seqs - num_running, worker_slots))
        if self._pause_state == PauseState.PAUSED_NEW or (throttle_prefills and num_running):
            available = 0
        if not available:
            if update_ready_since:
                for state in waiting:
                    state.ready_since_dispatch = None
            return
        if len(waiting) > available:
            waiting.sort(
                key=lambda state: (
                    state.request.priority if self._priority_policy else 0,
                    state.request.arrival_time,
                )
            )
        admitted = 0
        for state in waiting:
            if is_held_waiting is not None and is_held_waiting(state):
                continue
            if admitted < available:
                admitted += 1
                yield state
            elif update_ready_since:
                # A capacity-blocked admission is no longer ready.
                state.ready_since_dispatch = None

    def _start_remote_admissions(self) -> None:
        """Reserve destination blocks and park asynchronous remote prefills."""
        if self.connector is None:
            return
        num_running = sum(
            state.request.status == RequestStatus.RUNNING for state in self._request_states.values()
        )
        num_draining = sum(
            state.request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            or state.num_in_flight_spans
            for state in self._request_states.values()
        )
        available = max(
            0,
            min(
                self.max_num_seqs - num_running - num_draining,
                self.max_num_active_seqs - num_running,
            ),
        )
        for state in self._request_states.values():
            if available <= 0:
                break
            request = state.request
            if request.status != RequestStatus.WAITING or state.spans:
                continue
            matched, load_async = self.connector.get_num_new_matched_tokens(
                request, request.num_computed_tokens
            )
            if not load_async or matched <= 0:
                continue
            first_token = (getattr(request, "kv_transfer_params", None) or {}).get(
                "remote_first_token_id"
            )
            appended_first_token = False
            if first_token is not None:
                if isinstance(first_token, bool) or not isinstance(first_token, int):
                    raise VLLMValidationError("remote_first_token_id must be an integer")
                request.append_output_token_ids(first_token)
                appended_first_token = True
            blocks = self._kv_cache_manager.allocate_slots(
                request,
                0,
                num_new_computed_tokens=0,
                new_computed_blocks=self._kv_cache_manager.empty_kv_cache_blocks,
                num_external_computed_tokens=int(matched),
                delay_cache_blocks=True,
                full_sequence_must_fit=self._reserve_full_input,
            )
            if blocks is None:
                if appended_first_token:
                    request._output_token_ids.pop()
                    request._all_token_ids.pop()
                continue
            allocated_blocks = self._kv_cache_manager.get_blocks(request.request_id)
            state.new_block_ids = allocated_blocks.get_block_ids(allow_none=True)
            state.remote_num_tokens = int(matched)
            state.remote_decode = True
            if first_token is not None:
                self._remote_first_tokens[request.request_id] = first_token
            # Register the worker-side request at the remote prefix length.
            # No forward is issued while the request waits for the transfer,
            # and the first executable span is therefore a decode sample.
            request.num_computed_tokens = int(matched)
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
            self.connector.update_state_after_alloc(request, allocated_blocks, int(matched))
            self._remote_admission_ids.add(request.request_id)
            available -= 1

    def _prefill_window_open(self, state: _RequestState) -> bool:
        if len(state.spans) >= self.layout.num_loops:
            return False
        last = next(reversed(state.spans.values()))
        return last.token_start + last.token_count < state.request.num_prompt_tokens

    def _ready_spans(self, state: _RequestState) -> Iterable[_SpanProgress | None]:
        spans = state.spans
        if not spans:
            return (None,)
        if len(spans) == 1:
            active = spans.values()
            work = next(iter(active))
            entry = (
                (
                    self._mixed_prefill_core
                    and work.prefill
                    and self.layout.num_loops > 1
                    and work.token_start + work.token_count < state.request.num_prompt_tokens
                )
                or (self.decode_pipeline and self._get_lookahead_draft_token(state) is not None)
                or (
                    work.next_op is None and self._get_pending_span_for_lookahead(state) is not None
                )
            )
            if work.next_op is not None and work.awaiting_commit_at is None:
                return (None, work) if entry else active
            return (None,) if entry else ()
        return self._ready_pipelined_spans(state)

    def _ready_pipelined_spans(self, state: _RequestState) -> Iterator[_SpanProgress | None]:
        if self._mixed_prefill_core and self._prefill_window_open(state):
            yield None
        previous = None
        for work in state.spans.values():
            if (
                work.next_op is not None
                and work.awaiting_commit_at is None
                and (
                    previous is None
                    or (work.next_op is LoopOp.CORE and previous.completed_depth >= work.next_depth)
                )
            ):
                yield work
            previous = work

    def _make_span(self, request: LoopRequest, work: _SpanProgress, op: LoopOp) -> LoopSpan:
        last_core = op is LoopOp.CORE and work.next_depth + 1 == work.depth_limit
        block = work.speculative_block
        return LoopSpan(
            request.request_id,
            work.token_start,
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
            # Ouro's terminal pass updates the device cursor before an overlapping chunk.
            # Other prefill pipelines can resume behind that cursor.
            explicit_position=block is not None
            or (
                work.prefill
                and not (self.layout.async_core_lookahead and work.awaiting_commit_at is not None)
                and (
                    work.token_start != request.num_computed_tokens
                    or (self._mixed_prefill_core and work.token_count < request.num_prompt_tokens)
                )
            ),
            block_start=block.token_start if block is not None else None,
        )

    def _proposes_draft(self, work: _SpanProgress) -> bool:
        block = work.speculative_block
        return (
            self.self_speculation
            and not work.prefill
            and work.next_depth == 0
            and not work.tentative
            and work.depth_limit > 1
            and (
                self.speculative_tokens == 1
                or block is not None
                and work.token_start < block.token_start + block.token_count - 1
            )
        )

    @staticmethod
    def _can_split_prefill_coda(state: _RequestState, work: _SpanProgress) -> bool:
        return (
            work.prefill
            and not work.coda_tail
            and state.num_in_flight_spans == 0
            and len(state.spans) == 1
            and work.token_start == state.request.num_computed_tokens
            and work.token_start + work.token_count <= state.request.num_prompt_tokens
            and work.completed_depth + 1 == work.depth_limit
        )

    def _split_prefill_coda(
        self, state: _RequestState, work: _SpanProgress, count: int
    ) -> LoopSpan:
        tail = replace(
            work,
            token_start=work.token_start + count,
            token_count=work.token_count - count,
            awaiting_commit_at=work.token_start,
            coda_tail=True,
            ready_since_dispatch=None,
        )
        state.spans[tail.token_start] = tail
        self._num_active_prefill_spans += 1
        work.token_count = count
        work.produces_token = False
        return replace(
            self._make_span(state.request, work, LoopOp.CODA),
            coda_remainder=tail.token_count,
        )

    def _get_lookahead_draft_token(self, state: _RequestState) -> int | None:
        request = state.request
        first = next(iter(state.spans.values()))
        if (
            first.prefill
            or first.tentative
            or request.num_output_tokens + 1 >= request.max_tokens
            or first.token_start + first.token_count >= self.max_model_len
        ):
            return None
        return first.draft_token

    def _get_pending_span_for_lookahead(self, state: _RequestState) -> _SpanProgress | None:
        return None

    def _plan_entry_span(
        self, state: _RequestState, budget: int, start: int, pending: _SpanProgress | None
    ) -> _SpanProgress | None:
        """Describe the entry without taking KV or advancing the request."""
        request = state.request
        input_token = (
            self._get_lookahead_draft_token(state)
            if self.decode_pipeline and start >= request.num_tokens and len(state.spans) == 1
            else None
        )
        produces_token = input_token is not None or (pending is not None and pending.produces_token)
        count = 1 if produces_token else min(budget, request.num_tokens - start)
        if start < request.num_prompt_tokens:
            count = min(count, self.prefill_chunk_size)
        prefill = (
            start < request.num_prompt_tokens and not state.remote_decode
        ) or request.status != RequestStatus.RUNNING
        # A remote prefill has already populated the full prompt KV.  Its
        # first local span is the decode step that samples the first output.
        if state.remote_decode and not prefill and request.num_output_tokens < request.max_tokens:
            produces_token = True
            count = 1
        if state.remote_decode and not prefill and start >= request.num_tokens:
            count = 1
        if count < 1:
            return None
        depth_limit, adaptive = (
            (self.layout.num_loops, False) if prefill else self._decode_limits(request)
        )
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
            awaiting_commit_at=pending.token_start if pending is not None else None,
            chunk_id=state.next_chunk_id,
            speculative_block=block,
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
        kv = self._kv_cache_manager
        hit_blocks, hit_count = kv.empty_kv_cache_blocks, 0
        pending = None
        if state.spans:
            last = next(reversed(state.spans.values()))
            start = last.token_start + last.token_count
            if last.next_op is None:
                pending = self._get_pending_span_for_lookahead(state)
        elif request.status != RequestStatus.RUNNING and start == 0:
            hit_blocks, hit_count, _ = kv.get_computed_blocks(request)
        start += hit_count
        work = self._plan_entry_span(state, budget, start, pending)
        if work is None:
            return None
        block, count = work.speculative_block, work.token_count
        reserve = start + (block.token_count if block is not None else count)
        reserve -= request.num_computed_tokens + hit_count
        if (
            not hit_count
            and hit_blocks is kv.empty_kv_cache_blocks
            and isinstance(kv, LoopKVCacheManager)
            and kv.can_reuse_slots(request, reserve)
        ):
            blocks: KVCacheBlocks | None = kv.empty_kv_cache_blocks
        else:
            blocks = reserve_slots(
                kv,
                request,
                reserve,
                hit_blocks,
                hit_count,
                full_sequence_must_fit=(
                    self._reserve_full_input and request.status != RequestStatus.RUNNING
                ),
            )
        if blocks is None and block is not None:
            # Speculative positions are optional. Keep decode moving under KV pressure.
            reserve -= block.token_count - count
            work.speculative_block = None
            blocks = reserve_slots(kv, request, reserve, hit_blocks, hit_count)
        if (
            blocks is None
            and allow_preemption
            and pending is None
            and request.status == RequestStatus.RUNNING
            and self._try_preempt_for_kv(state, {span.request_id for _, span in selected})
        ):
            blocks = reserve_slots(kv, request, reserve, hit_blocks, hit_count)
        if blocks is None:
            return None

        commit_reservation(kv, state, work, blocks, hit_count)
        self._num_active_prefill_spans += work.prefill
        return work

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

    def _try_preempt_for_kv(self, waiting: _RequestState, selected_ids: set[str]) -> bool:
        for victim in reversed(self._request_states.values()):
            request = victim.request
            if (
                victim is waiting
                or request.status != RequestStatus.RUNNING
                or victim.num_in_flight_spans
                or request.request_id in selected_ids
                or not self._can_replay(request)
            ):
                continue
            self._preempt_request(victim)
            return True
        return False

    def _can_replay(self, request: LoopRequest) -> bool:
        # Recomputed generated positions must use the same full-depth KV.
        return not request.num_output_tokens or self._can_replay_at_full_depth(request)

    def _can_replay_at_full_depth(self, request: LoopRequest) -> bool:
        depth_limit, adaptive = self._decode_limits(request)
        return depth_limit == self.layout.num_loops and not adaptive

    def _decode_limits(self, request: LoopRequest) -> tuple[int, bool]:
        params = request.loop_params
        depth_limit = params.target_loops or params.max_loops or self.layout.num_loops
        adaptive = params.exit_threshold is not None and params.exit_threshold < 1.0
        return depth_limit, adaptive

    def _preempt_request(self, state: _RequestState) -> None:
        request = state.request
        self._kv_cache_manager.free(request)
        self._req_ids_to_remove_from_worker.add(request.request_id)
        self._num_active_prefill_spans -= sum(work.prefill for work in state.spans.values())
        reset_preempted_request(state)
        if self.collect_stats:
            self._num_preempted_reqs += 1
            request.record_event(EngineCoreEventType.PREEMPTED)

    def _update_span_after_schedule(
        self, state: _RequestState, work: _SpanProgress, op: LoopOp, span: LoopSpan
    ) -> bool:
        """Update a scheduled span and report whether its loop state advanced."""
        work.next_op = None
        return False

    def _advance_span_progress(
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
                if work.speculative_block is not None and span.depth == 0:
                    # L1 for the bonus position is enqueued. The target now
                    # consumes the L1 states for every position in the block.
                    del state.spans[work.token_start]
                    work.token_start = work.speculative_block.token_start
                    work.token_count = work.speculative_block.token_count
                    state.spans[work.token_start] = work
                work.next_depth += 1
                work.next_op = LoopOp.CORE
        elif span.draft_coda:
            work.draft_coda = False
            if work.speculative_block is not None:
                del state.spans[work.token_start]
                work.token_start += 1
                work.next_depth = 0
                work.completed_depth = -1
                work.next_op = LoopOp.PRELUDE
                state.spans[work.token_start] = work
            else:
                work.next_depth = 1
                work.next_op = LoopOp.CORE

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        connector_output = getattr(model_runner_output, "kv_connector_output", None)
        if self.connector is not None and connector_output is not None:
            self.connector.update_connector_output(connector_output)
            for request_id in connector_output.finished_recving or ():
                state = self._request_states.get(request_id)
                if state is None or state.request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                    continue
                request = state.request
                if state.remote_num_tokens is None:
                    raise RuntimeError(f"missing remote token count for {request_id}")
                request.num_computed_tokens = state.remote_num_tokens
                request.status = RequestStatus.RUNNING
                state.remote_num_tokens = None
                # The initial remote admission registers the request with the
                # worker at computed-token position zero.  Publish the
                # completed remote prefix on the first post-receive dispatch
                # so the worker prepares a decode row instead of a prefill.
                state.new_block_ids = self._kv_cache_manager.get_blocks(request_id).get_block_ids(
                    allow_none=True
                )
                state.ready_since_dispatch = self._num_dispatches
            for request_id in connector_output.finished_sending or ():
                self._finish_deferred_connector_free(request_id)
        submissions = self._submissions_by_output_id.pop(id(scheduler_output), ())
        grouped, self._rejected_outputs_by_client = (
            self._rejected_outputs_by_client,
            defaultdict(list),
        )
        finished_recving = connector_output.finished_recving if connector_output is not None else ()
        for request_id in finished_recving or ():
            state = self._request_states.get(request_id)
            if state is None or not state.request.is_finished():
                continue
            first_token = self._remote_first_tokens.pop(request_id, None)
            if first_token is None:
                continue
            request = state.request
            grouped[request.client_index].append(
                EngineCoreOutput(
                    request.request_id,
                    [first_token],
                    finish_reason=request.get_finished_reason(),
                    stop_reason=request.stop_reason,
                    events=request.take_events(),
                    prefill_stats=request.take_prefill_stats(),
                )
            )
            self._release_finished_request(state, was_admitted=True)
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
        # EngineCore returns the plan issued by this scheduler.
        op = scheduler_output.op  # type: ignore[attr-defined]
        for index, submission in enumerate(submissions):
            state, work, span = submission.state, submission.work, submission.span
            request = state.request
            if self._request_states.get(span.request_id) is not state:
                continue
            state.num_in_flight_spans -= 1
            if request.is_finished():
                if span.sample:
                    self._resolve_output_placeholder(request)
                self._release_finished_request(state, was_admitted=True)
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
            if not submission.advanced_after_schedule:
                self._advance_span_progress(state, work, op, span, exited)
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
                cache_end = request.num_computed_tokens
                if not self._publish_generated_prefix:
                    cache_end = min(span.token_end, request.num_prompt_tokens)
                self._kv_cache_manager.cache_blocks(request, cache_end)
                self._num_active_prefill_spans -= 1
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
            if (
                self._kv_cache_manager.enable_caching
                and self._publish_generated_prefix
                and not work.prefill
                and not state.has_shallow_decode
            ):
                if work.completed_depth + 1 < self.layout.num_loops:
                    # Later full-depth tokens still depend on the shallow history.
                    state.has_shallow_decode = True
                else:
                    # The last sampled token has no KV, and a stop may trim verification.
                    cache_end = min(request.num_computed_tokens, request.num_tokens - 1)
                    cacheable = self._kv_cache_manager.coordinator.get_num_cacheable_tokens
                    hash_block_size = self._kv_cache_manager.block_pool.hash_block_size
                    # A single-group coordinator returns the position unaligned,
                    # so publish only once a new hash block is finalized.
                    start_block = cacheable(span.token_start) // hash_block_size
                    if cacheable(cache_end) // hash_block_size > start_block:
                        self._kv_cache_manager.cache_blocks(request, cache_end)
            lookahead = state.spans.get(span.token_end)
            if (
                lookahead is not None
                and lookahead.awaiting_commit_at == span.token_start
                and not request.is_finished()
            ):
                lookahead.awaiting_commit_at = None
            self._release_finished_request(state, was_admitted=True)

        cow_retained = self._cow_retained_by_output_id.pop(id(scheduler_output), None)
        if cow_retained:
            self._kv_cache_manager.block_pool.free_blocks(cow_retained)

        clients = grouped.keys() | self._finished_req_ids_by_client.keys()
        results = {
            client: EngineCoreOutputs(
                outputs=grouped.get(client, []),
                finished_requests=self._finished_req_ids_by_client.get(client),
            )
            for client in clients
        }
        self._finished_req_ids_by_client.clear()
        if (stats := self.make_stats()) is not None:
            # Report stats through one front-end, even when no request has output.
            if (first := next(iter(results.values()), None)) is None:
                results[0] = first = EngineCoreOutputs()
            stats.iteration_records = model_runner_output.iteration_records
            first.scheduler_stats = stats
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
        first_token = self._remote_first_tokens.pop(request.request_id, None)
        if first_token is not None:
            accepted.append(first_token)
        self._resolve_output_placeholder(request)
        for token in tokens:
            request.append_output_token_ids(token)
            accepted.append(token)
            if check_stop(request, self.max_model_len):
                break
        prefill_stats = request.take_prefill_stats()
        if prefill_stats is not None and self._kv_cache_manager.enable_caching:
            prefill_stats.finalize(self._kv_cache_manager.estimate_cached_tokens(request))
        grouped[request.client_index].append(
            EngineCoreOutput(
                request.request_id,
                accepted,
                new_logprobs=(
                    logprobs.slice_request(0, len(accepted)) if logprobs is not None else None
                ),
                finish_reason=request.get_finished_reason(),
                stop_reason=request.stop_reason,
                events=request.take_events(),
                prefill_stats=prefill_stats,
            )
        )

    def _resolve_output_placeholder(self, request: LoopRequest) -> None:
        pass

    def _release_finished_request(self, state: _RequestState, *, was_admitted: bool) -> None:
        request = state.request
        if not request.is_finished() or state.num_in_flight_spans:
            return
        if request.request_id in self._deferred_connector_frees:
            return
        if self.connector is not None:
            delay_free, _ = self.connector.request_finished(
                request, self._kv_cache_manager.get_block_ids(request.request_id)[0]
            )
            if delay_free:
                self._deferred_connector_frees[request.request_id] = (state, was_admitted)
                if was_admitted:
                    self._req_ids_to_remove_from_worker.add(request.request_id)
                return
        self._free_finished_request_state(state, was_admitted=was_admitted)

    def _finish_deferred_connector_free(self, request_id: str) -> None:
        deferred = self._deferred_connector_frees.pop(request_id, None)
        if deferred is not None:
            state, _ = deferred
            self._free_finished_request_state(state, was_admitted=False)

    def _free_finished_request_state(self, state: _RequestState, *, was_admitted: bool) -> None:
        request = state.request
        self._kv_cache_manager.free(request)
        self._request_states.pop(request.request_id)
        if state.spans:
            self._num_active_prefill_spans -= sum(work.prefill for work in state.spans.values())
        if was_admitted:
            self._req_ids_to_remove_from_worker.add(request.request_id)
        if self._include_finished_set:
            self._finished_req_ids_by_client[request.client_index].add(request.request_id)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        if request_ids is None:
            request_ids = tuple(self._request_states)
        elif isinstance(request_ids, str):
            request_ids = (request_ids,)
        finished: list[Request] = []
        for request_id in request_ids:
            state = self._request_states.get(request_id)
            if state is not None and not state.request.is_finished():
                was_admitted = state.request.status == RequestStatus.RUNNING
                state.request.status = finished_status
                finished.append(state.request)
                self._release_finished_request(state, was_admitted=was_admitted)
        return finished

    def has_request(self, request_id: str) -> bool:
        return request_id in self._request_states

    def get_num_unfinished_requests(self) -> int:
        return sum(not state.request.is_finished() for state in self._request_states.values())

    def has_finished_requests(self) -> bool:
        return bool(self._req_ids_to_remove_from_worker or self._rejected_outputs_by_client)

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
                for state in self._request_states.values()
                if state.request.status == RequestStatus.RUNNING
            ]
            if self._submissions_by_output_id or any(
                not self._can_replay(state.request) for state in running
            ):
                return False
            for state in running:
                self._preempt_request(state)
        return self._kv_cache_manager.reset_prefix_cache()

    def reset_encoder_cache(self) -> None:
        pass

    def get_request_counts(self) -> tuple[int, int]:
        running = waiting = 0
        for state in self._request_states.values():
            request = state.request
            if request.status == RequestStatus.RUNNING:
                running += 1
            elif not request.is_finished():
                waiting += 1
        return running, waiting

    def get_kv_cache_usage(self) -> float:
        return self._kv_cache_manager.usage

    def make_stats(self) -> SchedulerStats | None:
        if not self.collect_stats:
            return None
        prefix_cache_stats = self._kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        running, waiting = self.get_request_counts()
        num_preempted_reqs, self._num_preempted_reqs = self._num_preempted_reqs, 0
        return SchedulerStats(
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            num_preempted_reqs=num_preempted_reqs,
            kv_cache_usage=self._kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
        )

    def get_grammar_bitmask(self, scheduler_output: SchedulerOutput) -> None:
        return None

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        pass

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        pass

    def shutdown(self) -> None:
        for state in self._request_states.values():
            self._kv_cache_manager.free(state.request)
        for blocks in self._cow_retained_by_output_id.values():
            self._kv_cache_manager.block_pool.free_blocks(blocks)
        self._cow_retained_by_output_id.clear()
        self._request_states.clear()
        self._num_active_prefill_spans = 0
        self._submissions_by_output_id.clear()
