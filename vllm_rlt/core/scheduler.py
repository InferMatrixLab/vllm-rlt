"""Schedule one loop operation using vLLM's request and KV interfaces."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import vllm.v1.core.kv_cache_utils as _kv_cache_utils
import vllm.v1.core.sched.output as _sched_output
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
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
    block_speculation_plugins,
    coalesce_adaptive_batches,
    supports_block_speculation,
    supports_packed_cross_depth_decode,
    supports_prefill_wavefront,
)
from vllm_rlt.core.batch_builder import BatchCandidate, LoopBatchBuilder, select_fast_path_op
from vllm_rlt.core.encoder import LoopEncoder
from vllm_rlt.core.kv_reservation import (
    EntryCheckpoint,
    LoopKVCacheManager,
    append_new_block_ids,
    blocks_for_full_request,
    commit_reservation,
    discard_failed_entry,
    reserve_slots,
    reset_preempted_request,
)
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopEngineCoreOutput, LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.core.ready_queue import ReadyQueueView, ReadyWork
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduling_policy import ScheduleOp, policy_order
from vllm_rlt.core.state import (
    ScheduledSpans,
    _RequestState,
    _SpanProgress,
    _SpeculativeBlock,
    _Submission,
)
from vllm_rlt.parallel import DPStageCoordinator, validate_parallel_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.multimodal import MultiModalRegistry
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

logger = init_logger("vllm.rlt.loop_scheduler")
_IterationDetails = getattr(_sched_output, "IterationDetails", None)
_is_mamba_group = getattr(_kv_cache_utils, "is_mamba_group", None)
_SCHEDULER_STATS_PARAMS = inspect.signature(SchedulerStats.__init__).parameters
_ENGINE_CORE_OUTPUT_PARAMS = inspect.signature(EngineCoreOutput.__init__).parameters
_ENGINE_CORE_OUTPUT_HAS_PREFILL_STATS = "prefill_stats" in _ENGINE_CORE_OUTPUT_PARAMS or any(
    p.kind == inspect.Parameter.VAR_KEYWORD for p in _ENGINE_CORE_OUTPUT_PARAMS.values()
)
_PACKED_ENGINE_LOGPROBS = "packed_logprobs" in EngineCoreOutputs.__struct_fields__


def _pack_logprobs(rows: dict[int, LogprobsLists], output_count: int) -> LogprobsLists:
    width = max(row.logprobs.shape[1] for row in rows.values())
    starts = []
    count = 0
    for index in range(output_count):
        starts.append(count)
        if (row := rows.get(index)) is not None:
            count += len(row.logprobs)
    sample = next(iter(rows.values()))
    token_ids = np.zeros((count, width), dtype=sample.logprob_token_ids.dtype)
    values = np.full((count, width), -np.inf, dtype=sample.logprobs.dtype)
    ranks = np.empty(count, dtype=sample.sampled_token_ranks.dtype)
    for index, row in rows.items():
        start = starts[index]
        end = start + len(row.logprobs)
        row_width = row.logprobs.shape[1]
        token_ids[start:end, :row_width] = row.logprob_token_ids
        values[start:end, :row_width] = row.logprobs
        ranks[start:end] = row.sampled_token_ranks
    return LogprobsLists(token_ids, values, ranks, starts)


def _get_num_cacheable_tokens(coordinator: Any, num_computed_tokens: int) -> int:
    try:
        return int(coordinator.get_num_cacheable_tokens(num_computed_tokens))
    except TypeError:
        # vLLM 0.34 requires (num_computed_tokens, kv_cache_group_id).
        managers = getattr(coordinator, "single_type_managers", ())
        group_ids = [
            idx for idx, mgr in enumerate(managers) if getattr(mgr, "enable_caching", True)
        ]
        if not group_ids:
            return int(coordinator.get_num_cacheable_tokens(num_computed_tokens, 0))
        return min(
            int(coordinator.get_num_cacheable_tokens(num_computed_tokens, idx)) for idx in group_ids
        )


_Selection = tuple[ScheduledSpans, LoopOp | None, set[str]]


@dataclass(frozen=True, slots=True)
class _DPStagePlan:
    preferred_op: LoopOp | None
    preferred_weight: int
    aged_op: LoopOp | None
    aged_weight: int
    eligible: list[ReadyWork]
    fast_op: ScheduleOp | None = None
    builder: LoopBatchBuilder | None = None
    schedule_op: ScheduleOp | None = None
    candidate: BatchCandidate | None = None


class LoopScheduler(SchedulerInterface):
    """Coordinate loop dispatch and apply completions in submission order."""

    connector: KVConnectorBase_V1 | None = None
    ec_connector = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
        *,
        log_stats: bool | None = None,
    ) -> None:
        config = vllm_config.scheduler_config
        model_config = vllm_config.model_config
        assert model_config is not None
        self.layout = LoopLayout.from_model_config(model_config)
        self._encoder = None
        if self.layout.supports_multimodal and model_config.supports_multimodal_inputs:
            if config.disable_chunked_mm_input or vllm_config.ec_transfer_config is not None:
                raise ValueError("RLT multimodal input requires chunked media and a local cache")
            budget = MultiModalBudget(vllm_config, mm_registry)
            self._encoder = LoopEncoder(budget.encoder_cache_size, budget.encoder_compute_budget)
        self.max_model_len = model_config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_active_seqs = getattr(config, "max_num_active_seqs", None) or self.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self._block_size = max(int(block_size), 1)
        self.max_num_scheduled_tokens = min(
            getattr(config, "max_num_scheduled_tokens", None) or self.max_num_batched_tokens,
            self.max_num_batched_tokens,
        )
        self._reserve_full_input = self.layout.full_input_admission and getattr(
            config, "scheduler_reserve_full_isl", False
        )
        self.options = options = LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], vllm_config.additional_config)
        )
        self._coalesce_adaptive_batches = coalesce_adaptive_batches(vllm_config, kv_cache_config)
        self._packed_cross_depth_decode = (
            options.cross_depth_decode
            and supports_packed_cross_depth_decode(vllm_config, kv_cache_config)
        )
        self._schedule_ops = policy_order(options, self.layout)
        self._num_dispatches = 0
        self._last_selected_op: ScheduleOp | None = None
        threshold = getattr(config, "long_prefill_token_threshold", 0)
        chunked_prefill = getattr(config, "enable_chunked_prefill", True)
        if not chunked_prefill:
            threshold = 0
        self._prefill_threshold = min(
            self.max_num_scheduled_tokens, threshold or self.max_num_scheduled_tokens
        )
        managers = (
            getattr(group, "manager_config", None) for group in kv_cache_config.kv_cache_groups
        )
        params = (getattr(manager, "params", None) for manager in managers)
        self._prefill_chunk_alignment = max(
            (getattr(param, "prefill_chunk_alignment", 1) for param in params), default=1
        )
        if self._prefill_chunk_alignment > 1:
            # An aligned chunk must never leave a one-token prefill tail.
            minimum = min(self.max_model_len, self._prefill_chunk_alignment + 1)
            if self.max_num_scheduled_tokens < minimum:
                raise ValueError(
                    f"Aligned GDN prefill requires a token budget of at least {minimum}"
                )
            self._prefill_threshold = max(self._prefill_threshold, minimum)
        self.prefill_chunk_size = self._prefill_threshold
        self._adaptive_prefill = chunked_prefill and getattr(
            config, "long_prefill_token_threshold_adaptive", False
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
        self.piggyback_draft_coda = options.piggyback_draft_coda
        self._cached_num_running: int | None = None
        self.block_speculation = options.block_speculation
        self.trace_steps = options.trace_steps
        self.decode_pipeline = options.decode_pipeline
        self.async_prefill_lookahead = options.async_prefill_lookahead
        ordinary_tokens = not (self.self_speculation or self.decode_pipeline)
        self.split_prefill_coda = (
            options.split_prefill_coda and ordinary_tokens and self.layout.has_coda
        )
        self._lookahead_depth = (
            config.async_scheduling_depth if ordinary_tokens and config.async_scheduling else 0
        )
        self._mixed_prefill_core = supports_prefill_wavefront(vllm_config, options, self.layout)
        self._cross_depth_decode = options.cross_depth_decode and self._mixed_prefill_core
        self._unified_coda = options.unified_coda and self.layout.has_coda
        if self.decode_pipeline and (
            not self.self_speculation
            or self.block_speculation
            or not config.async_scheduling
            or getattr(model_config.hf_text_config, "loop_share_cache", False)
        ):
            raise ValueError(
                "Decode pipelining requires async single-draft speculation and per-pass KV"
            )
        if self.self_speculation and (
            not self.layout.self_speculation
            or (self.speculative_tokens == 1 and not self.layout.has_coda)
        ):
            raise ValueError("This model does not support RLT self-speculation.")
        if model_config.return_sampling_mask:
            raise ValueError("rlt scheduler does not yet support --return-sampling-mask")
        if self.block_speculation:
            draft_stages = int(self.layout.has_prelude) + 1 + int(self.layout.has_coda)
            self._decode_aging_steps = (
                options.scheduler_aging_steps
                + draft_stages * (self.speculative_tokens - 1)
                + (self.layout.num_loops - 1)
            )
            if (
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
                raise ValueError(
                    "rlt block speculation requires single-GPU execution with per-pass KV"
                )
            if plugins := block_speculation_plugins():
                names = ", ".join(plugins)
                raise ValueError(
                    "rlt block speculation does not support custom logits processor plugins: "
                    f"{names}"
                )
        else:
            self._decode_aging_steps = options.scheduler_aging_steps
        self._block_verification_enabled = self.block_speculation or (
            self.layout.has_coda and supports_block_speculation(vllm_config, options)
        )
        if log_stats is not None:
            collect_stats = log_stats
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
        # Mamba publishes from its cursor on free and tracks one pending range per request.
        self._publish_generated_prefix = not (
            _is_mamba_group is not None
            and any(_is_mamba_group(group) for group in kv_cache_config.kv_cache_groups)
        )
        self._request_states: dict[str, _RequestState] = {}
        # Count queued and in-flight prefill spans until commit, rollback or release.
        self._num_active_prefill_spans = 0
        self._submissions_by_output_id: dict[int, tuple[_Submission, ...]] = {}
        self._cow_retained_by_output_id: dict[int, list[KVCacheBlock]] = {}
        self._req_ids_to_remove_from_worker: set[str] = set()
        self._discarded_states: dict[str, tuple[int, ...]] = {}
        self._finished_req_ids_by_client: dict[int, set[str]] = defaultdict(set)
        self._rejected_outputs_by_client: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        self._include_finished_set = include_finished_set
        self._pause_state = PauseState.UNPAUSED
        parallel = vllm_config.parallel_config
        validate_parallel_config(parallel, self.layout)
        if parallel.data_parallel_size > 1:
            self._dp_coordinator: DPStageCoordinator | None = DPStageCoordinator(
                parallel.data_parallel_rank, parallel.data_parallel_size
            )
        else:
            self._dp_coordinator = None

    @property
    def dp_coordinator(self) -> DPStageCoordinator | None:
        return self._dp_coordinator

    @property
    def last_selected_op(self) -> ScheduleOp | None:
        return self._last_selected_op

    def aging_cutoffs(self) -> tuple[int, int]:
        """Return (prefill_cutoff, decode_cutoff) dispatch thresholds for aging."""
        return (
            self._num_dispatches - self.options.scheduler_aging_steps,
            self._num_dispatches - self._decode_aging_steps,
        )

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
            or (request.mm_features and self._encoder is None)
            or request.prompt_embeds is not None
        ):
            raise VLLMValidationError("rlt requires token IDs and a supported generation input")
        if request.mm_features:
            assert self._encoder is not None
            self._encoder.validate(request, self._prefill_chunk_alignment)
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

    def _iter_schedule_ops(
        self,
        get_builder: Callable[[], LoopBatchBuilder],
        ops: tuple[ScheduleOp, ...] | None = None,
    ) -> Iterator[ScheduleOp]:
        fallback: Iterator[ScheduleOp] | None = None
        for sched_op in self._schedule_ops if ops is None else ops:
            if sched_op is ScheduleOp.CODA_SUBMIT and (
                self._block_verification_enabled or self.decode_pipeline
            ):
                fallback = iter(get_builder().fallback_order())
            yield next(fallback) if fallback is not None else sched_op

    def _plan_dp_stage(self, ready: list[ReadyWork], capacity: int) -> _DPStagePlan:
        """Select the local DP vote and retain its fast-path or builder candidate."""
        stalled = self._dp_coordinator.stalled_ops if self._dp_coordinator is not None else ()
        eligible = [item for item in ready if item.op not in stalled] if stalled else ready
        if not eligible:
            return _DPStagePlan(None, 0, None, 0, eligible)

        sole_request = len(eligible) == 1 and len(self._request_states) == 1
        fast_op = select_fast_path_op(self, eligible, sole_request=sole_request)
        if fast_op is not None:
            # select_fast_path_op() already verifies every item is unaged.
            return _DPStagePlan(
                eligible[0].op,
                len(eligible),
                None,
                0,
                eligible,
                fast_op=fast_op,
            )

        queues = ReadyQueueView(self, eligible)
        aged_op, aged_weight = queues.aged_vote()
        builder = LoopBatchBuilder(self, queues, capacity)
        for sched_op in self._iter_schedule_ops(lambda: builder):
            candidate = next(builder.candidates(sched_op), None)
            if candidate is not None and candidate.batch_work:
                return _DPStagePlan(
                    candidate.batch_work[0].op,
                    len(candidate.batch_work),
                    aged_op,
                    aged_weight,
                    eligible,
                    builder=builder,
                    schedule_op=sched_op,
                    candidate=candidate,
                )
        return _DPStagePlan(
            eligible[0].op,
            len(eligible),
            aged_op,
            aged_weight,
            eligible,
            builder=builder,
        )

    def _dp_stage_proposal(
        self, ready: list[ReadyWork], capacity: int
    ) -> tuple[LoopOp | None, int, LoopOp | None, int]:
        """Compute `(preferred_op, preferred_weight, aged_op, aged_weight)` read-only."""
        plan = self._plan_dp_stage(ready, capacity)
        return plan.preferred_op, plan.preferred_weight, plan.aged_op, plan.aged_weight

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._kv_cache_manager.new_step_starts()
        running, waiting = self.get_request_counts()
        self._cached_num_running = running
        try:
            # Freeze the limit for selection, reservation retries and pipelined chunks.
            if self._adaptive_prefill:
                self.prefill_chunk_size = self._prefill_limit(running + waiting)
            capacity = self._prefill_capacity()
            ready = self._collect_ready_work(throttle_prefills, capacity)
            if self._dp_coordinator is not None:
                self._dp_coordinator.clear_negotiated_empty()
                if not ready:
                    # Do not enter DP stage negotiation when this rank has no runnable
                    # work: if the DP wave is active, DPEngineCoreProc calls
                    # execute_dummy_batch() next; if idle (e.g. only freeing finished
                    # requests), peers may be asleep in _process_input_queue().
                    self._dp_coordinator.clear_stalled_ops()
                    return self._finalize_schedule_output([], None, set())
                plan = self._plan_dp_stage(ready, capacity)
                chosen_op = self._dp_coordinator.negotiate_op(
                    plan.preferred_op,
                    plan.preferred_weight,
                    aged_op=plan.aged_op,
                    aged_weight=plan.aged_weight,
                )
                if chosen_op is None:
                    self._dp_coordinator.clear_stalled_ops()
                    self._dp_coordinator.set_negotiated_empty()
                    return self._finalize_schedule_output([], None, set())
                stalled = self._dp_coordinator.stalled_ops
                allow_prefill = not (
                    chosen_op is LoopOp.PRELUDE
                    and plan.aged_op is not LoopOp.PRELUDE
                    and plan.preferred_op is not LoopOp.PRELUDE
                    and any(item.op is LoopOp.CORE and item.depth == 0 for item in ready)
                )
                reuse_plan = (
                    chosen_op is plan.preferred_op and chosen_op not in stalled and allow_prefill
                )
                if reuse_plan:
                    selection_ready = plan.eligible
                    has_chosen_work = True
                else:
                    filtered = [
                        item
                        for item in ready
                        if item.op is chosen_op and (allow_prefill or not item.prefill)
                    ]
                    has_chosen_work = bool(filtered)
                    # Preserve non-stalled peer stages when reselecting CORE so stage-aware
                    # merge policies (e.g. CORE_FOR_CODA_MERGE) match `_plan_dp_stage()`.
                    selection_ready = (
                        [item for item in ready if item.op is chosen_op or item.op not in stalled]
                        if chosen_op is LoopOp.CORE and filtered
                        else filtered
                    )
                if has_chosen_work:
                    selected, selected_op, admitted_ids = self._select_and_reserve_batch(
                        selection_ready,
                        capacity,
                        throttle_prefills,
                        allowed_op=chosen_op,
                        allow_prefill=allow_prefill,
                        dp_plan=plan if reuse_plan else None,
                    )
                else:
                    selected, selected_op, admitted_ids = [], None, set()
                if not selected:
                    if has_chosen_work:
                        # Suppress both aged and preferred votes for an op that
                        # failed local reservation (e.g. tight KV) so runnable
                        # CORE/CODA work can drain without livelocking on PRELUDE.
                        self._dp_coordinator.mark_stalled_op(chosen_op)
                    self._dp_coordinator.set_pending_dummy_op(chosen_op)
                elif selected_op is not chosen_op:
                    raise RuntimeError(
                        f"DP stage lockstep violation: agreed {chosen_op!r}, got {selected_op!r}"
                    )
                else:
                    self._dp_coordinator.clear_stalled_ops()
                return self._finalize_schedule_output(selected, selected_op, admitted_ids)
            selected, selected_op, admitted_ids = self._select_and_reserve_batch(
                ready, capacity, throttle_prefills
            )
            return self._finalize_schedule_output(selected, selected_op, admitted_ids)
        finally:
            self._cached_num_running = None

    def _prefill_hits(self, request: LoopRequest) -> tuple[int, int]:
        """Local and external tokens at first admission, before the first span runs."""
        return request.num_computed_tokens, 0

    def _finalize_schedule_output(
        self,
        selected: ScheduledSpans,
        selected_op: LoopOp | None,
        admitted_ids: set[str],
    ) -> LoopSchedulerOutput:
        output = LoopSchedulerOutput.make_empty()
        output.op = selected_op
        output.finished_req_ids, self._req_ids_to_remove_from_worker = (
            self._req_ids_to_remove_from_worker,
            set(),
        )
        output.discarded_states, self._discarded_states = self._discarded_states, {}
        if self._encoder is not None:
            if selected_op is LoopOp.PRELUDE:
                output.scheduled_encoder_inputs = self._encoder.commit(selected)
            output.free_encoder_mm_hashes = self._encoder.cache.get_freed_mm_hashes()
        cached = output.scheduled_cached_reqs
        context_requests = 0
        context_tokens = 0
        submissions = []
        spans = []
        counts = output.num_scheduled_tokens
        allow_optimistic_adaptive = (
            self._optimistic_adaptive_enabled
            and selected_op is LoopOp.CORE
            and not any(span.prefill for _, span in selected)
            and all(span.token_count == 1 for _, span in selected)
            and len({span.request_id for _, span in selected}) == len(selected)
        )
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
                    hit, external = self._prefill_hits(request)
                    if hasattr(self._kv_cache_manager, "record_prefix_cache_stats"):
                        self._kv_cache_manager.record_prefix_cache_stats(request, hit)
                    req_prefill_stats = getattr(request, "prefill_stats", None)
                    if req_prefill_stats is not None and request.num_preemptions == 0:
                        req_prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=hit,
                            num_external_cached_tokens=external,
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
                state,
                work,
                selected_op,
                span,
                allow_optimistic_adaptive=allow_optimistic_adaptive,
            )
            spans.append(span)
            submissions.append(_Submission(state, work, span, advanced_after_schedule))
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
        if _IterationDetails is not None:
            setattr(
                output,
                "iteration_details",
                _IterationDetails(
                    num_prefill_requests=context_requests,
                    num_prefill_tokens=context_tokens,
                    num_decode_requests=len(selected) - context_requests,
                    num_decode_tokens=output.total_num_scheduled_tokens - context_tokens,
                ),
            )
        return output

    def _select_and_reserve_batch(
        self,
        ready: list[ReadyWork],
        capacity: int,
        throttle_prefills: bool,
        *,
        allowed_op: LoopOp | None = None,
        allow_prefill: bool = True,
        dp_plan: _DPStagePlan | None = None,
    ) -> _Selection:
        self._last_selected_op = None
        if not ready:
            return [], None, set()
        if (
            self.piggyback_draft_coda
            and all(item.op is LoopOp.PRELUDE and not item.prefill for item in ready)
            and self._has_inflight_verify_coda()
        ):
            return [], None, set()
        failed: dict[str, ReadyWork] = {}
        ops = self._schedule_ops
        if dp_plan is not None:
            fast_op = dp_plan.fast_op
        else:
            sole_request = len(ready) == 1 and len(self._request_states) == 1
            fast_op = select_fast_path_op(self, ready, sole_request=sole_request)
        if fast_op is not None and (allowed_op is None or ready[0].op is allowed_op):
            if len(ready) > 1:
                ready.sort(key=ReadyWork.request_sort_key)
            first = ready[0]
            stage = first.op
            if stage is not LoopOp.PRELUDE:
                self._last_selected_op = fast_op
                return self._make_reserved_spans(ready), stage, set()
            if first.prefill:
                state = first.state
                admitting = state.request.status != RequestStatus.RUNNING
                work = self._reserve_span(state, first.token_count, [], allow_preemption=False)
                if work is None:
                    discard_failed_entry(self._kv_cache_manager, state)
                    # The sole failed entry was the last ordinary policy option.
                    return self._retry_blocked_entries((first,))
                admitted_ids = {first.request_id} if admitting else set()
                self._last_selected_op = fast_op
                return [(state, self._make_span(state.request, work, stage))], stage, admitted_ids
            selected = self._reserve_decode_preludes(ready, failed)
            if selected:
                self._last_selected_op = fast_op
                return selected, stage, set()
            # Match the failed PRELUDE_SUBMIT retry, including reconsidering
            # waiting entries and reclaiming pages after all ordinary choices.
            ready = self._collect_ready_work(throttle_prefills, capacity, failed)
            if allowed_op is not None:
                ready = [
                    item
                    for item in ready
                    if item.op is allowed_op and (allow_prefill or not item.prefill)
                ]
            ops = (fast_op,)
            dp_plan = None

        skip_op: ScheduleOp | None = None
        skip_first_of: ScheduleOp | None = None
        if dp_plan is not None and dp_plan.builder is not None:
            builder = dp_plan.builder
            if dp_plan.candidate is not None and dp_plan.schedule_op is not None:
                selected, admitted_ids = self._reserve_batch(
                    builder, dp_plan.schedule_op, dp_plan.candidate, failed
                )
                if selected:
                    self._last_selected_op = dp_plan.schedule_op
                    stage = dp_plan.candidate.batch_work[0].op
                    self._attach_piggyback_draft_coda(builder.queues, selected, stage)
                    return selected, stage, admitted_ids
                if failed:
                    available = self._collect_ready_work(throttle_prefills, capacity, failed)
                    if allowed_op is not None:
                        available = [
                            item
                            for item in available
                            if item.op is allowed_op and (allow_prefill or not item.prefill)
                        ]
                    builder = LoopBatchBuilder(self, ReadyQueueView(self, available), capacity)
                    if dp_plan.schedule_op not in (
                        ScheduleOp.AGING_SUBMIT,
                        ScheduleOp.PRELUDE_SUBMIT,
                        ScheduleOp.CORE_BEST_EFFORT,
                    ):
                        skip_op = dp_plan.schedule_op
                else:
                    skip_first_of = dp_plan.schedule_op
        else:
            builder = LoopBatchBuilder(self, ReadyQueueView(self, ready), capacity)
        for op in self._iter_schedule_ops(lambda: builder, ops):
            if op is skip_op:
                continue
            while True:
                before = len(failed)
                for candidate in builder.candidates(op):
                    if op is skip_first_of:
                        skip_first_of = None
                        continue
                    if allowed_op is not None and candidate.batch_work[0].op is not allowed_op:
                        continue
                    selected, admitted_ids = self._reserve_batch(builder, op, candidate, failed)
                    if selected:
                        self._last_selected_op = op
                        stage = candidate.batch_work[0].op
                        self._attach_piggyback_draft_coda(builder.queues, selected, stage)
                        return selected, stage, admitted_ids
                    if len(failed) != before:
                        break
                if len(failed) == before:
                    break
                # A failed admission leaves an active-request slot available
                # for the next waiter, even if the first view had only one slot.
                available = self._collect_ready_work(throttle_prefills, capacity, failed)
                if allowed_op is not None:
                    available = [
                        item
                        for item in available
                        if item.op is allowed_op and (allow_prefill or not item.prefill)
                    ]
                builder = LoopBatchBuilder(self, ReadyQueueView(self, available), capacity)
                # A basic submission can still run another entry from the same
                # queue. An optimization that lost its witness yields priority.
                if op not in (
                    ScheduleOp.AGING_SUBMIT,
                    ScheduleOp.PRELUDE_SUBMIT,
                    ScheduleOp.CORE_BEST_EFFORT,
                ):
                    break

        return self._retry_blocked_entries(failed.values())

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
        minimum_chunk = (
            self._prefill_chunk_alignment + 1 if self._prefill_chunk_alignment > 1 else 1
        )
        minimum = (
            (i, minimum_chunk, False)
            for i in blocked
            if i.prefill and i.token_count > minimum_chunk
        )
        reclaim = (
            (i, i.token_count, True)
            for i in blocked
            if i.state.request.status == RequestStatus.RUNNING
            and not (i.prefill and i.state.spans)
            and self._get_pending_span_for_lookahead(i.state) is None
        )
        reserved_blocks = None
        for item, size, preempt in chain(minimum, reclaim):
            state = item.state
            admitting = state.request.status != RequestStatus.RUNNING
            if admitting and self._reserve_full_input and reserved_blocks is None:
                reserved_blocks = self._reserved_blocks_for_running_requests()
            work = self._reserve_span(
                state, size, [], allow_preemption=preempt, reserved_blocks=reserved_blocks
            )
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
        conditional = candidate.require_prefill or op in (
            ScheduleOp.SAME_DEPTH_CORE_FULL,
            ScheduleOp.CROSS_DEPTH_CORE_FULL,
            ScheduleOp.PRELUDE_FOR_CORE_REFILL,
        )
        undo = []
        mutated = False
        selected_work: list[ReadyWork] = []
        admitted_ids: set[str] = set()
        prefill_reserved = 0
        preempted = False
        # Start at the first admission. Rollback or preemption ends this admission sequence.
        reserved_blocks = None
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
            if not running and self._reserve_full_input and reserved_blocks is None:
                reserved_blocks = self._reserved_blocks_for_running_requests()
            # Priority order can interleave an existing request with new admissions.
            prior = self._remaining_kv_blocks(state) if running and reserved_blocks else 0
            work = self._reserve_span(
                state, item.token_count, [], allow_preemption=False, reserved_blocks=reserved_blocks
            )
            fcfs_entry = self._core_fcfs and not state.num_in_flight_spans
            if work is None and fcfs_entry and running and not conditional:
                protected = {entry.request_id for entry in selected_work}
                while work is None and self._try_preempt_for_kv(state, protected):
                    preempted = True
                    reserved_blocks = None
                    work = self._reserve_span(state, item.token_count, [], allow_preemption=False)

            if work is None:
                discard_failed_entry(self._kv_cache_manager, state)
                if fcfs_entry and conditional and not candidate.require_prefill:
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

            if reserved_blocks is not None:
                reserved_blocks += self._remaining_kv_blocks(state) - prior
            if checkpoint is not None:
                undo.append((checkpoint, work))
                if work.token_count != item.token_count or op is ScheduleOp.PRELUDE_FOR_CORE_REFILL:
                    mutated = True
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
        changed = mutated or len(selected_work) != len(candidate.batch_work)
        if not selected_work or (
            changed and not builder.is_candidate_valid(op, candidate, selected_work)
        ):
            for checkpoint, work in reversed(undo):
                checkpoint.rollback(self._kv_cache_manager, work)
                self._num_active_prefill_spans -= work.prefill
            if undo and self._cached_num_running is not None:
                self._refresh_num_running()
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

    def _prefill_limit(self, live: int) -> int:
        # Finished requests retain their slots until pending receipts drain, but
        # no longer compete for prompt tokens. Preempted requests still compete.
        if self._prefill_threshold == self.max_num_scheduled_tokens:
            return self._prefill_threshold
        share = self.max_num_batched_tokens // max(1, live)
        return min(
            max(self._prefill_threshold, share),
            self.max_num_scheduled_tokens,
            self.prefill_window // self.layout.num_loops,
        )

    def _entry_decode_lookahead_tokens(self, request: LoopRequest, covered_end: int) -> int:
        """Reserve a bounded decode window alongside a prefill admission."""
        # Keep small/tiny-budget schedulers on exact allocate-as-you-go behavior;
        # the extra reservation targets serving-scale token budgets.
        if self.max_num_scheduled_tokens <= 4 * self._block_size:
            return 0
        max_tokens = getattr(request, "max_tokens", 0) or 0
        end = min(request.num_prompt_tokens + max_tokens, self.max_model_len)
        remaining = max(0, end - covered_end)
        if remaining <= self._block_size:
            return 0
        return min(remaining, 2 * self._block_size)

    def _has_scheduled_other_work(self, state: _RequestState) -> bool:
        """Whether another unfinished request is already scheduled/running."""
        return any(
            other is not state
            and not other.request.is_finished()
            and (
                bool(other.spans)
                or bool(other.num_in_flight_spans)
                or other.request.status == RequestStatus.RUNNING
            )
            for other in self._request_states.values()
        )

    def _entry_kv_admission_blocked(self, request: LoopRequest) -> bool:
        """Hold cold prefill admission when the entry cannot fit with headroom."""
        try:
            free = self._kv_cache_manager.block_pool.get_num_free_blocks()
            try:
                _, hit_count, _ = self._kv_cache_manager.get_computed_blocks(request)
            except Exception:
                hit_count = 0
            uncached = max(0, request.num_prompt_tokens - hit_count)
            tail = self._entry_decode_lookahead_tokens(request, request.num_prompt_tokens)
            if tail <= 0:
                return False
            need = (uncached + tail + self._block_size - 1) // self._block_size
            watermark = 8
            return free < need + watermark
        except Exception:
            return False

    def _get_ready_entry_work(
        self, state: _RequestState, prefill_capacity: int
    ) -> ReadyWork | None:
        request = state.request
        last = next(reversed(state.spans.values())) if state.spans else None
        start = request.num_computed_tokens if last is None else last.token_start + last.token_count
        prefill = start < request.num_prompt_tokens or request.status != RequestStatus.RUNNING
        available = request.num_tokens - start
        # Readiness has already qualified a decode with a live span as a one-token lookahead.
        if not prefill and last is not None:
            available = 1
        if (
            prefill
            and last is None
            and start == 0
            and self._has_scheduled_other_work(state)
            and self._entry_kv_admission_blocked(request)
        ):
            return None
        num_tokens = min(available, self.max_num_scheduled_tokens)
        if prefill:
            num_tokens = min(num_tokens, self.prefill_chunk_size, prefill_capacity)
            num_tokens = self._clip_prefill_entry(state, num_tokens)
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

    def _holds_waiting_kv(self, request: LoopRequest) -> bool:
        """Whether a waiting request already owns KV that must drain under PAUSED_NEW."""
        return False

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
                if self._pause_state == PauseState.PAUSED_NEW and not self._holds_waiting_kv(
                    state.request
                ):
                    if update_ready_since:
                        state.ready_since_dispatch = None
                    continue
                waiting.append(state)
            elif state.num_in_flight_spans:
                # Worker slots stay occupied until the finished request's receipts drain.
                num_draining += 1

        # Candidates are collected before any KV reservation or preemption.
        if not waiting:
            return
        worker_slots = self.max_num_seqs - num_running - num_draining
        available = max(0, min(self.max_num_active_seqs - num_running, worker_slots))
        if throttle_prefills and num_running:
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
        spec_prio = (
            self._min_active_speculative_block_priority()
            if self.piggyback_draft_coda and num_running > 0
            else None
        )
        admitted = 0
        deferred: list[_RequestState] = []
        for state in waiting:
            if is_held_waiting is not None and is_held_waiting(state):
                continue
            if admitted < available:
                admitted += 1
                if spec_prio is not None and (
                    not self._priority_policy or state.request.priority >= spec_prio
                ):
                    deferred.append(state)
                else:
                    yield state
            elif update_ready_since:
                # A capacity-blocked admission is no longer ready.
                state.ready_since_dispatch = None
        if not deferred:
            return
        dispatch = self._num_dispatches
        if update_ready_since:
            for state in deferred:
                if state.ready_since_dispatch is None:
                    state.ready_since_dispatch = dispatch
        # Hold fresh arrivals across one speculative verify burst (~num_loops + 3 dispatches)
        # so they do not fragment active verification, but always release overdue waiters so
        # prolonged or staggered speculative bursts cannot starve waiting prefills.
        max_defer = max(self.options.scheduler_aging_steps, self.layout.num_loops + 4)
        for state in deferred:
            ready_since = (
                dispatch if state.ready_since_dispatch is None else state.ready_since_dispatch
            )
            if dispatch - ready_since >= max_defer:
                yield state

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

    def _can_run_ahead(
        self, state: _RequestState, previous: _SpanProgress, work: _SpanProgress
    ) -> bool:
        if previous.next_op is not None or state.num_in_flight_spans >= self._lookahead_depth:
            return False
        # A non-final prompt chunk needs no stop decision. Its terminal pass
        # is already queued before the next chunk on the worker.
        if work.prefill:
            return (
                self.async_prefill_lookahead and not previous.produces_token and not work.coda_tail
            )
        # The worker consumes the device sample in order. The host commits in order.
        return (
            work.next_op in (LoopOp.CORE, LoopOp.CODA)
            and not work.adaptive
            and work.token_count == 1
            and (previous.prefill or previous.token_count == 1)
            and previous.produces_token
            and state.request.num_output_placeholders == 1
        )

    def _ready_pipelined_spans(self, state: _RequestState) -> Iterator[_SpanProgress | None]:
        if (self._mixed_prefill_core and self._prefill_window_open(state)) or (
            self._get_pending_span_for_lookahead(state) is not None
        ):
            yield None
        previous = None
        for work in state.spans.values():
            if work.next_op is not None and (
                previous is None
                or (
                    work.awaiting_commit_at is None
                    and work.next_op is LoopOp.CORE
                    and previous.completed_depth >= work.next_depth
                )
                or self._can_run_ahead(state, previous, work)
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
            propose_draft=op is LoopOp.CORE and self._proposes_draft(request, work),
            draft_coda=work.draft_coda,
            input_token=work.input_token,
            chunk_id=work.chunk_id,
            # Sequential chunks follow the device cursor advanced by Core or Coda.
            # Interleaved prefill stages can resume behind that cursor.
            explicit_position=block is not None
            or (
                work.prefill
                and (self._mixed_prefill_core or work.awaiting_commit_at is None)
                and (
                    work.token_start != request.num_computed_tokens
                    or (self._mixed_prefill_core and work.token_count < request.num_prompt_tokens)
                )
            ),
            block_start=block.token_start if block is not None else None,
        )

    def _refresh_num_running(self) -> int:
        count = sum(
            state.request.status == RequestStatus.RUNNING for state in self._request_states.values()
        )
        self._cached_num_running = count
        return count

    def _num_running_requests(self) -> int:
        if self._cached_num_running is not None:
            return self._cached_num_running
        return sum(
            state.request.status == RequestStatus.RUNNING for state in self._request_states.values()
        )

    def _min_active_speculative_block_priority(self) -> int | None:
        return min(
            (
                state.request.priority
                for state in self._request_states.values()
                if any(span.speculative_block is not None for span in state.spans.values())
            ),
            default=None,
        )

    def _has_active_speculative_block(self) -> bool:
        return any(
            any(span.speculative_block is not None for span in state.spans.values())
            for state in self._request_states.values()
        )

    def _has_piggyback_bus(self) -> bool:
        return any(
            state.request.status == RequestStatus.RUNNING
            and self._decode_limits(state.request)[0] == 1
            for state in self._request_states.values()
        )

    def _proposes_standalone_draft(self, request: LoopRequest, work: _SpanProgress) -> bool:
        return (
            not self.piggyback_draft_coda or work.speculative_block is not None
        ) and self._proposes_draft(request, work)

    def _has_inflight_verify_coda(self) -> bool:
        return any(
            sub.span.verifies_block and sub.span.sample
            for subs in self._submissions_by_output_id.values()
            for sub in subs
        )

    def _attach_piggyback_draft_coda(
        self, queues: ReadyQueueView, selected: ScheduledSpans, stage: LoopOp
    ) -> None:
        if (
            not self.piggyback_draft_coda
            or stage is not LoopOp.CODA
            or len(queues.core_by_depth) <= 1
            or not all(
                not span.prefill and span.token_count == 1 and not span.draft_coda
                for _, span in selected
            )
            or self._num_running_requests() > self.options.piggyback_max_active_seqs
            or self._has_active_speculative_block()
        ):
            return
        cap = min(self.max_num_seqs, self.max_num_scheduled_tokens)
        if len(selected) >= cap:
            return
        candidates = [
            item
            for item in queues.core_by_depth[1].decode
            if (work := item.progress) is not None
            and work.draft_eligible
            and len(item.state.spans) == 1
            and work.token_start == item.state.request.num_computed_tokens
            and item.state.request.max_tokens - item.state.request.num_output_tokens >= 2
        ]
        if not candidates:
            return
        candidates.sort(
            key=lambda item: (
                item.priority_key,
                item.ready_since_dispatch,
                item.state.request.arrival_time,
            )
        )
        kv = self._kv_cache_manager
        for item in candidates:
            if len(selected) >= cap:
                break
            state, work = item.state, item.progress
            assert work is not None
            request = state.request
            if isinstance(kv, LoopKVCacheManager) and kv.can_reuse_slots(request, 2):
                blocks: KVCacheBlocks | None = kv.empty_kv_cache_blocks
            else:
                blocks = reserve_slots(kv, request, 2, kv.empty_kv_cache_blocks, 0)
            if blocks is None:
                continue
            append_new_block_ids(kv, state, blocks)
            work.speculative_block = _SpeculativeBlock(work.token_start, 2)
            work.draft_coda = True
            work.draft_eligible = False
            work.next_depth = 0
            work.next_op = LoopOp.CODA
            selected.append((state, self._make_span(request, work, LoopOp.CODA)))

    def _proposes_draft(self, request: LoopRequest, work: _SpanProgress) -> bool:
        if not (
            self.self_speculation
            and not work.prefill
            and work.next_depth == 0
            and not work.tentative
            and work.depth_limit > 1
        ):
            return False
        block = work.speculative_block
        if block is not None:
            return work.token_start < block.token_start + block.token_count - 1
        single_greedy = (
            self.speculative_tokens == 1
            and request.sampling_params is not None
            and request.sampling_params.temperature == 0
        )
        if not single_greedy:
            return False
        if not self.piggyback_draft_coda:
            return True
        return (
            not work.adaptive
            and work.token_count == 1
            and work.produces_token
            and self._can_sample_block(request)
            and self.max_num_scheduled_tokens >= 2
            and request.max_tokens - request.num_output_tokens >= 2
            and self.max_model_len - (work.token_start + 1) >= 2
            and 2 <= self._num_running_requests() <= self.options.piggyback_max_active_seqs
            and self._has_piggyback_bus()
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

    def _speculative_block_width(
        self, request: LoopRequest, *, start: int, depth_limit: int, adaptive: bool
    ) -> int:
        if (
            not self._block_verification_enabled
            or self.piggyback_draft_coda
            or adaptive
            or depth_limit <= 1
        ):
            return 0
        stochastic = (
            request.sampling_params is not None and request.sampling_params.temperature != 0
        )
        if not (self.speculative_tokens > 1 or stochastic) or not self._can_sample_block(request):
            return 0
        width = min(
            self.speculative_tokens + 1,
            self.max_num_scheduled_tokens,
            request.max_tokens - request.num_output_tokens,
            self.max_model_len - start - 1,
        )
        return width if width > 1 else 0

    def _is_speculative_block_work(self, item: ReadyWork) -> bool:
        if not self._block_verification_enabled or item.prefill:
            return False
        if item.progress is not None:
            return item.progress.speculative_block is not None
        if item.token_count != 1:
            return False
        request = item.state.request
        last = next(reversed(item.state.spans.values())) if item.state.spans else None
        start = request.num_computed_tokens if last is None else last.token_start + last.token_count
        depth_limit, adaptive = self._decode_limits(request)
        return (
            self._speculative_block_width(
                request, start=start, depth_limit=depth_limit, adaptive=adaptive
            )
            > 1
        )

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
        encoder_inputs: tuple[int, ...] = ()
        if start < request.num_prompt_tokens:
            count = self._prefill_entry_tokens(request, start, count)
            if request.mm_features and count and self._encoder is not None:
                end, encoder_inputs = self._encoder.plan(
                    request, start, start + count, self._request_states.values()
                )
                count = self._prefill_entry_tokens(request, start, end - start)
                if start + count < end:
                    encoder_inputs = tuple(
                        index
                        for index, _ in self._encoder.inputs_in_window(
                            request, start, start + count
                        )
                    )
        if count < 1:
            return None
        prefill = start < request.num_prompt_tokens or request.status != RequestStatus.RUNNING
        produces = produces_token or start + count == request.num_tokens
        depth_limit, adaptive = (
            (self.layout.num_loops, False) if prefill else self._decode_limits(request)
        )
        block = None
        if not prefill and produces and count == 1 and start + count == request.num_tokens:
            width = self._speculative_block_width(
                request, start=start, depth_limit=depth_limit, adaptive=adaptive
            )
            if width > 1:
                block = _SpeculativeBlock(start, width)
        return _SpanProgress(
            start,
            count,
            depth_limit,
            prefill,
            produces,
            adaptive,
            self.layout.first_op,
            input_token=input_token,
            tentative=input_token is not None,
            awaiting_commit_at=pending.token_start if pending is not None else None,
            chunk_id=state.next_chunk_id,
            speculative_block=block,
            encoder_inputs=encoder_inputs,
        )

    def _prefill_entry_tokens(self, request: LoopRequest, start: int, budget: int) -> int:
        count = min(budget, self.prefill_chunk_size, request.num_tokens - start)
        alignment = self._prefill_chunk_alignment
        if alignment == 1 or start + count == request.num_tokens:
            return count
        end = (start + count) // alignment * alignment
        if end == request.num_tokens - 1:
            end -= alignment
        return max(0, end - start)

    def _clip_prefill_entry(self, state: _RequestState, budget: int) -> int:
        if self._prefill_chunk_alignment == 1:
            return budget
        request = state.request
        if state.spans:
            last = next(reversed(state.spans.values()))
            start = last.token_start + last.token_count
        else:
            start = request.num_computed_tokens
            if not start and request.status != RequestStatus.RUNNING:
                # Reservation looks up the prefix hit and clips from its actual end.
                if self._kv_cache_manager.enable_caching:
                    return budget
        if start >= request.num_prompt_tokens:
            return budget
        return self._prefill_entry_tokens(request, start, budget)

    def _waiter_chunk(self, req: LoopRequest) -> int:
        return min(max(1, req.num_tokens - req.num_computed_tokens), self.prefill_chunk_size)

    def _reserved_blocks_for_running_requests(self) -> int:
        """Unallocated KV blocks needed by running requests for remaining tokens."""
        return sum(
            self._remaining_kv_blocks(state)
            for state in self._request_states.values()
            if state.request.status == RequestStatus.RUNNING
        )

    def _remaining_kv_blocks(self, state: _RequestState) -> int:
        allocated = state.request.num_computed_tokens
        if state.spans:
            last = next(reversed(state.spans.values()))
            allocated = max(allocated, last.token_start + last.token_count)
        return blocks_for_full_request(self._kv_cache_manager, state.request, allocated)

    def _reserve_span(
        self,
        state: _RequestState,
        budget: int,
        selected: Sequence[tuple[_RequestState, LoopSpan]],
        *,
        allow_preemption: bool = True,
        reserved_blocks: int | None = None,
    ) -> _SpanProgress | None:
        request = state.request
        start = request.num_computed_tokens
        kv = self._kv_cache_manager
        hit_blocks, hit_count = kv.empty_kv_cache_blocks, 0
        pending = None
        if state.spans:
            last = next(reversed(state.spans.values()))
            if (
                last.prefill
                and isinstance(kv, LoopKVCacheManager)
                and kv.needs_prefill_commit(last)
            ):
                return None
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
        lookahead = 0
        if work.prefill:
            covered_end = request.num_computed_tokens + hit_count + reserve
            if covered_end >= request.num_prompt_tokens:
                lookahead = self._entry_decode_lookahead_tokens(request, covered_end)
        if (
            not hit_count
            and hit_blocks is kv.empty_kv_cache_blocks
            and isinstance(kv, LoopKVCacheManager)
            and kv.can_reuse_slots(request, reserve)
        ):
            blocks: KVCacheBlocks | None = kv.empty_kv_cache_blocks
        else:
            full_fit = self._reserve_full_input and request.status != RequestStatus.RUNNING
            if not full_fit:
                reserved_blocks = 0
            elif reserved_blocks is None:
                reserved_blocks = self._reserved_blocks_for_running_requests()
            blocks = reserve_slots(
                kv,
                request,
                reserve,
                hit_blocks,
                hit_count,
                num_lookahead_tokens=lookahead,
                full_sequence_must_fit=full_fit,
                reserved_blocks=reserved_blocks,
            )
        if blocks is None and block is not None:
            # Speculative positions are optional. Keep decode moving under KV pressure.
            reserve -= block.token_count - count
            work.speculative_block = None
            blocks = reserve_slots(
                kv, request, reserve, hit_blocks, hit_count, num_lookahead_tokens=lookahead
            )
        if (
            blocks is None
            and allow_preemption
            and pending is None
            and request.status == RequestStatus.RUNNING
            and self._try_preempt_for_kv(state, {span.request_id for _, span in selected})
        ):
            blocks = reserve_slots(
                kv, request, reserve, hit_blocks, hit_count, num_lookahead_tokens=lookahead
            )
        if blocks is None:
            return None

        was_running = request.status == RequestStatus.RUNNING
        commit_reservation(kv, state, work, blocks, hit_count)
        if not was_running and self._cached_num_running is not None:
            self._cached_num_running += 1
        self._num_active_prefill_spans += work.prefill
        return work

    @staticmethod
    def _can_sample_block(request: LoopRequest) -> bool:
        params = request.sampling_params
        assert params is not None
        return (
            params.presence_penalty == params.frequency_penalty == 0
            and params.repetition_penalty == 1
            and params.num_logprobs is None
            and params.thinking_token_budget is None
            and request.num_output_tokens >= params.min_tokens
            and not (
                params.watermarking
                or params.allowed_token_ids
                or params.bad_words
                or params.logit_bias
                or params.trace_decode_token_ids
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
        was_running = request.status == RequestStatus.RUNNING
        self._kv_cache_manager.free(request)
        if self._encoder is not None and request.mm_features:
            self._encoder.cache.free(request)
        self._req_ids_to_remove_from_worker.add(request.request_id)
        self._num_active_prefill_spans -= sum(work.prefill for work in state.spans.values())
        reset_preempted_request(state)
        if was_running and self._cached_num_running is not None:
            self._cached_num_running -= 1
        if self._dp_coordinator is not None:
            self._dp_coordinator.clear_stalled_ops()
        if self.collect_stats:
            self._num_preempted_reqs += 1
            request.record_event(EngineCoreEventType.PREEMPTED)

    @property
    def _optimistic_adaptive_enabled(self) -> bool:
        return False

    def _update_span_after_schedule(
        self,
        state: _RequestState,
        work: _SpanProgress,
        op: LoopOp,
        span: LoopSpan,
        *,
        allow_optimistic_adaptive: bool = False,
    ) -> bool:
        """Update a scheduled span and report whether its loop state advanced."""
        work.draft_eligible = False
        work.next_op = None
        return False

    def _advance_span_progress(
        self, state: _RequestState, work: _SpanProgress, op: LoopOp, span: LoopSpan, exited: bool
    ) -> None:
        if op is LoopOp.PRELUDE:
            work.next_op = LoopOp.CORE
        elif op is LoopOp.CORE:
            if span.propose_draft:
                if self.piggyback_draft_coda and work.speculative_block is None:
                    work.draft_eligible = True
                    work.next_depth = 1
                    work.next_op = LoopOp.CORE
                elif self.layout.has_coda:
                    work.draft_coda = True
                    work.next_op = LoopOp.CODA
                else:
                    self._advance_block_draft(state, work)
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
                self._advance_block_draft(state, work)
            else:
                work.next_depth = 1
                work.next_op = LoopOp.CORE

    def _advance_block_draft(self, state: _RequestState, work: _SpanProgress) -> None:
        del state.spans[work.token_start]
        work.token_start += 1
        work.next_depth = 0
        work.completed_depth = -1
        work.next_op = self.layout.first_op
        state.spans[work.token_start] = work

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        submissions = self._submissions_by_output_id.pop(id(scheduler_output), ())
        grouped, self._rejected_outputs_by_client = (
            self._rejected_outputs_by_client,
            defaultdict(list),
        )
        token_rows = dict(zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids))
        packed_rows: dict[int, dict[int, LogprobsLists]] = defaultdict(dict)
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
            if submission.superseded:
                if request.is_finished():
                    self._release_finished_request(state, was_admitted=True)
                continue
            if request.is_finished():
                if span.sample:
                    self._resolve_output_placeholder(request)
                self._release_finished_request(state, was_admitted=True)
                continue

            assert op is not None
            if op is LoopOp.PRELUDE and self._encoder is not None and request.mm_features:
                # Already-enqueued Prelude operations consume their embeddings
                # before any later eviction runs on the worker. Unpin after
                # Prelude so other prompts can make progress between chunks.
                self._encoder.cache.free(request)
            if op is LoopOp.CORE:
                work.completed_depth = span.depth
            if exit_depths:
                exited = exit_depths[index] is not None
            elif (
                op is LoopOp.CORE
                and span.check_exit
                and not span.last_core
                and not self.layout.has_coda
            ):
                exited = bool(token_rows.get(span.request_id))
            else:
                exited = False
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
            if self._dp_coordinator is not None:
                # A terminal receipt can free KV or turn a non-preemptable lookahead
                # into a preemptable decode, changing local reservation eligibility.
                self._dp_coordinator.clear_stalled_ops()
            if exited and submission.advanced_after_schedule:
                for pending_subs in self._submissions_by_output_id.values():
                    for pending in pending_subs:
                        if pending.work is work:
                            pending.superseded = True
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
                committed = self._commit_tokens(
                    request, tokens, grouped, depth=work.completed_depth + 1, logprobs=logprobs
                )
                if _PACKED_ENGINE_LOGPROBS and logprobs is not None:
                    outputs = grouped[request.client_index]
                    if outputs[-1].new_token_ids:
                        packed_rows[request.client_index][len(outputs) - 1] = (
                            logprobs.slice_request(0, committed)
                        )
                if self.trace_steps and not self.layout.has_coda:
                    first_position = span.token_start + 1 if span.verifies_block else span.token_end
                    for offset in range(committed):
                        logger.info(
                            "rlt commit request=%s position=%d depth=%d",
                            span.request_id,
                            first_position + offset,
                            work.completed_depth + 1,
                        )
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
                    coordinator = self._kv_cache_manager.coordinator
                    hash_block_size = self._kv_cache_manager.block_pool.hash_block_size
                    # A single-group coordinator returns the position unaligned,
                    # so publish only once a new hash block is finalized.
                    start_block = (
                        _get_num_cacheable_tokens(coordinator, span.token_start) // hash_block_size
                    )
                    end_block = _get_num_cacheable_tokens(coordinator, cache_end) // hash_block_size
                    if end_block > start_block:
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
        for client, rows in packed_rows.items():
            result = results[client]
            setattr(result, "packed_logprobs", _pack_logprobs(rows, len(result.outputs)))
        self._finished_req_ids_by_client.clear()
        if (stats := self.make_stats()) is not None:
            # Report stats through one front-end, even when no request has output.
            if (first := next(iter(results.values()), None)) is None:
                results[0] = first = EngineCoreOutputs()
            if hasattr(stats, "iteration_records"):
                setattr(
                    stats,
                    "iteration_records",
                    getattr(model_runner_output, "iteration_records", None),
                )
            first.scheduler_stats = stats
        return results

    def _commit_tokens(
        self,
        request: LoopRequest,
        tokens: list[int],
        grouped: dict[int, list[EngineCoreOutput]],
        *,
        depth: int,
        logprobs: LogprobsLists | None,
    ) -> int:
        accepted = []
        self._resolve_output_placeholder(request)
        for token in tokens:
            request.append_output_token_ids(token)
            accepted.append(token)
            if check_stop(request, self.max_model_len):
                break
        take_prefill_stats = getattr(request, "take_prefill_stats", None)
        prefill_stats = take_prefill_stats() if take_prefill_stats is not None else None
        if prefill_stats is not None and self._kv_cache_manager.enable_caching:
            prefill_stats.finalize(self._kv_cache_manager.estimate_cached_tokens(request))
        output_kwargs: dict[str, Any] = {}
        output_type = EngineCoreOutput
        if request.committed_depths is not None:
            # Align with the same post-stop slice used for IDs and logprobs.
            request.committed_depths.extend([depth] * len(accepted))
            if request.is_finished():
                output_type = LoopEngineCoreOutput
                output_kwargs["exit_depths"] = request.committed_depths
        if _ENGINE_CORE_OUTPUT_HAS_PREFILL_STATS:
            output_kwargs["prefill_stats"] = prefill_stats
        if not _PACKED_ENGINE_LOGPROBS:
            output_kwargs["new_logprobs"] = (
                logprobs.slice_request(0, len(accepted)) if logprobs is not None else None
            )
        grouped[request.client_index].append(
            output_type(
                request.request_id,
                accepted,
                finish_reason=request.get_finished_reason(),
                stop_reason=request.stop_reason,
                events=request.take_events(),
                **output_kwargs,
            )
        )
        return len(accepted)

    def _resolve_output_placeholder(self, request: LoopRequest) -> None:
        pass

    def _release_finished_request(self, state: _RequestState, *, was_admitted: bool) -> None:
        request = state.request
        if not request.is_finished() or state.num_in_flight_spans:
            return
        self._kv_cache_manager.free(request)
        if self._encoder is not None and request.mm_features:
            self._encoder.cache.free(request)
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
        if finished and self._dp_coordinator is not None:
            self._dp_coordinator.clear_stalled_ops()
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
        if self._dp_coordinator is not None:
            self._dp_coordinator.reset()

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
        if self._encoder is not None:
            self._encoder.cache.reset()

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
        running, waiting = self.get_request_counts()
        num_preempted_reqs, self._num_preempted_reqs = self._num_preempted_reqs, 0
        stats_kwargs: dict[str, Any] = {}
        if "num_preempted_reqs" in _SCHEDULER_STATS_PARAMS:
            stats_kwargs["num_preempted_reqs"] = num_preempted_reqs
        if "prefix_cache_stats" in _SCHEDULER_STATS_PARAMS and hasattr(
            self._kv_cache_manager, "make_prefix_cache_stats"
        ):
            stats_kwargs["prefix_cache_stats"] = self._kv_cache_manager.make_prefix_cache_stats()
        return SchedulerStats(
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            kv_cache_usage=self._kv_cache_manager.usage,
            **stats_kwargs,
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
