"""Schedule one loop operation using vLLM's request and KV interfaces."""

from __future__ import annotations

import inspect
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, Any, cast

import vllm.v1.core.kv_cache_utils as _kv_cache_utils
import vllm.v1.core.sched.output as _sched_output
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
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
    supports_prefill_pipeline,
)
from vllm_rlt.core.batch_builder import BatchCandidate, LoopBatchBuilder, select_fast_path_op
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
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.core.ready_queue import ReadyQueueView, ReadyWork, cache_first_order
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

_CACHE_DEBUG = bool(os.environ.get("VLLM_RLT_CACHE_DEBUG"))
_EARLY_PIN = bool(os.environ.get("VLLM_RLT_EARLY_PIN"))
_CACHE_FIRST = bool(os.environ.get("VLLM_RLT_CACHE_FIRST"))
_DIRECT_PREFILL_SAMPLE = os.environ.get("VLLM_RLT_CODA_DIRECT_PREFILL", "1") == "1"
_DIRECT_PREFILL_SINGLE_ONLY = os.environ.get("VLLM_RLT_CODA_DIRECT_PREFILL_SINGLE_ONLY", "1") == "1"
_DEFER_NEW_PREFILL = os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL", "0") == "1"
_DEFER_NEW_PREFILL_MIN = int(os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL_MIN", "2048") or 0)
_DEFER_NEW_PREFILL_STEPS = int(os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL_STEPS", "1") or 0)
_DEFER_NEW_PREFILL_STEPS_PRESSURE_RAW = os.environ.get(
    "VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE", ""
)
_DEFER_NEW_PREFILL_STEPS_PRESSURE = (
    int(_DEFER_NEW_PREFILL_STEPS_PRESSURE_RAW)
    if _DEFER_NEW_PREFILL_STEPS_PRESSURE_RAW.isdigit()
    else None
)
_DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES = int(
    os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES", "0") or 0
)
_DEFER_NEW_PREFILL_MIN_DECODE = int(
    os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL_MIN_DECODE", "5") or 0
)
_DEFER_NEW_PREFILL_MIN_GROUP = int(os.environ.get("VLLM_RLT_DEFER_NEW_PREFILL_MIN_GROUP", "4") or 0)
_PREFILL_TAIL_HOLD = int(os.environ.get("VLLM_RLT_PREFILL_TAIL_HOLD", "0") or 0)
_PREFILL_TAIL_HOLD_MIN_STATES = int(
    os.environ.get("VLLM_RLT_PREFILL_TAIL_HOLD_MIN_STATES", "16") or 0
)

# v54 leader boost: while prefill packs are running with decode work riding
# them, insert a decode-only mini step that advances the most-complete
# decoder by one extra token (bounded per request). The boosted request
# pulls ahead of the drain-end lag cluster, so the drain stops a few tokens
# early and the remaining completions unstack one per pack instead of
# bunching inside the ~2-3 step preemption lag window.
_LEADER_BOOST_STEPS = int(os.environ.get("VLLM_RLT_LEADER_BOOST", "0") or 0)
# v56 late hold: once follow-on prefill work exists (a waiting/preempted
# request, an active prefill span, or a decode completion within the last
# _LATE_HOLD_RECENT seconds), decode requests within _LATE_HOLD_ROWS rows of
# finishing are excluded from pure-decode filler batches. Their remaining
# rows advance as pack riders instead, so completions space one per pack
# (the steady pack-mode cadence) rather than bunching on filler rows the
# scheduler dispatches between packs while the next prefill admission lags.
_LATE_HOLD_ROWS = int(os.environ.get("VLLM_RLT_LATE_HOLD", "0") or 0)
_LATE_HOLD_RECENT = float(os.environ.get("VLLM_RLT_LATE_HOLD_RECENT", "0.12") or 0)
_LATE_HOLD_MAX = float(os.environ.get("VLLM_RLT_LATE_HOLD_MAX", "0.5") or 0)
# v58 admission-block bypass: a WAITING request without spans that has been
# waiting longer than this is not a fresh closed-loop arrival (those admit
# within one or two polls); its prefill entry is admission-blocked (KV cap),
# so no pack is imminent and filler rows are the only progress — the late
# hold must stand down instead of idling on its valve.
_LATE_HOLD_BLOCK_MS = float(os.environ.get("VLLM_RLT_LATE_HOLD_BLOCK_MS", "0.2") or 0)
# v59: the late hold pays for itself only when the follow-on work it waits
# for is a real prefill pack (hundreds of ms). With short prompts the entry
# packs in a few milliseconds, so holding filler rows merely stalls decode
# for nothing (W2: 128-token prompts, 14 completions/s kept "recent finish"
# permanently true, hold gated off one filler row per completion gap and
# cost 16% throughput; W5a: 1024-token prompts, the 0.5s valve froze each
# wave transition and cost 10%). Only prompts at least this many tokens
# are worth aligning the completion schedule to — W3d/W4's 4096-token
# packs are the shapes the hold was built for.
_LATE_HOLD_MIN_PROMPT = int(os.environ.get("VLLM_RLT_LATE_HOLD_MIN_PROMPT", "2048") or 0)
# v59: a held filler row defers *every* in-flight decode at once, so the
# alignment only pays when enough decodes ride the pack cadence that one
# stalled row is a small fraction of progress. W3d (16 in flight) gains
# 26% TTFT from the hold; W3c (4 in flight) loses 5% throughput to wave
# transition stalls the cadence never recoups.
_LATE_HOLD_MIN_DECODE = int(os.environ.get("VLLM_RLT_LATE_HOLD_MIN_DECODE", "8") or 0)
# Only engage the completion-spacing hold when pending prefill demand exceeds
# the free KV pool (admission is KV-blocked). Without pressure, holding filler
# rows just stalls decodes and raises TPOT; under pressure it lets completions
# and pack admissions flow in small steps (W4 wave-2 TTFT failure mode).
_LATE_HOLD_PRESSURE_ONLY = os.environ.get("VLLM_RLT_LATE_HOLD_PRESSURE_ONLY", "1") == "1"
# Defer a cold admission that duplicates an in-flight prefill: burst
# admission looks every duplicate up before the first copy's prefill
# publishes its blocks, so each copy would re-prefill the whole prompt.
_DEDUP_DEFER = os.environ.get("VLLM_RLT_DEDUP_DEFER") == "1"
# Bounded so a stalled sibling can never wedge admission permanently.
_DEDUP_DEFER_MAX = int(os.environ.get("VLLM_RLT_DEDUP_DEFER_MAX", "64"))
_EMIT_DEBUG = bool(os.environ.get("VLLM_RLT_DEBUG_EMIT"))
_EVICT_DEBUG = bool(os.environ.get("VLLM_RLT_EVICT_DEBUG"))

if _EVICT_DEBUG:
    from vllm.v1.core.block_pool import BlockPool as _RLTBlockPool

    _RLT_EVICT_OWNERS: dict = {}
    _RLT_ORIG_EVICT = _RLTBlockPool._maybe_evict_cached_block

    def _rlt_evict_patched(self, block):  # type: ignore[no-untyped-def]
        hs = block.block_hash
        owner = _RLT_EVICT_OWNERS.get(hs) if hs is not None else None
        evicted = _RLT_ORIG_EVICT(self, block)
        if evicted:
            logger.info(
                "RLTEVICT owner=%s bid=%s free=%s",
                owner if owner is not None else "?",
                block.block_id,
                self.get_num_free_blocks(),
            )
        return evicted

    _RLTBlockPool._maybe_evict_cached_block = _rlt_evict_patched  # type: ignore[method-assign]

_SCHED_DEBUG = os.environ.get("VLLM_RLT_SCHED_DEBUG") == "1"
_SEL_DEBUG = os.environ.get("VLLM_RLT_SEL_DEBUG") == "1"
_STEP_DEBUG = os.environ.get("VLLM_RLT_STEP_DEBUG") == "1"
_SCHED_DEBUG_F = (
    open(  # noqa: SIM115 — debug log handle held for the process lifetime
        os.environ.get("VLLM_RLT_SCHED_DEBUG_FILE", "/tmp/sched_debug.log"), "a", buffering=1
    )
    if _SCHED_DEBUG
    else None
)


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
        self.max_model_len = model_config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_active_seqs = getattr(config, "max_num_active_seqs", None) or self.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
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
        # Fixed-loop decode fusion: emit one terminal CORE span per token so
        # the model runs every loop pass inside a single dispatch. Host-side
        # dispatch cost is per-forward, so halving the dispatch count halves
        # the scheduler/worker python on the token's critical path.
        self._fused_core = (
            (options.fused_core or os.environ.get("VLLM_RLT_FUSED_CORE", "") == "1")
            and self.layout.num_loops > 1
            and (
                not self.layout.variable_depth
                and not self.layout.has_prelude
                and (
                    not self.layout.has_coda
                    or os.environ.get("VLLM_RLT_FUSED_CORE_CODA", "") == "1"
                )
                and not options.decode_pipeline
            )
        )
        self._schedule_ops = policy_order(options, self.layout)
        self._num_dispatches = 0
        self._last_selected_op: ScheduleOp | None = None
        self._rlt_boost_target: str | None = None
        self._saw_concurrent_requests = False
        self._rlt_last_finish: float | None = None
        # v59: prompt length of the most recently finished request, so the
        # late hold can ignore completions of short-prompt workloads.
        self._rlt_last_finish_prompt: int = 0
        self._rlt_hold_since: float | None = None
        self._rlt_wait_since: dict[str, float] = {}
        # KV admission decode-growth reserve: 0 keeps the old gate (need + 8
        # free blocks). 1 reserves one block per RUNNING request, 2 reserves
        # the full remaining growth of every RUNNING request (in 64-token
        # blocks). Without a reserve, a synchronized completion burst lets a
        # wave of prefill admissions consume the whole pool, and the
        # newcomers' first decode token then fails to allocate its +1 block
        # until another request finishes (observed as a ~1s first-token stall
        # and a TTFT p50 regression under concurrency above pool capacity).
        # Entry admission lookahead (tokens): 0 keeps allocate-as-you-go; -1
        # reserves each admitted prefill's full remaining sequence so later
        # decode steps never need a fresh block; N > 0 caps the reserved tail
        # at N tokens. A synchronized completion burst can otherwise swap N
        # finished requests for N newcomers with zero free-block margin, and
        # every newcomer's first decode token (which needs one new block when
        # the prompt ends on a block boundary) stalls ~1s, inflating TTFT.
        self._entry_lookahead_tokens = int(os.environ.get("VLLM_RLT_ENTRY_LOOKAHEAD", "0") or "0")
        self._growth_reserve_mode = int(os.environ.get("VLLM_RLT_GROWTH_RESERVE", "0") or "0")
        self.prefill_chunk_size = min(
            self.max_num_scheduled_tokens,
            getattr(config, "long_prefill_token_threshold", 0) or self.max_num_scheduled_tokens,
        )
        _pw_env = os.environ.get("VLLM_RLT_PREFILL_WINDOW", "")
        if _pw_env.isdigit():
            self.prefill_window = options.prefill_window or int(_pw_env)
        else:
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
        self._mixed_prefill_core = supports_prefill_pipeline(vllm_config, options)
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
        if not self._saw_concurrent_requests and any(
            not other.request.is_finished() for other in self._request_states.values()
        ):
            self._saw_concurrent_requests = True
        state = _RequestState(request)
        self._request_states[request.request_id] = state
        if self.collect_stats:
            request.record_event(EngineCoreEventType.QUEUED)
        if _EARLY_PIN:
            self._maybe_early_pin(state)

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

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        if os.environ.get("VLLM_RLT_PHASETIME") == "1":
            t0 = time.monotonic()
            try:
                return self._schedule_impl(throttle_prefills)
            finally:
                print(
                    f"[phase] sched_ms={(time.monotonic() - t0) * 1e3:.3f}",
                    file=sys.stderr,
                    flush=True,
                )
        return self._schedule_impl(throttle_prefills)

    def _schedule_impl(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._kv_cache_manager.new_step_starts()
        self._refresh_num_running()
        try:
            capacity = self._prefill_capacity()
            fast = self._select_fast_single_waiting_entry(capacity)
            if fast is not None:
                selected, selected_op, admitted_ids = fast
                ready: list[ReadyWork] = []
            else:
                ready = self._collect_ready_work(throttle_prefills, capacity)
                selected, selected_op, admitted_ids = self._select_and_reserve_batch(
                    ready, capacity, throttle_prefills
                )
            if _SCHED_DEBUG_F is not None:
                try:
                    pre_spans = [sp for _, sp in selected if sp.prefill]
                    pre_tok = sum(sp.token_count for sp in pre_spans)
                    dec_tok = sum(sp.token_count for _, sp in selected if not sp.prefill)
                    depths: dict[int, int] = {}
                    for _, sp in selected:
                        depths[sp.depth] = depths.get(sp.depth, 0) + sp.token_count
                    q_core = q_coda = q_entry = 0
                    for it in ready:
                        if it.progress is None:
                            q_entry += 1
                        elif it.op is LoopOp.CODA:
                            q_coda += 1
                        else:
                            q_core += 1
                    _out = 0
                    if self._num_active_prefill_spans:
                        _out = sum(
                            w.token_count * (w.depth_limit - w.completed_depth - 1)
                            for st in self._request_states.values()
                            for w in st.spans.values()
                            if w.prefill
                        )
                    _pfspans = sum(
                        1
                        for st in self._request_states.values()
                        for w in st.spans.values()
                        if w.prefill
                    )
                    span_ids = ",".join(
                        f"r{req.request.request_id.split('-')[3]}c{sp.chunk_id}d{sp.depth}"
                        for req, sp in selected
                    )
                    logger.info(
                        "RLTDISP d=%d t=%.3f op=%s spans=%d pre=%d/%d dec=%d"
                        " depths=%s q_core=%d q_coda=%d q_entry=%d cap=%d thr=%d"
                        " pw=%d OUT=%d pfspans=%d nrs=%d S=%s",
                        self._num_dispatches,
                        time.monotonic(),
                        selected_op,
                        len(selected),
                        len(pre_spans),
                        pre_tok,
                        dec_tok,
                        depths,
                        q_core,
                        q_coda,
                        q_entry,
                        capacity,
                        int(throttle_prefills),
                        self.prefill_window,
                        _out,
                        _pfspans,
                        len(self._request_states),
                        span_ids,
                    )
                except Exception:
                    pass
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
        if _STEP_DEBUG:
            import threading

            print(
                f"[step] t={time.monotonic():.4f} tid={threading.get_ident()} "
                f"d={self._num_dispatches - 1} pf_tok={context_tokens} "
                f"pf_req={context_requests} "
                f"dec_req={len(selected) - context_requests}",
                flush=True,
            )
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
        self, ready: list[ReadyWork], capacity: int, throttle_prefills: bool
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
        if _LEADER_BOOST_STEPS > 0:
            boosted = self._select_leader_boost(ready)
            if boosted is not None:
                return boosted
        if len(ready) == 1 and len(self._request_states) == 1:
            single = self._select_single_core_entry(ready[0])
            if single is not None:
                return single
        failed: dict[str, ReadyWork] = {}
        ops = self._schedule_ops
        sole_request = len(ready) == 1 and len(self._request_states) == 1
        fast_op = select_fast_path_op(self, ready, sole_request=sole_request)
        if fast_op is not None:
            if len(ready) > 1:
                if _CACHE_FIRST:
                    ready = cache_first_order(ready, core_fcfs=self._core_fcfs)
                else:
                    ready.sort(key=ReadyWork.request_sort_key)
            first = ready[0]
            stage = first.op
            if stage is not LoopOp.PRELUDE:
                held = self._apply_late_hold(ready)
                if held is not None:
                    if not held:
                        return [], None, set()
                    ready = held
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
            ops = (fast_op,)
        if _LATE_HOLD_ROWS and not any(item.prefill for item in ready):
            # Pure-decode ready: this batch is a filler (no prefill work to
            # ride). Gate it all-or-nothing against the late hold; mixed
            # ready below keeps pack riders intact.
            held = self._apply_late_hold(ready)
            if held is not None:
                return [], None, set()
        if _LATE_HOLD_ROWS and any(item.prefill for item in ready):
            # Mixed ready: a pack is forming. Split tied ladder rows so
            # rider advancement keeps one completion per pack.
            trimmed = self._trim_tied_riders(ready)
            if trimmed is not None:
                ready = trimmed
        builder = LoopBatchBuilder(self, ReadyQueueView(self, ready), capacity)
        if _SEL_DEBUG:
            try:
                qv = builder.queues
                aged = next(iter(qv.aging_candidates()), None)
                cp = builder.coda_pack
                print(
                    f"[sel] d={self._num_dispatches} q_coda={len(qv.coda.ordered_work)} "
                    f"coda_pack_n={len(cp)} "
                    f"first_op={cp[0].op.name if cp else '-'} "
                    f"tc={cp[0].token_count if cp else '-'} "
                    f"aged={aged.op.name if aged is not None else '-'} "
                    f"aged_tc={aged.token_count if aged is not None else '-'} cap={capacity}",
                    flush=True,
                )
                # [sel2] waiting-entry composition dump: which progress-None
                # items exist (prefill flag, token count, ready_since_dispatch),
                # the aged item's identity, and the best-effort core pack's
                # head composition. Debug only.
                none_items = [it for it in ready if it.progress is None]
                prefill_waiting = [it for it in none_items if it.prefill]
                if prefill_waiting or aged is not None:
                    cutoff = self._num_dispatches - self.options.scheduler_aging_steps

                    def _item_desc(it):
                        return (
                            f"{it.request_id.split('-')[-3]}/pf{int(it.prefill)}"
                            f"/tc{it.token_count}/rsD{it.ready_since_dispatch}"
                        )

                    aged_desc = _item_desc(aged) if aged is not None else "-"
                    bcp = builder.best_core_pack
                    bcp_desc = " ".join(_item_desc(it) for it in bcp[:6]) or "-"
                    none_desc = " ".join(_item_desc(it) for it in none_items[:32])
                    print(
                        f"[sel2] d={self._num_dispatches} cut={cutoff} "
                        f"aged={aged_desc} pc={self.prefill_chunk_size} "
                        f"mpc={int(self._mixed_prefill_core)} cap={capacity} "
                        f"nnone={len(none_items)} bcpn={len(bcp)} bcp=[{bcp_desc}] "
                        f"none=[{none_desc}]",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001 — debug only
                print(f"[sel] err {exc!r}", flush=True)
        fallback = None
        for op in ops:
            if op is ScheduleOp.CODA_SUBMIT and (
                self._block_verification_enabled or self.decode_pipeline
            ):
                fallback = iter(builder.fallback_order())
            if fallback is not None:
                op = next(fallback)
            while True:
                before = len(failed)
                for candidate in builder.candidates(op):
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
                if _LATE_HOLD_ROWS and not any(item.prefill for item in available):
                    held = self._apply_late_hold(available)
                    if held is not None:
                        return [], None, set()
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

    def _trim_tied_riders(self, ready: list[ReadyWork]) -> list[ReadyWork] | None:
        """v57: split tied decode-ladder rows across pack rider sets.

        Completions follow the remaining-rows ladder: while pack riders
        advance every row one step per pack, the request one row ahead
        finishes one pack earlier, so a strictly spaced ladder yields
        exactly one completion (and one closed-loop arrival) per pack.
        Two requests with equal remaining rows finish on the same pack,
        and their arrivals land together, deepening the next wave's
        prefill queue by one slot permanently — every pack slot is
        taken, so no later rescheduling can recover it. When the ladder
        has a tie, this pack's rider set is the strictly-increasing
        remaining-rows prefix: the tied request and everyone behind it
        sit one pack out, shifting the lower ladder one row back and
        restoring the one-per-pack spacing.
        """
        if _LATE_HOLD_PRESSURE_ONLY and not self._kv_under_pressure():
            return None
        ladder: list[tuple[int, int, str]] = []
        for seq, state in enumerate(self._request_states.values()):
            request = state.request
            if request.status != RequestStatus.RUNNING or not state.spans:
                continue
            ladder.append((request.max_tokens - request.num_output_tokens, seq, request.request_id))
        if len(ladder) < 2:
            return None
        ladder.sort()
        for i in range(1, len(ladder)):
            if ladder[i][0] == ladder[i - 1][0]:
                cut = {rid for _, _, rid in ladder[i:]}
                if os.environ.get("VLLM_RLT_LH_DEBUG"):
                    print(
                        f"RLTTR d={self._num_dispatches} rem={ladder[i][0]} cut={len(cut)}",
                        file=sys.stderr,
                        flush=True,
                    )
                return [
                    item
                    for item in ready
                    if item.prefill
                    or item.progress is not None
                    or item.state.request.request_id not in cut
                ]
        return None

    def _late_hold_active(self) -> bool:
        """v56: is there follow-on prefill work the filler rows delay?"""
        # v60: an in-flight pack only justifies deferring filler rows if it
        # is a pack worth aligning to. W7b's small-prompt packs kept this
        # branch true (every arrival), so a near-done decode in a drained
        # pipeline idled on the 0.5s valve 217 times per run and padded
        # TPOT p95; gate it on the same prompt threshold as the rest.
        for state in self._request_states.values():
            for work in state.spans.values():
                if work.prefill and (
                    not _LATE_HOLD_MIN_PROMPT
                    or state.request.num_prompt_tokens >= _LATE_HOLD_MIN_PROMPT
                ):
                    return True
        # v59: only sizable follow-on work justifies the hold. A short-prompt
        # entry packs in milliseconds, so waiting for it buys nothing.
        if (
            self._rlt_last_finish is not None
            and time.monotonic() - self._rlt_last_finish < _LATE_HOLD_RECENT
            and self._rlt_last_finish_prompt >= _LATE_HOLD_MIN_PROMPT
        ):
            return True
        for state in self._request_states.values():
            if state.request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED) and (
                not _LATE_HOLD_MIN_PROMPT
                or state.request.num_prompt_tokens >= _LATE_HOLD_MIN_PROMPT
            ):
                return True
        return False

    def _apply_late_hold(self, ready: list[ReadyWork]) -> list[ReadyWork] | None:
        """v56c: gate pure-decode filler batches all-or-nothing.

        A closed-loop wave's decode ladder is the completion schedule:
        once pack mode is established, pack riders advance every row one
        step per pack, so the one-row ladder spacing yields exactly one
        completion (and thus one new arrival) per pack. Filler rows the
        scheduler dispatches between packs advance the ladder
        off-cadence — and a *partial* filler is worse than none: rows
        advance ~25ms apart on fillers but 400ms apart on riders, so
        requests that keep filler access catch up to held ones and the
        ladder compresses into group completions (two arrivals per
        pack). So while follow-on prefill work exists and any ready
        decode is within _LATE_HOLD_ROWS rows of finishing, dispatch
        nothing and let the riders carry the ladder. The valve bounds
        the idle when no riders are coming.
        """
        if not _LATE_HOLD_ROWS:
            return None
        if _LATE_HOLD_PRESSURE_ONLY and not self._kv_under_pressure():
            self._rlt_hold_since = None
            return None
        # Terminal CODA spans only hand the finished core rows to sampling;
        # holding them cannot align prefill riders and instead stalls every
        # near-done request behind the full valve (observed as a ~1 s idle
        # cluster at W3d/W4 wave tails).
        if all(item.op is LoopOp.CODA for item in ready):
            self._rlt_hold_since = None
            return None
        now = time.monotonic()
        # v58: admission-block bypass. Track how long each span-less
        # WAITING request has been waiting; a fresh arrival flips to an
        # admissible entry within a poll or two, but a request stuck for
        # longer has no imminent pack (KV-capped admission) and the filler
        # rows are the only way to free the budget it needs.
        if _LATE_HOLD_BLOCK_MS:
            for rid in list(self._rlt_wait_since):
                state = self._request_states.get(rid)
                if (
                    state is None
                    or state.request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                    or state.spans
                ):
                    del self._rlt_wait_since[rid]
            for state in self._request_states.values():
                request = state.request
                if (
                    request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                    and not state.spans
                    and request.request_id not in self._rlt_wait_since
                ):
                    self._rlt_wait_since[request.request_id] = now
            if any(now - ts > _LATE_HOLD_BLOCK_MS for ts in self._rlt_wait_since.values()):
                self._rlt_hold_since = None
                if os.environ.get("VLLM_RLT_LH_DEBUG"):
                    print(
                        f"RLTLH d={self._num_dispatches} BYPASS nwt={len(self._rlt_wait_since)}",
                        file=sys.stderr,
                        flush=True,
                    )
                return None
        if not self._late_hold_active():
            self._rlt_hold_since = None
            return None
        # v59: decode-width gate — see _LATE_HOLD_MIN_DECODE above.
        if _LATE_HOLD_MIN_DECODE and len(ready) < _LATE_HOLD_MIN_DECODE:
            self._rlt_hold_since = None
            return None
        near = any(
            not item.prefill
            and item.state.request.max_tokens - item.state.request.num_output_tokens
            <= _LATE_HOLD_ROWS
            for item in ready
        )
        if not near:
            self._rlt_hold_since = None
            return None
        if any(state.num_in_flight_spans for state in self._request_states.values()):
            # A span is still in flight: a pack will return and its riders
            # advance these rows, so an empty selection just defers to it.
            self._rlt_hold_since = None
            return []
        now = time.monotonic()
        if self._rlt_hold_since is None:
            self._rlt_hold_since = now
        if now - self._rlt_hold_since > _LATE_HOLD_MAX:
            # Valve: the pipeline is drained and no prefill is arriving;
            # idling longer would wedge the drain. Let one full step
            # through so progress resumes.
            self._rlt_hold_since = None
            if os.environ.get("VLLM_RLT_LH_DEBUG"):
                print(f"RLTLH d={self._num_dispatches} VALVE", file=sys.stderr, flush=True)
            return None
        if os.environ.get("VLLM_RLT_LH_DEBUG"):
            print(
                f"RLTLH d={self._num_dispatches} IDLE nrs={len(ready)}",
                file=sys.stderr,
                flush=True,
            )
        return []

    def _select_leader_boost(self, ready: list[ReadyWork]) -> _Selection | None:
        """v55: tie-breaking mini steps for the most-complete decoder.

        A closed-loop wave's decodes advance in lockstep (one row per drain
        step, or one rider row per pack), so requests that arrive together
        reach their last row together: the bunch of completions admits a
        bunch of successors and the prefill queue settles as deep as the
        completion bunch, pacing steady TTFT at bunch_size x pack_time.
        When the leader decoder is near completion and only a few rows
        ahead of the runner-up, dispatch the leader's next row alone (a
        one-row fused core, ~16ms GPU) instead of letting the cohort
        advance: each mini buys the leader one row while the trailing
        requests wait, so the leader's completion moves ahead of the
        switch window and the trailing completions spread one pack apart.
        A decode's next row surfaces as an entry item (progress is None,
        not a prefill).  The tie condition bounds the total minis: boosting
        stops as soon as the target is _LEADER_BOOST_STEPS // 2 rows clear
        of its cluster.
        """
        near: list[tuple[int, LoopRequest]] = []
        for state in self._request_states.values():
            request = state.request
            if request.status != RequestStatus.RUNNING or not state.spans:
                continue
            out = request.num_output_tokens
            if request.max_tokens - out <= _LEADER_BOOST_STEPS:
                near.append((out, request))
        if not near:
            self._rlt_boost_target = None
            return None
        near.sort(key=lambda pair: -pair[0])
        # Pick a new target: the top of the first near-done cluster of >=2
        # requests chained by small gaps. Clusters below the leader matter
        # as much as the leader itself -- a bunch anywhere in the near-done
        # cohort coalesces the next wave's arrivals.
        gap = _LEADER_BOOST_STEPS // 2
        target: LoopRequest | None = None
        target_out = 0
        if self._rlt_boost_target is not None:
            for out, request in near:
                if request.request_id == self._rlt_boost_target:
                    target, target_out = request, out
                    break
            if target is None:
                self._rlt_boost_target = None  # Completed or left the window.
        if target is None:
            i = 0
            while i < len(near):
                j = i + 1
                while j < len(near) and near[i][0] - near[j][0] <= gap:
                    j += 1
                if j - i >= 2:
                    target, target_out = near[i][1], near[i][0]
                    self._rlt_boost_target = target.request_id
                    break
                i = j
        if target is None:
            return None  # Every near-done decoder is already clear.
        below = max(
            (out for out, request in near if request is not target and out <= target_out),
            default=-1,
        )
        if target_out - below > gap:
            # Extracted: the target is clear of the trailing bunch.
            self._rlt_boost_target = None
            return None
        for item in ready:
            if not item.prefill and item.progress is None and item.state.request is target:
                state = item.state
                work = self._reserve_span(state, 1, [], allow_preemption=False)
                if work is None:
                    return None
                if os.environ.get("VLLM_RLT_LB_DEBUG"):
                    print(
                        f"RLTLB d={self._num_dispatches} req={target.request_id.split('-')[-3]}"
                        f" out={target_out} below={below}",
                        file=sys.stderr,
                        flush=True,
                    )
                return [(state, self._make_span(state.request, work, item.op))], item.op, set()
        return None

    def _select_fast_single_waiting_entry(self, capacity: int) -> _Selection | None:
        """Bypass ready-queue collection for the sole idle waiting prompt."""
        if (
            len(self._request_states) != 1
            or self._pause_state != PauseState.UNPAUSED
            or self.self_speculation
            or self.split_prefill_coda
            or self.layout.first_op is not LoopOp.CORE
            or getattr(self._kv_cache_manager, "enable_caching", False)
        ):
            return None
        state = next(iter(self._request_states.values()))
        request = state.request
        if (
            request.is_finished()
            or state.spans
            or request.status == RequestStatus.RUNNING
            or request.num_computed_tokens != 0
        ):
            return None
        available = request.num_tokens
        if available <= 0:
            return None
        num_tokens = min(
            available,
            self.max_num_scheduled_tokens,
            self.prefill_chunk_size,
            capacity,
        )
        if num_tokens <= 0 or num_tokens < request.num_prompt_tokens:
            return None
        work = self._reserve_span(state, num_tokens, [], allow_preemption=False)
        if work is None:
            return None
        priority_key = (request.priority, 0) if self._priority_policy else (0, 0)
        reserved = ReadyWork(
            state,
            work,
            LoopOp.CORE,
            0,
            work.token_count,
            True,
            priority_key,
            self._num_dispatches,
        )
        spans = self._make_reserved_spans([reserved])
        self._last_selected_op = (
            ScheduleOp.SAME_DEPTH_CORE_FULL
            if self.options.scheduler_enable_full_core
            and is_full(work.token_count, 1, self.max_num_scheduled_tokens, self.max_num_seqs)
            else ScheduleOp.CORE_BEST_EFFORT
        )
        return spans, LoopOp.CORE, {request.request_id}

    def _select_single_core_entry(self, item: ReadyWork) -> _Selection | None:
        """Fast path for the sole waiting first-op CORE prompt entry.

        Short single-stream requests otherwise pay the general batch-builder
        path on the prefill critical path; reserve and build the span directly
        when the full prompt fits and no other request is active.
        """
        if (
            self.layout.first_op is not LoopOp.CORE
            or self.self_speculation
            or self.split_prefill_coda
            or getattr(self._kv_cache_manager, "enable_caching", False)
            or item.op is not LoopOp.CORE
            or not item.prefill
            or item.progress is not None
            or item.ready_since_dispatch
            <= self._num_dispatches - self.options.scheduler_aging_steps
            or not 0 < item.token_count <= self.max_num_scheduled_tokens
        ):
            return None
        state = item.state
        request = state.request
        if (
            state.spans
            or request.status == RequestStatus.RUNNING
            or request.num_computed_tokens != 0
            or item.token_count < request.num_prompt_tokens
        ):
            return None
        work = self._reserve_span(state, item.token_count, [], allow_preemption=False)
        if work is None:
            return None
        reserved = ReadyWork(
            state,
            work,
            item.op,
            item.depth,
            work.token_count,
            item.prefill,
            item.priority_key,
            item.ready_since_dispatch,
        )
        spans = self._make_reserved_spans([reserved])
        self._last_selected_op = (
            ScheduleOp.SAME_DEPTH_CORE_FULL
            if self.options.scheduler_enable_full_core
            and is_full(work.token_count, 1, self.max_num_scheduled_tokens, self.max_num_seqs)
            else ScheduleOp.CORE_BEST_EFFORT
        )
        return spans, item.op, {item.request_id}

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
                if _SEL_DEBUG:
                    try:
                        free = self._kv_cache_manager.block_pool.get_num_free_blocks()
                        ev = getattr(
                            self._kv_cache_manager.block_pool,
                            "evictable_free_blocks",
                            None,
                        )
                        tblf = sum(
                            len(m.req_to_blocks.get(item.request_id, ()))
                            for m in self._kv_cache_manager.coordinator.single_type_managers
                        )
                        print(
                            f"[rsv] d={self._num_dispatches} entry-fail "
                            f"req={item.request_id.split('-')[-3]} "
                            f"tc={item.token_count} free={free} evict={ev} "
                            f"tbl={tblf} ncomp={item.state.request.num_computed_tokens}",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001 — debug only
                        print(f"[rsv] err {exc!r}", flush=True)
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

    def _direct_prefill_sample_batch(self, ready: list[ReadyWork]) -> bool:
        """Whether every span is a terminal fused prefill chunk that may sample
        directly in CORE, skipping the extra CODA handoff dispatch."""
        if not (_DIRECT_PREFILL_SAMPLE and self.layout.has_coda and self._fused_core):
            return False
        if len(ready) != 1 or self.layout.num_loops <= 1:
            return False
        if _DIRECT_PREFILL_SINGLE_ONLY and self._saw_concurrent_requests:
            return False
        if os.environ.get("VLLM_RLT_FUSED_PREFILL", "") != "1":
            return False
        for item in ready:
            work = item.progress
            if (
                item.op is not LoopOp.CORE
                or work is None
                or not item.prefill
                or not work.prefill
                or not work.produces_token
                or work.awaiting_commit_at is not None
                or work.speculative_block is not None
                or work.adaptive
                or work.draft_coda
                or work.next_depth != 0
                or work.depth_limit != self.layout.num_loops
            ):
                return False
        return True

    def _make_reserved_spans(self, ready: list[ReadyWork]) -> ScheduledSpans:
        stage = ready[0].op
        direct_sample = self._direct_prefill_sample_batch(ready)
        # Every entry either had a reservation or acquired one during selection.
        selected = [
            (
                item.state,
                self._make_span(
                    item.state.request,
                    cast(_SpanProgress, item.progress),
                    stage,
                    direct_sample=direct_sample,
                ),
            )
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
        if _DEFER_NEW_PREFILL and entries:
            dispatch = self._num_dispatches
            decode_owners = {item.request_id for item in (*ready, *entries) if not item.prefill}
            steps = _DEFER_NEW_PREFILL_STEPS
            if (
                _DEFER_NEW_PREFILL_STEPS_PRESSURE is not None
                and (
                    _DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES <= 0
                    or len(self._request_states) >= _DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES
                )
                and any(
                    entry.prefill
                    and entry.progress is None
                    and entry.state.request.num_prompt_tokens >= _DEFER_NEW_PREFILL_MIN
                    for entry in entries
                )
                and self._kv_under_pressure()
            ):
                steps = _DEFER_NEW_PREFILL_STEPS_PRESSURE
            fresh = [
                entry
                for entry in entries
                if entry.prefill
                and entry.progress is None
                and entry.ready_since_dispatch is not None
                and dispatch - entry.ready_since_dispatch < steps
            ]
            if (
                len(decode_owners) >= _DEFER_NEW_PREFILL_MIN_DECODE
                or len(fresh) >= _DEFER_NEW_PREFILL_MIN_GROUP
            ):
                deferred = {
                    id(entry)
                    for entry in fresh
                    if entry.state.request.num_prompt_tokens >= _DEFER_NEW_PREFILL_MIN
                }
                if deferred:
                    # Never defer every runnable path: an empty schedule does
                    # not advance _num_dispatches, so deferred entries could
                    # never age out and an idle engine would wedge.
                    remaining_entries = [entry for entry in entries if id(entry) not in deferred]
                    if ready or remaining_entries:
                        entries = remaining_entries
        if _PREFILL_TAIL_HOLD > 0 and entries:
            # High-concurrency variable-length prompt bursts arrive over a
            # short window and otherwise land their last arrivals in one
            # large p95 tail pack. Hold only the last few waiting prefills
            # for the next dispatch so the tail is a small staged group.
            if len(self._request_states) >= _PREFILL_TAIL_HOLD_MIN_STATES:
                prefill_entries = [
                    entry for entry in entries if entry.prefill and entry.progress is None
                ]
                if (
                    len(prefill_entries) > _PREFILL_TAIL_HOLD
                    and len({entry.state.request.num_prompt_tokens for entry in prefill_entries})
                    > 1
                ):
                    held = {id(entry) for entry in prefill_entries[-_PREFILL_TAIL_HOLD:]}
                    entries = [entry for entry in entries if id(entry) not in held]
        if _CACHE_DEBUG and any(e.state.entry_prefix_hits for e in entries):
            logger.info(
                "RLTSORT n=%d %s",
                len(entries),
                [(e.request_id.split("-")[-3], e.state.entry_prefix_hits) for e in entries],
            )
        ready.extend(entries)
        return ready

    def _kv_block_size(self) -> int:
        """Effective KV block size, avoiding a hard-coded fallback on real managers."""
        manager = self._kv_cache_manager
        pool = getattr(manager, "block_pool", None)
        for candidate in (
            getattr(manager, "block_size", 0),
            getattr(pool, "block_size", 0),
            getattr(pool, "hash_block_size", 0),
        ):
            try:
                size = int(candidate or 0)
            except (TypeError, ValueError):
                continue
            if size > 0:
                return size
        return 64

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

    def _kv_under_pressure(self) -> bool:
        """Whether pending prefill demand exceeds the free KV block pool."""
        try:
            pool = self._kv_cache_manager.block_pool
            free = pool.get_num_free_blocks()
            usage = pool.get_usage() if hasattr(pool, "get_usage") else 0.0
            if usage >= 0.9:
                return True
            block_size = self._kv_block_size()
            pending = 0
            for state in self._request_states.values():
                request = state.request
                if request.is_finished():
                    continue
                computed = request.num_computed_tokens
                for work in state.spans.values():
                    if work.prefill:
                        computed = max(computed, work.token_start + work.token_count)
                remaining = request.num_prompt_tokens - computed
                if remaining > 0:
                    pending += (remaining + block_size - 1) // block_size
            return pending > free
        except Exception:
            return False

    def _decode_growth_reserve_blocks(self) -> int:
        if self._growth_reserve_mode <= 0:
            return 0
        block_size = self._kv_block_size()
        total = 0
        for state in self._request_states.values():
            request = state.request
            if request.status != RequestStatus.RUNNING or not state.spans:
                continue
            if self._growth_reserve_mode == 1:
                total += 1
            else:
                remaining = request.num_tokens - request.num_computed_tokens
                total += max(0, (remaining + block_size - 1) // block_size)
        return total

    def _entry_reserve_tail(self, request: LoopRequest) -> int:
        """Tokens beyond the prompt the entry admission should reserve."""
        # LoopRequest.num_tokens covers the prompt (plus the EMIT_FIRST token
        # when enabled), not the generation tail, so derive the sequence end
        # from max_tokens, clamped by the model length.
        max_tokens = getattr(request, "max_tokens", 0) or 0
        end = request.num_prompt_tokens + max_tokens
        end = min(end, self.max_model_len)
        tail = max(0, end - request.num_prompt_tokens)
        if 0 < self._entry_lookahead_tokens < tail:
            tail = self._entry_lookahead_tokens
        return tail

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
        hits = 0
        if _CACHE_FIRST and prefill and last is None and start == 0:
            # A waiting prefill whose prefix is cached costs almost no token
            # budget. Sizing the entry by the uncached tail lets one dispatch
            # admit every cached waiter at once, pinning their blocks before
            # cold allocations evict them. _reserve_span re-checks the hit.
            # The recorded hit count is admission-time state: it must survive
            # until the request finishes, because the release path recycles
            # blocks of prompts that missed the cache.
            try:
                _, hits, _ = self._kv_cache_manager.get_computed_blocks(request)
            except Exception:
                hits = 0
            state.entry_prefix_hits = hits
            if hits:
                available = max(available - hits, 1)
            # Block-level admission gate (vLLM watermark semantics). When
            # concurrent demand exceeds the KV pool (e.g. 32 x 4K prompts
            # vs 1.8K blocks), an entry whose footprint cannot fit still
            # rides the pack, fails its reserve, and the retry loop's
            # partial allocations evict prefix-cache entries on every
            # attempt, wiping the cache warm requests depend on. Leave the
            # entry waiting instead; completions reopen capacity.
            try:
                free = self._kv_cache_manager.block_pool.get_num_free_blocks()
                block_size = self._kv_block_size()
                if self._entry_lookahead_tokens:
                    # Match the allocation the lookahead admission will make:
                    # the uncached prompt plus the reserved decode tail.
                    tail = self._entry_reserve_tail(request)
                    need = (request.num_prompt_tokens - hits + tail + block_size - 1) // block_size
                else:
                    # Default allocate-as-you-go admission only needs the
                    # blocks for the uncached prompt; contention headroom is
                    # handled separately by the watermark below.
                    need = (request.num_prompt_tokens - hits + block_size - 1) // block_size
                # Keep the admission watermark only while another unfinished
                # request is already scheduled/running. An idle engine must
                # not reject a request that fits in the free pool.
                watermark = 8 if self._has_scheduled_other_work(state) else 0
                if free < need + watermark + self._decode_growth_reserve_blocks():
                    return None
            except Exception:
                pass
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

    def _make_span(
        self,
        request: LoopRequest,
        work: _SpanProgress,
        op: LoopOp,
        *,
        direct_sample: bool = False,
    ) -> LoopSpan:
        last_core = op is LoopOp.CORE and work.next_depth + 1 == work.depth_limit
        fused = (
            self._fused_core
            and op is LoopOp.CORE
            and work.next_depth == 0
            and work.depth_limit == self.layout.num_loops
            and self.layout.num_loops > 1
            and (not work.prefill or os.environ.get("VLLM_RLT_FUSED_PREFILL", "") == "1")
            and (
                (work.token_count == 1 and os.environ.get("VLLM_RLT_FUSED_PREFILL_ONLY", "") != "1")
                or (work.prefill and os.environ.get("VLLM_RLT_FUSED_PREFILL", "") == "1")
            )
            and work.speculative_block is None
            and not work.adaptive
            and not work.draft_coda
            and (
                work.awaiting_commit_at is None
                or os.environ.get("VLLM_RLT_FUSED_CORE_AWAIT", "") == "1"
            )
        )
        # A fused span is terminal even though its depth is 0: the model's
        # single dispatch chains every loop pass for these rows.
        last_core = last_core or fused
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
            and (
                op is LoopOp.CODA
                or (last_core and not self.layout.has_coda)
                or (direct_sample and fused)
            ),
            exit_threshold=(
                request.loop_params.exit_threshold if op is LoopOp.CORE and work.adaptive else None
            ),
            min_loops=request.loop_params.min_loops or 1,
            propose_draft=op is LoopOp.CORE and self._proposes_draft(request, work),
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
        if _EMIT_DEBUG:
            logger.info(
                "EMIT split t=%.4f req=%s ws=%d wc=%d cnt=%d head_prod_after=F"
                " tail_prod=%s terminal_span=%s",
                time.monotonic(),
                state.request.request_id,
                work.token_start,
                work.token_count,
                count,
                tail.produces_token,
                (tail.token_start + tail.token_count == state.request.num_tokens),
            )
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
        if start < request.num_prompt_tokens:
            count = min(count, self.prefill_chunk_size)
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
        if _EMIT_DEBUG and prefill:
            logger.info(
                "EMIT plan t=%.4f req=%s start=%d count=%d ntok=%d terminal=%s",
                time.monotonic(),
                request.request_id,
                start,
                count,
                request.num_tokens,
                bool(produces_token or start + count == request.num_tokens),
            )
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
        )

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

    def _maybe_early_pin(self, state: _RequestState) -> None:
        """Pin a fresh request's prefix-cache hits at arrival.

        Freed cached blocks re-enter the free queue and later allocations pop
        their hashes before an unscheduled request can reuse them. Touching
        the hit blocks removes them from the free queue so they survive until
        this request is scheduled.
        """
        request = state.request
        if state.spans or request.status == RequestStatus.RUNNING or request.num_computed_tokens:
            return
        kv = self._kv_cache_manager
        try:
            blocks, hit_count, _ = kv.get_computed_blocks(request)
        except Exception:
            return
        if hit_count <= 0 or blocks is kv.empty_kv_cache_blocks:
            return
        pool = kv.block_pool
        try:
            for group_blocks in blocks.blocks:
                pool.touch(group_blocks)
        except Exception:
            return
        state.early_pinned_blocks = blocks
        if _CACHE_DEBUG:
            logger.info("RLTCACHE earlypin req=%s pin=%d", request.request_id, hit_count)

    def _unpin_early(self, state: _RequestState) -> None:
        blocks = state.early_pinned_blocks
        if blocks is None:
            return
        state.early_pinned_blocks = None
        queue = self._kv_cache_manager.block_pool.free_block_queue
        for group_blocks in blocks.blocks:
            requeue = [blk for blk in group_blocks if not blk.is_null and blk.ref_cnt > 0]
            for blk in requeue:
                blk.ref_cnt -= 1
            requeue = [blk for blk in requeue if blk.ref_cnt == 0]
            if requeue:
                queue.append_n(requeue)

    def _unpin_waiting_pins(self, exclude: _RequestState) -> bool:
        """Release waiting requests' early pins (latest first) under KV pressure."""
        released = False
        for state in reversed(tuple(self._request_states.values())):
            if state is exclude or state.spans or state.early_pinned_blocks is None:
                continue
            self._unpin_early(state)
            released = True
        return released

    def _defer_for_inflight_duplicate(self, state: _RequestState) -> bool:
        """Defer a cold admission that shares an in-flight prefill's prefix.

        The serving benchmark repeats one shared multi-K prefix across
        many concurrent requests (random prompts drawn with a fixed seed
        come in prefix-sharing families). Burst admission looks every
        follower up before the first prefill finishes and publishes its
        blocks, so each one re-prefills the whole prompt: a 16-request
        wave of 4096-token prompts sharing a 4032-token prefix pays 16
        full CORE passes for one prefix's worth of tokens. Holding a
        follower back for a step lets the sibling's publish land first;
        the retry's lookup then hits the shared prefix and only the
        fresh tail is prefilled. The first cache block's hash decides
        siblinghood: prompts sharing block 0 share their prompt head,
        which is exactly the region a sibling's publish would restore.
        """
        request = state.request
        if not request.block_hashes:
            return False
        key = request.block_hashes[0]
        for other in self._request_states.values():
            if other is state or not other.spans:
                continue
            other_request = other.request
            if not other_request.block_hashes or other_request.block_hashes[0] != key:
                continue
            if any(work.prefill for work in other.spans.values()):
                state.dedup_defers += 1
                return state.dedup_defers <= _DEDUP_DEFER_MAX
        return False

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
            start = last.token_start + last.token_count
            if last.next_op is None:
                pending = self._get_pending_span_for_lookahead(state)
        elif request.status != RequestStatus.RUNNING and start == 0:
            if state.early_pinned_blocks is not None:
                self._unpin_early(state)
            hit_blocks, hit_count, _ = kv.get_computed_blocks(request)
            if _CACHE_DEBUG:
                pool = kv.block_pool
                ev = getattr(pool, "evictable_free_blocks", None)
                if ev is None:
                    ev = getattr(pool, "evictable_blocks", ())
                _bh0 = request.block_hashes[0] if request.block_hashes else None
                logger.info(
                    "RLTCACHE lookup req=%s hit=%d ph=%s bh0=%r salt=%s nt=%s"
                    " nbh=%s pcl=%r sp_plp=%r free=%s cached=%s",
                    request.request_id,
                    hit_count,
                    hash(tuple(request.prompt_token_ids or ())),
                    _bh0,
                    getattr(request, "cache_salt", None),
                    request.num_tokens,
                    len(request.block_hashes),
                    getattr(request, "prefix_cache_hit_limit", "?"),
                    getattr(getattr(request, "sampling_params", None), "prompt_logprobs", "?"),
                    kv.block_pool.get_num_free_blocks(),
                    len(kv.block_pool.cached_block_hash_to_block),
                )
            state.is_salted = getattr(request, "cache_salt", None) is not None
            state.entry_prefix_hits = hit_count
            if (
                hit_count * 2 < request.num_tokens
                and _DEDUP_DEFER
                and self._defer_for_inflight_duplicate(state)
            ):
                return None
        start += hit_count
        work = self._plan_entry_span(state, budget, start, pending)
        if work is None:
            return None
        block, count = work.speculative_block, work.token_count
        reserve = start + (block.token_count if block is not None else count)
        reserve -= request.num_computed_tokens + hit_count
        # Lookahead tail reserved with this admission: tokens beyond the span
        # end up to the request's full sequence (or the configured cap).
        lookahead = 0
        if self._entry_lookahead_tokens and work.prefill:
            # LoopRequest.num_tokens excludes the generation tail: derive the
            # end from max_tokens so the admission owns blocks for the whole
            # decode lifetime, then subtract this span's covered positions.
            max_tokens = getattr(request, "max_tokens", 0) or 0
            end = min(request.num_prompt_tokens + max_tokens, self.max_model_len)
            tail = max(0, end - (request.num_computed_tokens + hit_count + reserve))
            if 0 < self._entry_lookahead_tokens < tail:
                tail = self._entry_lookahead_tokens
            lookahead = tail
        if _SEL_DEBUG and work.prefill:
            try:
                tbl = sum(
                    len(m.req_to_blocks.get(request.request_id, ()))
                    for m in kv.coordinator.single_type_managers
                )
                print(
                    f"[lk] d={self._num_dispatches} req={request.request_id.split('-')[-3]} "
                    f"pf={int(work.prefill)} start={start} count={count} "
                    f"la={lookahead} tbl={tbl} ntok={request.num_tokens} "
                    f"free={kv.block_pool.get_num_free_blocks()}",
                    flush=True,
                )
            except Exception:
                pass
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
        if blocks is None and _EARLY_PIN and self._unpin_waiting_pins(state):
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
        self._req_ids_to_remove_from_worker.add(request.request_id)
        self._num_active_prefill_spans -= sum(work.prefill for work in state.spans.values())
        reset_preempted_request(state)
        if was_running and self._cached_num_running is not None:
            self._cached_num_running -= 1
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
        _pt = os.environ.get("VLLM_RLT_PHASETIME") == "1"
        _t0 = _pt and time.monotonic()
        try:
            return self._update_from_output_impl(scheduler_output, model_runner_output)
        finally:
            if _pt:
                print(
                    f"[phase] upd_ms={(time.monotonic() - _t0) * 1e3:.3f}",
                    file=sys.stderr,
                    flush=True,
                )

    def _update_from_output_impl(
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
                op is LoopOp.CORE
                and (span.last_core or exited)
                and (not self.layout.has_coda or span.sample)
            )
            if _EMIT_DEBUG and (work.prefill or work.produces_token):
                logger.info(
                    "EMIT upd t=%.4f req=%s op=%s terminal=%s produces=%s"
                    " prefill=%s ts=%d tc=%d coda_tail=%s last_core=%s nout=%d adv=%s",
                    time.monotonic(),
                    span.request_id,
                    op.name,
                    terminal,
                    work.produces_token,
                    work.prefill,
                    span.token_start,
                    span.token_count,
                    work.coda_tail,
                    span.last_core,
                    request.num_output_tokens,
                    submission.advanced_after_schedule,
                )
            if not submission.advanced_after_schedule:
                self._advance_span_progress(state, work, op, span, exited)
            if not terminal:
                continue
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
                if _CACHE_DEBUG:
                    pool = self._kv_cache_manager.block_pool
                    ev = getattr(pool, "evictable_free_blocks", None)
                    if ev is None:
                        ev = getattr(pool, "evictable_blocks", ())
                    logger.info(
                        "RLTCACHE publish req=%s upto=%d bh0=%r ph=%s free=%s cached=%s",
                        request.request_id,
                        cache_end,
                        request.block_hashes[0] if request.block_hashes else None,
                        hash(tuple(request.prompt_token_ids or ())),
                        self._kv_cache_manager.block_pool.get_num_free_blocks(),
                        len(self._kv_cache_manager.block_pool.cached_block_hash_to_block),
                    )
                self._num_active_prefill_spans -= 1
                if _EVICT_DEBUG:
                    for _mgr in self._kv_cache_manager.coordinator.single_type_managers:
                        for _blk in _mgr.req_to_blocks.get(request.request_id, ()):
                            if _blk.block_hash is not None:
                                _RLT_EVICT_OWNERS[_blk.block_hash] = request.request_id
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
                committed = self._commit_tokens(request, tokens, grouped, logprobs=logprobs)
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
        logprobs: LogprobsLists | None,
    ) -> int:
        if _EMIT_DEBUG and request.num_output_tokens == 0:
            logger.info(
                "EMIT commit t=%.4f req=%s n=%d first=True computed=%d",
                time.monotonic(),
                request.request_id,
                len(tokens),
                request.num_computed_tokens,
            )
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
        if _ENGINE_CORE_OUTPUT_HAS_PREFILL_STATS:
            output_kwargs["prefill_stats"] = prefill_stats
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
        self._rlt_last_finish = time.monotonic()
        self._rlt_last_finish_prompt = request.num_prompt_tokens
        if state.early_pinned_blocks is not None:
            self._unpin_early(state)
        if _CACHE_FIRST:
            # Both salted warmup prompts and measured prompts free through
            # the same FIFO path. Warmup blocks are dead (salted prompts are
            # never re-looked-up) but must NOT be prepended to the head of
            # the free queue: head placement makes the current repetition's
            # wave-1 admission burst consume the garbage while virgin blocks
            # are still available, which leaves wave-2 with nothing but live
            # entries to evict (~10 prompts lost per repetition). Leaving the
            # dead blocks at the cached region's front (plain FIFO order,
            # matching native vLLM) preserves them as the sacrificial
            # eviction buffer for wave-2 and the next repetition's warmups.
            # FIFO free ordering. The measured workload re-runs the same
            # prompt set every repetition, and under capacity-bound
            # admission pacing the repeat of request j is admitted right
            # after request j's blocks are freed. Plain FIFO order
            # (oldest-finished evicted first) aligns the cached region's
            # eviction order with the FCFS admission order, so each repeat's
            # lookup pins its own just-freed entry. An MRU-first region
            # instead re-cannibalizes every fresh free under 1:1 pacing:
            # a miss's allocation eats the entry the next repeat needs,
            # seeding a miss cascade. Within the freed run, blocks are
            # ordered deepest-first so a partial eviction cuts the tail of
            # the prefix and leaves the prefix chain hit-able.
            blocks = self._kv_cache_manager.pop_blocks_for_free(request)
            self._kv_cache_manager.block_pool.free_blocks(list(reversed(blocks)))
        else:
            self._kv_cache_manager.free(request)
        if _CACHE_DEBUG:
            pool = self._kv_cache_manager.block_pool
            logger.info(
                "RLTCACHE release req=%s free=%s cached=%s",
                request.request_id,
                pool.get_num_free_blocks(),
                len(pool.cached_block_hash_to_block),
            )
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
