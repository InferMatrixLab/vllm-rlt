"""Transactional multimodal encoder planning and cache lifecycle for LoopScheduler."""

from __future__ import annotations

import bisect
import importlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from vllm.exceptions import VLLMValidationError
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.request import LoopRequest

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal import MultiModalRegistry


_ActionKind = Literal["hit", "miss", "dup"]


@dataclass(frozen=True, slots=True)
class _EncoderAction:
    kind: _ActionKind
    request: LoopRequest
    input_id: int
    mm_hash: str
    num_embeds: int = 0


@dataclass(frozen=True, slots=True)
class SpanEncoderPlan:
    """Result of planning encoder capacity for one tentative PRELUDE span."""

    token_count: int
    actions: tuple[_EncoderAction, ...] = ()
    blocked: bool = False
    error: str | None = None


@dataclass(slots=True)
class _DispatchSim:
    """Provisional mirror of EncoderCacheManager for one schedule() call."""

    free_slots: int
    freeable: OrderedDict[str, int]
    resident: dict[str, int]
    compute_budget: int
    planned_misses: dict[str, int] = field(default_factory=dict)
    accepted_spans: list[SpanEncoderPlan] = field(default_factory=list)


def _get_mm_features_in_window(mm_features: Sequence[Any], start: int, end: int) -> tuple[int, int]:
    """Return `(lo, hi)` indices of sorted non-overlapping features hitting `[start, end)`."""
    if not mm_features or end <= start:
        return 0, 0
    lo = bisect.bisect_left(
        mm_features,
        start + 1,
        key=lambda f: f.mm_position.offset + f.mm_position.length,
    )
    hi = bisect.bisect_left(
        mm_features,
        end,
        key=lambda f: f.mm_position.offset,
    )
    return lo, hi


def _create_encoder_cache_manager(vllm_config: VllmConfig, cache_size: int) -> EncoderCacheManager:
    ec_manager_config = getattr(vllm_config, "ec_manager_config", None)
    manager_cls: Any = (
        ec_manager_config.get_encoder_cache_manager_obj() if ec_manager_config is not None else None
    )
    if manager_cls is None:
        manager_cls = EncoderCacheManager
    create_manager = getattr(manager_cls, "create_manager", None)
    if callable(create_manager):
        return create_manager(cache_size=cache_size, vllm_config=vllm_config)
    return manager_cls(cache_size=cache_size)


def _resolve_multimodal_budget(
    vllm_config: VllmConfig, mm_registry: MultiModalRegistry
) -> tuple[int, int, frozenset[str]]:
    """Compute `(encoder_compute_budget, encoder_cache_size, allowed_modalities)`."""
    try:
        budget_mod = importlib.import_module("vllm.multimodal.encoder_budget")
    except ModuleNotFoundError:
        budget_mod = None
    budget_cls = getattr(budget_mod, "MultiModalBudget", None) if budget_mod is not None else None
    if budget_cls is not None:
        mm_budget = budget_cls(vllm_config, mm_registry)
        mm_limits = getattr(mm_budget, "mm_limits", {}) or {}
        mm_max_toks = getattr(mm_budget, "mm_max_toks_per_item", {}) or {}
        get_mm_cfg = getattr(vllm_config.model_config, "get_multimodal_config", None)
        mm_cfg = get_mm_cfg() if callable(get_mm_cfg) else None
        embed_only = (
            {m for m in mm_limits if mm_cfg.is_mm_embeds_enabled(m)}
            if mm_cfg is not None and hasattr(mm_cfg, "is_mm_embeds_enabled")
            else set()
        )
        allowed = (
            frozenset(m for m, limit in mm_limits.items() if limit > 0)
            | frozenset(mm_max_toks.keys())
            | frozenset(embed_only)
        )
        return (
            int(mm_budget.encoder_compute_budget),
            int(mm_budget.encoder_cache_size),
            allowed,
        )

    # Compatibility path for pinned vLLM versions without MultiModalBudget.
    from vllm.v1.core import encoder_cache_manager as ecm_mod

    compute_budget_fn = getattr(ecm_mod, "compute_encoder_budget", None)
    if compute_budget_fn is None:
        raise RuntimeError("vLLM does not expose MultiModalBudget or compute_encoder_budget")
    compute_budget, cache_size = compute_budget_fn(
        model_config=vllm_config.model_config,
        scheduler_config=vllm_config.scheduler_config,
        mm_registry=mm_registry,
    )
    return int(compute_budget), int(cache_size), frozenset()


def _request_num_embeds(request: LoopRequest, input_id: int) -> int:
    getter = getattr(request, "get_num_encoder_embeds", None)
    if callable(getter):
        return int(getter(input_id))
    return int(request.mm_features[input_id].mm_position.get_num_embeds())


class LoopEncoderPlanner:
    """Coordinate transactional PRELUDE encoder scheduling and CODA-committed cache release."""

    def __init__(
        self,
        cache_manager: EncoderCacheManager,
        *,
        compute_budget: int,
        cache_size: int,
        prefill_chunk_size: int,
        disable_chunked_mm_input: bool = False,
        enable_chunked_prefill: bool = True,
        allowed_modalities: frozenset[str] = frozenset(),
    ) -> None:
        self.cache_manager = cache_manager
        self.compute_budget = compute_budget
        self.cache_size = cache_size
        self.prefill_chunk_size = prefill_chunk_size
        self.disable_chunked_mm_input = disable_chunked_mm_input
        self.enable_chunked_prefill = enable_chunked_prefill
        self.allowed_modalities = allowed_modalities
        self.max_mm_embeds_per_request: int | None = None if enable_chunked_prefill else cache_size
        # Fallback embed-count table for older EncoderCacheManager versions
        # that do not track num_embeds_by_hash directly.
        self._embeds_by_hash: dict[str, int] = {}
        self._dispatch: _DispatchSim | None = None

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        mm_registry: MultiModalRegistry,
        *,
        prefill_chunk_size: int,
    ) -> LoopEncoderPlanner | None:
        compute_budget, cache_size, allowed = _resolve_multimodal_budget(vllm_config, mm_registry)
        if compute_budget <= 0 or cache_size <= 0:
            return None
        scheduler_config = vllm_config.scheduler_config
        manager = _create_encoder_cache_manager(vllm_config, cache_size)
        return cls(
            manager,
            compute_budget=compute_budget,
            cache_size=cache_size,
            prefill_chunk_size=prefill_chunk_size,
            disable_chunked_mm_input=bool(
                getattr(scheduler_config, "disable_chunked_mm_input", False)
            ),
            enable_chunked_prefill=bool(getattr(scheduler_config, "enable_chunked_prefill", True)),
            allowed_modalities=allowed,
        )

    def _manager_resident_embeds(self) -> dict[str, int]:
        mgr = self.cache_manager
        by_hash = getattr(mgr, "num_embeds_by_hash", None)
        if isinstance(by_hash, Mapping):
            return {mm_hash: int(count) for mm_hash, count in by_hash.items()}
        return {
            mm_hash: self._embeds_by_hash[mm_hash]
            for mm_hash in mgr.cached
            if mm_hash in self._embeds_by_hash
        }

    def _manager_freeable(self) -> OrderedDict[str, int]:
        freeable = self.cache_manager.freeable
        if isinstance(freeable, Mapping):
            return OrderedDict((k, int(v)) for k, v in freeable.items())
        return OrderedDict((k, int(v)) for k, v in freeable)

    def _cached_embeds_for_hash(self, mm_hash: str) -> int | None:
        by_hash = getattr(self.cache_manager, "num_embeds_by_hash", None)
        if isinstance(by_hash, Mapping):
            value = by_hash.get(mm_hash)
            return int(value) if value is not None else None
        return self._embeds_by_hash.get(mm_hash)

    def validate_request(self, request: LoopRequest) -> None:
        """Validate multimodal features at admission against active budget and chunk limits."""
        mm_features = request.mm_features
        if not mm_features:
            return
        prev_end = 0
        seen_hashes: dict[str, int] = {}
        unique_embeds = 0
        for input_id, feature in enumerate(mm_features):
            modality = getattr(feature, "modality", None)
            if self.allowed_modalities and modality not in self.allowed_modalities:
                raise VLLMValidationError(
                    f"unsupported multimodal modality {modality!r}",
                    parameter="mm_features",
                    value=modality,
                )
            identifier = getattr(feature, "identifier", None)
            if not isinstance(identifier, str) or not identifier:
                raise VLLMValidationError(
                    "multimodal feature requires a nonempty string identifier"
                )
            pos = getattr(feature, "mm_position", None)
            if pos is None:
                raise VLLMValidationError("multimodal feature is missing mm_position")
            offset = pos.offset
            length = pos.length
            if (
                offset < 0
                or length <= 0
                or offset + length > request.num_prompt_tokens
                or offset < prev_end
            ):
                raise VLLMValidationError(
                    f"invalid multimodal placeholder range [{offset}, {offset + length}) "
                    f"for prompt length {request.num_prompt_tokens}"
                )
            prev_end = offset + length
            num_embeds = _request_num_embeds(request, input_id)
            if num_embeds < 0 or num_embeds > length:
                raise VLLMValidationError(
                    f"invalid multimodal embedding count {num_embeds} for placeholder length "
                    f"{length}"
                )
            if num_embeds == 0:
                continue
            if getattr(feature, "data", None) is None:
                raise VLLMValidationError(
                    f"multimodal feature {identifier!r} is missing input data"
                )
            if num_embeds > self.compute_budget or num_embeds > self.cache_size:
                raise VLLMValidationError(
                    f"multimodal item requires {num_embeds} encoder embeddings, exceeding "
                    f"budget ({self.compute_budget}) or cache size ({self.cache_size})"
                )
            if self.disable_chunked_mm_input and length > self.prefill_chunk_size:
                raise VLLMValidationError(
                    f"disable_chunked_mm_input is enabled but multimodal item length "
                    f"{length} exceeds prefill_chunk_size ({self.prefill_chunk_size})"
                )
            prev_embeds = seen_hashes.get(identifier)
            if prev_embeds is not None and prev_embeds != num_embeds:
                raise VLLMValidationError(
                    f"multimodal identifier {identifier!r} has conflicting embedding counts "
                    f"{prev_embeds} and {num_embeds}"
                )
            cached_embeds = self._cached_embeds_for_hash(identifier)
            if cached_embeds is not None and cached_embeds != num_embeds:
                raise VLLMValidationError(
                    f"multimodal identifier {identifier!r} conflicts with cached embedding count "
                    f"{cached_embeds} (got {num_embeds})"
                )
            if prev_embeds is None:
                seen_hashes[identifier] = num_embeds
                unique_embeds += num_embeds

        if not self.enable_chunked_prefill and unique_embeds > min(
            self.compute_budget, self.cache_size
        ):
            raise VLLMValidationError(
                f"request requires {unique_embeds} encoder embeddings with chunked prefill "
                f"disabled, exceeding capacity ({min(self.compute_budget, self.cache_size)})"
            )

    def begin_dispatch(self) -> None:
        self._dispatch = self._fresh_sim()

    def end_dispatch(self) -> None:
        self._dispatch = None

    def _fresh_sim(self) -> _DispatchSim:
        return _DispatchSim(
            free_slots=int(self.cache_manager.num_free_slots),
            freeable=self._manager_freeable(),
            resident=self._manager_resident_embeds(),
            compute_budget=self.compute_budget,
        )

    def _require_dispatch(self) -> _DispatchSim:
        if self._dispatch is None:
            self._dispatch = self._fresh_sim()
        return self._dispatch

    def _apply_action(self, sim: _DispatchSim, action: _EncoderAction) -> None:
        if action.kind == "hit":
            sim.freeable.pop(action.mm_hash, None)
            return
        if action.kind == "dup":
            return
        while action.num_embeds > sim.free_slots:
            evicted_hash, evicted_embeds = sim.freeable.popitem(last=False)
            sim.resident.pop(evicted_hash, None)
            sim.free_slots += evicted_embeds
        sim.free_slots -= action.num_embeds
        sim.compute_budget -= action.num_embeds
        sim.resident[action.mm_hash] = action.num_embeds
        sim.planned_misses[action.mm_hash] = action.num_embeds

    def _rebuild_sim_from_manager(self) -> None:
        dispatch = self._dispatch
        if dispatch is None:
            return
        accepted = dispatch.accepted_spans
        rebuilt = self._fresh_sim()
        for plan in accepted:
            for action in plan.actions:
                self._apply_action(rebuilt, action)
        rebuilt.accepted_spans = accepted
        self._dispatch = rebuilt

    def checkpoint(self) -> int:
        return len(self._require_dispatch().accepted_spans)

    def rollback(self, target_len: int) -> None:
        dispatch = self._dispatch
        if dispatch is None or len(dispatch.accepted_spans) <= target_len:
            return
        del dispatch.accepted_spans[target_len:]
        self._rebuild_sim_from_manager()

    def plan_span(
        self, request: LoopRequest, token_start: int, token_count: int
    ) -> SpanEncoderPlan:
        """Compute encoder hits/misses and optional token clipping without mutating cache state."""
        mm_features = request.mm_features
        if token_count <= 0 or not mm_features:
            return SpanEncoderPlan(token_count=token_count)
        lo, hi = _get_mm_features_in_window(mm_features, token_start, token_start + token_count)
        if lo >= hi:
            return SpanEncoderPlan(token_count=token_count)

        sim = self._require_dispatch()
        trial = _DispatchSim(
            free_slots=sim.free_slots,
            freeable=OrderedDict(sim.freeable),
            resident=dict(sim.resident),
            compute_budget=sim.compute_budget,
            planned_misses=dict(sim.planned_misses),
        )
        actions: list[_EncoderAction] = []
        blocked = False

        for i in range(lo, hi):
            feature = mm_features[i]
            pos = feature.mm_position
            start_pos = pos.offset
            length = pos.length
            num_embeds = _request_num_embeds(request, i)
            mm_hash = feature.identifier

            if self.disable_chunked_mm_input and (token_start + token_count) < (start_pos + length):
                token_count = max(0, start_pos - token_start) if token_start < start_pos else 0
                blocked = True
                break

            if mm_hash in trial.planned_misses:
                if trial.planned_misses[mm_hash] != num_embeds:
                    return SpanEncoderPlan(
                        token_count=0,
                        blocked=True,
                        error=(
                            f"multimodal identifier {mm_hash!r} embedding count mismatch: "
                            f"planned {trial.planned_misses[mm_hash]}, got {num_embeds}"
                        ),
                    )
                actions.append(_EncoderAction("dup", request, i, mm_hash))
                continue

            if mm_hash in trial.resident:
                if trial.resident[mm_hash] != num_embeds:
                    return SpanEncoderPlan(
                        token_count=0,
                        blocked=True,
                        error=(
                            f"multimodal identifier {mm_hash!r} embedding count mismatch: "
                            f"cached {trial.resident[mm_hash]}, got {num_embeds}"
                        ),
                    )
                action = _EncoderAction("hit", request, i, mm_hash)
                self._apply_action(trial, action)
                actions.append(action)
                continue

            start_rel = max(0, token_start - start_pos)
            end_rel = min(length, token_start + token_count - start_pos)
            emb_start, emb_end = pos.get_embeds_indices_in_range(start_rel, end_rel)
            if emb_start == emb_end:
                continue

            reclaimable = trial.free_slots + sum(trial.freeable.values())
            if num_embeds > trial.compute_budget or num_embeds > reclaimable:
                if token_start < start_pos:
                    token_count = min(token_count, start_pos - token_start)
                else:
                    token_count = 0
                blocked = True
                break

            if getattr(feature, "data", None) is None:
                return SpanEncoderPlan(
                    token_count=0,
                    blocked=True,
                    error=f"multimodal feature {mm_hash!r} is missing input data",
                )

            action = _EncoderAction("miss", request, i, mm_hash, num_embeds)
            self._apply_action(trial, action)
            actions.append(action)

        if token_count == 0:
            return SpanEncoderPlan(token_count=0, blocked=True)
        return SpanEncoderPlan(token_count=token_count, actions=tuple(actions), blocked=blocked)

    def accept_span(self, plan: SpanEncoderPlan) -> None:
        """Record a span plan whose KV reservation succeeded."""
        dispatch = self._require_dispatch()
        if not plan.actions:
            return
        for action in plan.actions:
            self._apply_action(dispatch, action)
        dispatch.accepted_spans.append(plan)

    def commit_dispatch(self, output: LoopSchedulerOutput) -> tuple[int, int]:
        """Commit accepted encoder actions to EncoderCacheManager and populate output fields."""
        mgr = self.cache_manager
        dispatch = self._dispatch
        num_scheduled_inputs = 0
        num_output_tokens = 0
        if dispatch is not None and dispatch.accepted_spans:
            remaining_budget = self.compute_budget
            for plan in dispatch.accepted_spans:
                for action in plan.actions:
                    if action.kind in ("hit", "dup"):
                        hit = mgr.check_and_update_cache(action.request, action.input_id)
                        if not hit:
                            raise RuntimeError(f"encoder cache hit vanished for {action.mm_hash!r}")
                    else:
                        ok = mgr.can_allocate(action.request, action.input_id, remaining_budget, 0)
                        if not ok:
                            raise RuntimeError(
                                f"encoder cache allocation failed for {action.mm_hash!r}"
                            )
                        mgr.allocate(action.request, action.input_id)
                        self._embeds_by_hash[action.mm_hash] = action.num_embeds
                        remaining_budget -= action.num_embeds
                        output.scheduled_encoder_inputs.setdefault(
                            action.request.request_id, []
                        ).append(action.input_id)
                        num_scheduled_inputs += 1
                        num_output_tokens += action.num_embeds

        freed = mgr.get_freed_mm_hashes()
        if freed:
            for mm_hash in freed:
                self._embeds_by_hash.pop(mm_hash, None)
            output.free_encoder_mm_hashes = freed
        return num_scheduled_inputs, num_output_tokens

    def free_completed_inputs(self, request: LoopRequest) -> None:
        """Release cached encoder refs whose placeholder range is covered by committed tokens."""
        cached_ids = self.cache_manager.get_cached_input_ids(request)
        if not cached_ids:
            return
        committed = request.num_computed_tokens
        for input_id in list(cached_ids):
            pos = request.mm_features[input_id].mm_position
            if pos.offset + pos.length <= committed:
                self.cache_manager.free_encoder_input(request, input_id)

    def free_request(self, request: LoopRequest) -> None:
        """Release all encoder references held by `request` (preemption, abort, finish)."""
        if not self.cache_manager.get_cached_input_ids(request):
            return
        self.cache_manager.free(request)
        if self._dispatch is not None:
            self._rebuild_sim_from_manager()

    def has_pending_freed(self) -> bool:
        return bool(getattr(self.cache_manager, "freed", ()))

    def reset(self) -> None:
        self.cache_manager.reset()
        self._embeds_by_hash.clear()
        if self._dispatch is not None:
            self._dispatch = self._fresh_sim()
