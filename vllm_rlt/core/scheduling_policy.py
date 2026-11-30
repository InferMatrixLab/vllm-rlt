"""Request-phase selection and fairness state for loop-level scheduling."""

from enum import Enum, auto
from typing import TYPE_CHECKING

from vllm_rlt.config import SchedulerConfig, SpeculativeConfig
from vllm_rlt.request import RequestPhase

if TYPE_CHECKING:
    from vllm_rlt.core.scheduler import Scheduler, SchedulerOutput


class NoRefillPhase(Enum):
    FILL = auto()
    CORE = auto()
    CODA = auto()


class SchedulingPolicy:
    # Prompt phases supported by this policy also count against the decode bound.
    PREFILL_PHASES = (RequestPhase.PREFILL,)

    def __init__(self, config: SchedulerConfig):
        self.config = config
        self.prefill_batches_since_recurrent = 0

    @property
    def decode_due(self) -> bool:
        return self.prefill_batches_since_recurrent >= self.config.max_prefill_batches_before_decode

    def record_batch(self, phase: RequestPhase) -> None:
        """Count nonempty scheduled batches, not attempts or GPU completions."""
        if phase in self.PREFILL_PHASES:
            self.prefill_batches_since_recurrent += 1
        elif phase in (RequestPhase.RECURRENT, RequestPhase.SPECULATIVE):
            self.prefill_batches_since_recurrent = 0


class PromptOnlyPolicy(SchedulingPolicy):
    """Select prompt work only; resource ownership and execution stay shared."""

    def __init__(self, config, *, staged_prefill):
        super().__init__(config)
        self.PREFILL_PHASES = (
            (RequestPhase.PREFILLING_PRELUDE, RequestPhase.PREFILLING_RECURRENT)
            if staged_prefill
            else (RequestPhase.PREFILL,)
        )

    def schedule(self, scheduler, *, prefer_recurrent=False):
        scheduler._admit()
        for phase in self.PREFILL_PHASES:
            batch = scheduler.take_phases((phase,))
            if batch is not None:
                return batch
        return None


class RefillPolicy(SchedulingPolicy):
    def schedule(
        self, scheduler: "Scheduler", *, prefer_recurrent: bool = False
    ) -> "SchedulerOutput | None":
        # Give independent core work an overlap opportunity before refilling.
        if prefer_recurrent and scheduler.has_ready(RequestPhase.RECURRENT):
            return scheduler._take(RequestPhase.RECURRENT)
        if scheduler.has_ready(RequestPhase.PRELUDE):
            return scheduler._take(RequestPhase.PRELUDE)
        if scheduler.has_ready(RequestPhase.CODA) and (
            len(scheduler.queues[RequestPhase.CODA]) >= self.config.min_coda_batch_size
            or not scheduler.has_ready(RequestPhase.RECURRENT)
        ):
            return scheduler._take(RequestPhase.CODA)
        if self.decode_due and scheduler.has_ready(RequestPhase.RECURRENT):
            return scheduler._take(RequestPhase.RECURRENT)
        scheduler._admit()
        for phase in self.PREFILL_PHASES:
            if scheduler.has_ready(phase):
                batch = scheduler._take(phase)
                if batch is not None or not self.config.adaptive_wavefront_prefill:
                    return batch
        # Admission can restore a snapshot directly to a boundary phase.
        if scheduler.has_ready(RequestPhase.PRELUDE):
            return scheduler._take(RequestPhase.PRELUDE)
        if scheduler.has_ready(RequestPhase.CODA) and (
            len(scheduler.queues[RequestPhase.CODA]) >= self.config.min_coda_batch_size
            or not scheduler.has_ready(RequestPhase.RECURRENT)
        ):
            return scheduler._take(RequestPhase.CODA)
        if scheduler.has_ready(RequestPhase.RECURRENT):
            return scheduler._take(RequestPhase.RECURRENT)
        return None


class NoRefillPolicy(SchedulingPolicy):
    def __init__(self, config: SchedulerConfig):
        super().__init__(config)
        self.phase = NoRefillPhase.FILL

    def schedule(
        self, scheduler: "Scheduler", *, prefer_recurrent: bool = False
    ) -> "SchedulerOutput | None":
        if self.phase == NoRefillPhase.CORE:
            if scheduler.has_ready(RequestPhase.RECURRENT):
                return scheduler._take(RequestPhase.RECURRENT)
            self.phase = NoRefillPhase.CODA
        if self.phase == NoRefillPhase.CODA:
            if scheduler.has_ready(RequestPhase.CODA):
                return scheduler._take(RequestPhase.CODA)
            self.phase = NoRefillPhase.FILL
        # Bound prefill runs so continuous arrivals cannot starve decode.
        if self.decode_due:
            if scheduler.has_ready(RequestPhase.PRELUDE):
                return scheduler._take(RequestPhase.PRELUDE)
            if scheduler.has_ready(RequestPhase.RECURRENT):
                self.phase = NoRefillPhase.CORE
                return scheduler._take(RequestPhase.RECURRENT)
        scheduler._admit()
        if scheduler.has_ready(RequestPhase.PREFILL):
            return scheduler._take(RequestPhase.PREFILL)
        if scheduler.has_ready(RequestPhase.CODA):  # First output after full-depth prompt prefill.
            return scheduler._take(RequestPhase.CODA)
        if scheduler.has_ready(RequestPhase.PRELUDE):
            return scheduler._take(RequestPhase.PRELUDE)
        if scheduler.has_ready(RequestPhase.RECURRENT):
            self.phase = NoRefillPhase.CORE
            return scheduler._take(RequestPhase.RECURRENT)
        return None


class SpeculativePolicy(SchedulingPolicy):
    """Schedule draft/verify rounds with independently chunked prompt work."""

    def __init__(self, config):
        super().__init__(config)
        self.PREFILL_PHASES = (
            (RequestPhase.PREFILLING_PRELUDE, RequestPhase.PREFILLING_RECURRENT)
            if requires_staged_prefill(config, produces_tokens=True)
            else (RequestPhase.PREFILL,)
        )

    def schedule(self, scheduler, *, prefer_recurrent=False):
        if scheduler.has_ready(RequestPhase.CODA):
            return scheduler._take(RequestPhase.CODA)
        if self.decode_due and scheduler.has_ready(RequestPhase.SPECULATIVE):
            return scheduler._take(RequestPhase.SPECULATIVE)
        scheduler._admit()
        # Admission can import a complete prompt directly into CODA.
        if scheduler.has_ready(RequestPhase.CODA):
            return scheduler._take(RequestPhase.CODA)
        for phase in self.PREFILL_PHASES:
            if scheduler.has_ready(phase):
                batch = scheduler._take(phase)
                if batch is not None or not self.config.adaptive_wavefront_prefill:
                    return batch
        if scheduler.has_ready(RequestPhase.SPECULATIVE):
            return scheduler._take(RequestPhase.SPECULATIVE)
        return None


class MixedSpeculativePolicy(SpeculativePolicy):
    """Share a core visit while keeping bootstrap and round results independent."""

    def schedule(self, scheduler, *, prefer_recurrent=False):
        if scheduler.has_ready(RequestPhase.CODA):
            return scheduler._take(RequestPhase.CODA)
        scheduler._admit()
        if scheduler.has_ready(RequestPhase.CODA):
            return scheduler._take(RequestPhase.CODA)
        decode_ready = scheduler.has_ready(RequestPhase.SPECULATIVE)
        if decode_ready and scheduler.has_ready(RequestPhase.PREFILLING_RECURRENT):
            # Leave room for prompt rows even when all decode windows could
            # fill the batch. For a one-row budget, decode_due caps the prompt streak.
            budget = self.config.max_num_batched_tokens
            reserved = (
                int(not self.decode_due)
                if budget == 1
                else min(self.config.prefill_chunk_size, max(1, budget // 4))
            )
            batch = scheduler.take_phases(
                (RequestPhase.SPECULATIVE, RequestPhase.PREFILLING_RECURRENT),
                reserve_for_later=reserved,
            )
            if batch is not None:
                return batch
        if decode_ready and self.decode_due:
            batch = scheduler._take(RequestPhase.SPECULATIVE)
            if batch is not None:
                return batch
        for phase in self.PREFILL_PHASES:
            if scheduler.has_ready(phase):
                batch = scheduler._take(phase)
                if batch is not None:
                    return batch
        return scheduler._take(RequestPhase.SPECULATIVE) if decode_ready else None


class SplitPrefillPolicy(RefillPolicy):
    """Refill ordering for staged prompt work and recurrent depth boundaries."""

    PREFILL_PHASES = (RequestPhase.PREFILLING_PRELUDE, RequestPhase.PREFILLING_RECURRENT)


class MixedPolicy(SplitPrefillPolicy):
    """Choose compatible prompt/generation work; execution is policy-agnostic."""

    def schedule(self, scheduler, *, prefer_recurrent=False):
        if scheduler.has_ready(RequestPhase.RECURRENT) and scheduler.has_ready(
            RequestPhase.PREFILLING_RECURRENT
        ):
            return scheduler.take_phases(
                (RequestPhase.RECURRENT, RequestPhase.PREFILLING_RECURRENT)
            )
        if prefer_recurrent and scheduler.has_ready(RequestPhase.RECURRENT):
            return scheduler._take(RequestPhase.RECURRENT)
        # Prompt CODA consumes staged hidden rows without producing a token for
        # most rows. Pair it with ordinary decode CODA so one boundary call can
        # carry both sources and keep the token budget available for admission.
        if (
            RequestPhase.PREFILLING_CODA in self.PREFILL_PHASES
            and scheduler.has_ready(RequestPhase.CODA)
            and scheduler.has_ready(RequestPhase.PREFILLING_CODA)
        ):
            batch = scheduler.take_phases((RequestPhase.CODA, RequestPhase.PREFILLING_CODA))
            if batch is not None:
                return batch
        if (
            scheduler.has_ready(RequestPhase.PRELUDE)
            and scheduler.has_ready(RequestPhase.PREFILLING_PRELUDE)
        ):
            return scheduler.take_phases((RequestPhase.PRELUDE, RequestPhase.PREFILLING_PRELUDE))
        batch = super().schedule(scheduler, prefer_recurrent=prefer_recurrent)
        return batch


def create_scheduling_policy(
    scheduler_config: SchedulerConfig,
    speculative_config: SpeculativeConfig | None,
    *,
    produces_tokens: bool = True,
    mixed_speculative: bool = False,
) -> SchedulingPolicy:
    """Pick one policy; reject combinations no policy implements yet.

    Failing here keeps an unimplemented mode from silently changing
    semantics or returning an empty schedule forever.
    """
    staged_prefill = requires_staged_prefill(scheduler_config, produces_tokens=produces_tokens)

    # Prompt-only phases do not use prompt/generation interleaving rules.
    if not produces_tokens:
        return PromptOnlyPolicy(
            scheduler_config,
            staged_prefill=requires_staged_prefill(scheduler_config, produces_tokens=False),
        )

    # The remaining compatibility checks apply to generation scheduling.
    if scheduler_config.mode == "mixed":
        if speculative_config is not None:
            if not mixed_speculative or speculative_config.mode != "pipeline":
                raise ValueError("mixed scheduling requires a compatible speculative pipeline")
            return MixedSpeculativePolicy(scheduler_config)
    elif staged_prefill and speculative_config is None and scheduler_config.mode != "refill":
        raise ValueError("staged prefill currently implements refill or mixed scheduling")

    if scheduler_config.mode == "mixed":
        return MixedPolicy(scheduler_config)
    if speculative_config is not None:
        return SpeculativePolicy(scheduler_config)
    if staged_prefill:
        return SplitPrefillPolicy(scheduler_config)
    policy_cls = RefillPolicy if scheduler_config.mode == "refill" else NoRefillPolicy
    return policy_cls(scheduler_config)


def requires_staged_prefill(config: SchedulerConfig, *, produces_tokens: bool = True) -> bool:
    return config.wavefront_chunked_prefill or (produces_tokens and config.mode == "mixed")
