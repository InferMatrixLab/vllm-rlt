"""Contracts for FULL prefill graphs. Capacities are physical, spans are live."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.config import PrefillCapacity
    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner


@dataclass(frozen=True, slots=True)
class CapacityVariant:
    """Keep capacity graphs distinct from same-width decode and verification."""

    capacity: PrefillCapacity
    operation: object


class CapacityPrefillPlan(Protocol):
    """One capture's metadata and borrowed views, valid for one KV allocation."""

    metadata: dict[str, Any]

    def persistent_storage(self) -> set[int]: ...

    def capture_scope(self, model: Any) -> AbstractContextManager[None]: ...

    def bind(
        self,
        batch: InputBatch,
        tables: tuple[torch.Tensor, ...],
        slots: torch.Tensor,
        groups: list[list[AttentionGroup]],
        cache: KVCacheConfig,
        *,
        build: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Bind live views or call build() for the native FULL metadata."""
        ...


@dataclass(frozen=True, slots=True)
class PrefillPolicy:
    """Choose among compatible captures in ascending physical token order."""

    max_padding_ratio: int = 2
    prefer_smaller_piecewise: bool = True

    def __post_init__(self) -> None:
        if type(self.max_padding_ratio) is not int or self.max_padding_ratio < 1:
            raise ValueError("max_padding_ratio must be a positive integer")
        if type(self.prefer_smaller_piecewise) is not bool:
            raise ValueError("prefer_smaller_piecewise must be a boolean")

    def select(
        self,
        capacities: tuple[PrefillCapacity, ...],
        *,
        tokens: int,
        requests: int,
        piecewise_size: int | None,
    ) -> PrefillCapacity | None:
        limit = self.max_padding_ratio * tokens
        if self.prefer_smaller_piecewise and piecewise_size is not None:
            limit = min(limit, piecewise_size)
        for capacity in capacities:
            if capacity.tokens > limit:
                break
            if capacity.fits(tokens, requests):
                return capacity
        return None


class CapacityPrefill(Protocol):
    """Model extension. The policy must be constant for a capture's lifetime."""

    policy: PrefillPolicy = PrefillPolicy()

    def validate(
        self, runner: LoopModelRunner, capacities: tuple[PrefillCapacity, ...]
    ) -> tuple[str, ...]:
        """Report local restrictions before ranks vote on capture."""
        ...

    def supports_batch(self, spans: tuple[LoopSpan, ...]) -> bool:
        """Use only the shared schedule, never rank-local state."""
        ...

    def create_plan(
        self, runner: LoopModelRunner, capacity: PrefillCapacity, metadata: dict[str, Any]
    ) -> CapacityPrefillPlan: ...
