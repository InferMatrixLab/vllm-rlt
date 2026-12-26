"""Pure-Python stage layout and boundary Top-K anchor resolution for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass

from vllm_rlt.core.loop_types import LoopOp


@dataclass(frozen=True, slots=True)
class GlmLoopStageConfig:
    """Validated stage-slot geometry for a GLM-5.4 looped text backbone."""

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int
    loop_swa_window: int
    index_topk: int

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers + self.coda_layers

    @property
    def first_cycle_start(self) -> int:
        return self.prelude_layers

    @property
    def first_loop_end(self) -> int:
        return self.prelude_layers + self.loop_layers

    @property
    def first_coda_slot(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers

    def slot_range_for_op(self, op: LoopOp, depth: int = 0) -> tuple[int, int]:
        """Return the half-open effective slot interval `[start, end)` for one stage op."""
        if op is LoopOp.PRELUDE:
            return 0, self.prelude_layers
        if op is LoopOp.CORE:
            if not 0 <= depth < self.cycles:
                raise ValueError(
                    f"GLM loop CORE depth {depth} out of range for loop_cycles={self.cycles}"
                )
            start = self.prelude_layers + depth * self.loop_layers
            return start, start + self.loop_layers
        if op is LoopOp.CODA:
            return self.first_coda_slot, self.effective_layers
        raise ValueError(f"Unsupported GLM loop operation {op!r}")


@dataclass(frozen=True, slots=True)
class GlmLoopTopkPlan:
    """Logical Top-K anchors whose buffers must survive across stage boundaries."""

    prelude_to_core0_anchor: int | None
    cycle0_anchors: tuple[int, ...]
    cycle0_to_coda_anchor: int | None

    @property
    def all_boundary_anchors(self) -> tuple[int, ...]:
        anchors: list[int] = []
        if self.prelude_to_core0_anchor is not None:
            anchors.append(self.prelude_to_core0_anchor)
        for anchor in self.cycle0_anchors:
            if anchor not in anchors:
                anchors.append(anchor)
        if self.cycle0_to_coda_anchor is not None and self.cycle0_to_coda_anchor not in anchors:
            anchors.append(self.cycle0_to_coda_anchor)
        return tuple(anchors)

    def anchors_for_next_stage(self, op: LoopOp, depth: int, cycles: int) -> tuple[int, ...]:
        """Return anchor slot IDs that must be persisted after executing `(op, depth)`."""
        if op is LoopOp.PRELUDE:
            return (
                (self.prelude_to_core0_anchor,) if self.prelude_to_core0_anchor is not None else ()
            )
        if op is LoopOp.CORE:
            if depth + 1 < cycles:
                anchors = list(self.cycle0_anchors)
                if (
                    self.cycle0_to_coda_anchor is not None
                    and self.cycle0_to_coda_anchor not in anchors
                ):
                    anchors.append(self.cycle0_to_coda_anchor)
                return tuple(anchors)
            return (self.cycle0_to_coda_anchor,) if self.cycle0_to_coda_anchor is not None else ()
        return ()

    def anchors_consumed_by_stage(self, op: LoopOp, depth: int) -> tuple[int, ...]:
        """Return anchor slot IDs required in logical Top-K buffers before `(op, depth)`."""
        if op is LoopOp.CORE:
            if depth == 0:
                return (
                    (self.prelude_to_core0_anchor,)
                    if self.prelude_to_core0_anchor is not None
                    else ()
                )
            return self.cycle0_anchors
        if op is LoopOp.CODA:
            return (self.cycle0_to_coda_anchor,) if self.cycle0_to_coda_anchor is not None else ()
        return ()


def is_glm_loop_text_config(text_config: object) -> bool:
    """Return True when `text_config` describes a GLM-5.4 looped text model."""
    return getattr(text_config, "model_type", None) == "glm_loop_text"


def resolve_glm_loop_stage_config(text_config: object) -> GlmLoopStageConfig:
    """Validate and extract stage-slot geometry from a GLM-5.4 HF text config."""
    prelude = getattr(text_config, "loop_prelude_layers", None)
    loop_layers = getattr(text_config, "loop_layers", None)
    cycles = getattr(text_config, "loop_cycles", None)
    coda = getattr(text_config, "loop_coda_layers", None)
    swa_window = getattr(text_config, "loop_swa_window", None)
    index_topk = getattr(text_config, "index_topk", None)

    if not (isinstance(prelude, int) and prelude > 0):
        raise ValueError(
            f"vLLM-RLT GLM-5.4 stage adapter requires loop_prelude_layers > 0, got {prelude!r}"
        )
    if not (isinstance(loop_layers, int) and loop_layers > 0):
        raise ValueError(f"loop_layers must be an int > 0, got {loop_layers!r}")
    if not (isinstance(cycles, int) and cycles >= 2):
        raise ValueError(f"loop_cycles must be an int >= 2, got {cycles!r}")
    if not (isinstance(coda, int) and coda > 0):
        raise ValueError(
            f"vLLM-RLT GLM-5.4 stage adapter requires loop_coda_layers > 0, got {coda!r}"
        )
    if not (isinstance(swa_window, int) and swa_window > 0):
        raise ValueError(f"loop_swa_window must be an int > 0, got {swa_window!r}")
    if not (isinstance(index_topk, int) and index_topk > 0):
        raise ValueError(f"index_topk must be an int > 0, got {index_topk!r}")

    return GlmLoopStageConfig(
        prelude_layers=prelude,
        loop_layers=loop_layers,
        cycles=cycles,
        coda_layers=coda,
        loop_swa_window=swa_window,
        index_topk=index_topk,
    )


def _find_anchor(pattern: str, slot: int) -> int:
    cursor = slot
    while cursor >= 0 and pattern[cursor] != "F":
        cursor -= 1
    if cursor < 0:
        raise ValueError(f"GLM-5.4 slot {slot} has no preceding 'F' Top-K anchor in pattern")
    return cursor


def resolve_boundary_topk_anchors(
    stage_cfg: GlmLoopStageConfig,
    pattern: str | None,
) -> GlmLoopTopkPlan:
    """Resolve which Top-K anchor slots cross stage boundaries for `pattern`.

    On GLM-5.4 (`P=26, L=28, K=2, C=24`), slot 26 and slot 82 are both 'F', so
    `prelude_to_core0_anchor` and `cycle0_to_coda_anchor` are `None` and only
    the 7 cycle-0 anchors `(26, 30, 34, 38, 42, 46, 50)` cross `CORE[0] -> CORE[1]`.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            f"GLM-5.4 index_topk_pattern must be a string, got {type(pattern).__name__}"
        )
    if len(pattern) != stage_cfg.effective_layers:
        raise ValueError(
            f"index_topk_pattern length {len(pattern)} does not match "
            f"effective_layers={stage_cfg.effective_layers}"
        )

    prelude_to_core0: int | None = None
    if stage_cfg.prelude_layers > 0 and pattern[stage_cfg.first_cycle_start] != "F":
        prelude_to_core0 = _find_anchor(pattern, stage_cfg.first_cycle_start)

    cycle0_anchors: list[int] = []
    for slot in range(stage_cfg.first_cycle_start, stage_cfg.first_loop_end):
        anchor = _find_anchor(pattern, slot)
        if anchor not in cycle0_anchors:
            cycle0_anchors.append(anchor)

    cycle0_to_coda: int | None = None
    if stage_cfg.coda_layers > 0 and pattern[stage_cfg.first_coda_slot] != "F":
        # Upstream `_GlmLoopSlotBuilder` restores cycle 0's final group on coda entry.
        cycle0_to_coda = _find_anchor(pattern, stage_cfg.first_loop_end - 1)

    return GlmLoopTopkPlan(
        prelude_to_core0_anchor=prelude_to_core0,
        cycle0_anchors=tuple(cycle0_anchors),
        cycle0_to_coda_anchor=cycle0_to_coda,
    )
