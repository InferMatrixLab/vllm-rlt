"""Stage slot helpers and boundary Top-K anchor resolution for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopOp

if TYPE_CHECKING:
    from vllm.models.glm_loop.common.layout import GlmLoopLayout


def validate_rlt_glm_loop_layout(layout: GlmLoopLayout) -> GlmLoopLayout:
    """Enforce RLT-only stage constraints on an upstream `GlmLoopLayout`."""
    if layout.prelude_layers <= 0:
        raise ValueError(
            "vLLM-RLT GLM-5.4 stage adapter requires loop_prelude_layers > 0, "
            f"got {layout.prelude_layers!r}"
        )
    if layout.coda_layers <= 0:
        raise ValueError(
            "vLLM-RLT GLM-5.4 stage adapter requires loop_coda_layers > 0, "
            f"got {layout.coda_layers!r}"
        )
    return layout


def resolve_rlt_glm_loop_layout(text_config: object) -> GlmLoopLayout:
    """Resolve upstream `GlmLoopLayout` and enforce nonempty Prelude and Coda."""
    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout

    return validate_rlt_glm_loop_layout(resolve_glm_loop_layout(text_config))


def slot_range_for_op(
    layout: GlmLoopLayout,
    op: LoopOp,
    depth: int = 0,
) -> tuple[int, int]:
    """Return the half-open effective slot interval `[start, end)` for one stage op."""
    if op is LoopOp.PRELUDE:
        return 0, layout.prelude_layers
    if op is LoopOp.CORE:
        if not 0 <= depth < layout.cycles:
            raise ValueError(
                f"GLM loop CORE depth {depth} out of range for loop_cycles={layout.cycles}"
            )
        start = layout.cycle_starts[depth]
        return start, start + layout.loop_layers
    if op is LoopOp.CODA:
        return layout.first_coda_slot, layout.effective_layers
    raise ValueError(f"Unsupported GLM loop operation {op!r}")


@dataclass(frozen=True, slots=True)
class GlmLoopTopkPlan:
    """Logical Top-K anchors whose buffers must survive across stage boundaries."""

    prelude_to_core0_anchor: int | None
    cycle0_anchors: tuple[int, ...]
    cycle0_to_coda_anchor: int | None

    def anchors_for_next_stage(self, op: LoopOp, depth: int, cycles: int) -> tuple[int, ...]:
        """Return anchor slot IDs that must be persisted after executing `(op, depth)`."""
        if op is LoopOp.PRELUDE:
            return (
                (self.prelude_to_core0_anchor,) if self.prelude_to_core0_anchor is not None else ()
            )
        if op is LoopOp.CORE:
            if depth + 1 < cycles:
                return self.cycle0_anchors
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


def is_glm_loop_multimodal_model_config(model_config: object) -> bool:
    """Return True when `model_config` enables multimodal inputs on GLM-5.4 conditional gen."""
    if not bool(getattr(model_config, "supports_multimodal_inputs", False)):
        return False
    if not is_glm_loop_text_config(getattr(model_config, "hf_text_config", None)):
        return False
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or getattr(
        model_config, "architectures", None
    )
    return not (architectures and "GlmLoopForConditionalGeneration" not in architectures)


def _find_anchor(pattern: str, slot: int) -> int:
    cursor = slot
    while cursor >= 0 and pattern[cursor] != "F":
        cursor -= 1
    if cursor < 0:
        raise ValueError(f"GLM-5.4 slot {slot} has no preceding 'F' Top-K anchor in pattern")
    return cursor


def resolve_boundary_topk_anchors(
    layout: GlmLoopLayout,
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
    if len(pattern) != layout.effective_layers:
        raise ValueError(
            f"index_topk_pattern length {len(pattern)} does not match "
            f"effective_layers={layout.effective_layers}"
        )

    prelude_to_core0: int | None = None
    if layout.prelude_layers > 0 and pattern[layout.first_cycle_start] != "F":
        prelude_to_core0 = _find_anchor(pattern, layout.first_cycle_start)

    cycle0_anchors: list[int] = []
    for slot in range(layout.first_cycle_start, layout.first_loop_end):
        anchor = _find_anchor(pattern, slot)
        if anchor not in cycle0_anchors:
            cycle0_anchors.append(anchor)

    cycle0_to_coda: int | None = None
    if layout.coda_layers > 0 and pattern[layout.first_coda_slot] != "F":
        # Upstream `_GlmLoopSlotBuilder` restores cycle 0's final group on coda entry.
        cycle0_to_coda = _find_anchor(pattern, layout.first_loop_end - 1)

    return GlmLoopTopkPlan(
        prelude_to_core0_anchor=prelude_to_core0,
        cycle0_anchors=tuple(cycle0_anchors),
        cycle0_to_coda_anchor=cycle0_to_coda,
    )
