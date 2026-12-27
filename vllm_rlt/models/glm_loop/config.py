"""Stage slot helpers and boundary Top-K anchor resolution for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_rlt.core.loop_types import LoopOp

if TYPE_CHECKING:
    from typing import TypeAlias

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


@dataclass(frozen=True, slots=True)
class _FallbackGlmLoopLayout:
    """Stage boundaries for vLLM builds predating the common GLM layout module."""

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int

    @property
    def cycle_starts(self) -> tuple[int, ...]:
        return tuple(self.prelude_layers + i * self.loop_layers for i in range(self.cycles))

    @property
    def first_cycle_start(self) -> int:
        return self.prelude_layers

    @property
    def first_loop_end(self) -> int:
        return self.first_cycle_start + self.loop_layers

    @property
    def first_coda_slot(self) -> int:
        return self.first_cycle_start + self.loop_layers * self.cycles

    @property
    def physical_layers(self) -> int:
        return self.first_loop_end + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.first_coda_slot + self.coda_layers


if TYPE_CHECKING:
    GlmLoopGeometry: TypeAlias = GlmLoopLayout | _FallbackGlmLoopLayout


def resolve_rlt_glm_loop_layout(text_config: object) -> GlmLoopGeometry:
    """Use upstream geometry when available, requiring a nonempty Prelude and Coda."""
    try:
        from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
    except ModuleNotFoundError as exc:
        if exc.name not in (
            "vllm.models.glm_loop",
            "vllm.models.glm_loop.common",
            "vllm.models.glm_loop.common.layout",
        ):
            raise

        def dimension(name: str, minimum: int = 1) -> int:
            value = getattr(text_config, name, None)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid GLM-5.4 {name}={value!r}")
            return value

        geometry = _FallbackGlmLoopLayout(
            dimension("loop_prelude_layers"),
            dimension("loop_layers"),
            dimension("loop_cycles", 2),
            dimension("loop_coda_layers"),
        )
        # Expansion records the checkpoint depth before replacing num_hidden_layers
        # with the number of execution slots. Never expand the config a second time.
        physical = getattr(text_config, "loop_physical_num_hidden_layers", None)
        if physical is not None and physical != geometry.physical_layers:
            raise ValueError("GLM-5.4 loop_physical_num_hidden_layers disagrees with loop bounds")
        expected = geometry.physical_layers if physical is None else geometry.effective_layers
        if getattr(text_config, "num_hidden_layers", expected) != expected:
            raise ValueError(f"GLM-5.4 loop bounds require num_hidden_layers={expected}")
        return geometry

    return validate_rlt_glm_loop_layout(resolve_glm_loop_layout(text_config))


def slot_range_for_op(
    layout: GlmLoopGeometry,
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
    cycle0_slot_anchors: tuple[int, ...] = ()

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


def _find_anchor(pattern: str, slot: int) -> int:
    cursor = slot
    while cursor >= 0 and pattern[cursor] != "F":
        cursor -= 1
    if cursor < 0:
        raise ValueError(f"GLM-5.4 slot {slot} has no preceding 'F' Top-K anchor in pattern")
    return cursor


def resolve_boundary_topk_anchors(
    layout: GlmLoopGeometry,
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

    first = layout.first_cycle_start
    anchor = _find_anchor(pattern, first)
    prelude_to_core0 = anchor if anchor < first else None
    writers = []
    for slot in range(first, layout.first_loop_end):
        if pattern[slot] == "F":
            anchor = slot
        writers.append(anchor)
    cycle0_to_coda = (
        writers[-1] if layout.coda_layers > 0 and pattern[layout.first_coda_slot] != "F" else None
    )
    return GlmLoopTopkPlan(
        prelude_to_core0_anchor=prelude_to_core0,
        cycle0_anchors=tuple(dict.fromkeys(writers)),
        cycle0_to_coda_anchor=cycle0_to_coda,
        cycle0_slot_anchors=tuple(writers),
    )
