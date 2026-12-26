"""GLM-5.4 loop-stage adapter for vLLM-RLT."""

from vllm_rlt.models.glm_loop.config import (
    GlmLoopTopkPlan,
    is_glm_loop_text_config,
    resolve_boundary_topk_anchors,
    resolve_rlt_glm_loop_layout,
    slot_range_for_op,
    validate_rlt_glm_loop_layout,
)

__all__ = [
    "GlmLoopTopkPlan",
    "is_glm_loop_text_config",
    "resolve_boundary_topk_anchors",
    "resolve_rlt_glm_loop_layout",
    "slot_range_for_op",
    "validate_rlt_glm_loop_layout",
]
