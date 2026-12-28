"""CUDA Graph capture capabilities and metadata rules for GLM-5.4."""

from __future__ import annotations

from typing import Any

from vllm_rlt.worker.cuda_graph import GraphMetadata, LoopGraphCapture, _FullGraphMetadata

_BUILDER_PERSISTENT_ATTRS: tuple[str, ...] = (
    # FlashMLASparseMetadataBuilder / SparseMLACommonMetadataBuilder
    "req_id_per_token_buffer",
    "topk_tokens_tensor",
    "max_model_len_tensor",
    "dummy_block_table",
    # DeepseekV32IndexerMetadataBuilder
    "decode_lens_buffer",
    "per_req_decode_lens_buffer",
    "decode_seq_lens_buffer",
    "expanded_block_table_buffer",
    "scheduler_metadata_buffer",
    "decode_indices_buffer",
    "global_decode_seq_lens_buffer",
    "compressed_slot_mapping_buffer",
    "expanded_seq_lens_buffer",
)

# Metadata fields whose presence makes FULL decode graph staging unsafe or
# requires dedicated non-BF16 staging not yet enabled.
_UNSUPPORTED_NON_NONE_ATTRS: tuple[str, ...] = (
    "prefill",
    "shardq",
    "fp8_extra_metadata",
    "wrapper",
)

# Structural scalar fields that control kernel dispatch/branching inside
# captured FULL decode graphs and must match capture time. Dynamic sequence
# length upper bounds (`max_seq_len`, `prefill_max_seq_len`,
# `prefill_total_seq_len`) and padded-decode uniformity flags
# (`requires_padding`, `decode_is_uniform`, which flip when trailing graph
# padding requests have decode_len=0 under write_max_decode_len=1) vary safely
# across decode replays, matching native vLLM `run_fullgraph`.
_STRUCTURAL_SCALAR_ATTRS: frozenset[str] = frozenset(
    {
        "num_actual_tokens",
        "num_reqs",
        "num_decodes",
        "num_decode_tokens",
        "num_prefills",
        "num_prefill_tokens",
        "block_size",
        "topk_start",
        "fp8_use_mixed_batch",
        "write_max_decode_len",
        "dcp_world_size",
        "cp_kv_cache_interleave_size",
    }
)


def _is_supported_glm_metadata_node(node: Any) -> bool:
    for forbidden in _UNSUPPORTED_NON_NONE_ATTRS:
        if getattr(node, forbidden, None) is not None:
            return False
    bank_sched = getattr(node, "bank_scheduler_metadata", None)
    return not (isinstance(bank_sched, dict) and bank_sched)


class GlmLoopGraphCapture(LoopGraphCapture):
    """Supply GLM-5.4 persistent builder buffers and FULL-decode metadata rules."""

    def __init__(self, *, disabled: bool = False) -> None:
        self.disabled = disabled
        self.supports_piecewise = not disabled
        self.builder_persistent_attrs = () if disabled else _BUILDER_PERSISTENT_ATTRS

    def full_metadata(
        self, metadata: dict[str, Any], persistent_storage: set[int]
    ) -> GraphMetadata | None:
        if self.disabled:
            return None
        return _FullGraphMetadata.try_create(
            metadata,
            persistent_storage,
            structural_scalars=_STRUCTURAL_SCALAR_ATTRS,
            node_validator=_is_supported_glm_metadata_node,
            reject_containers=True,
        )
