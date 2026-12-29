"""TP-stable selection and native MRv2 metadata for Ascend prefill graphs."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from operator import attrgetter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_rlt.config import AscendPrefillBucket, LoopRuntimeConfig

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    from vllm_rlt.core.loop_types import LoopSpan


def capture_plan(
    config: Any, runner: Any
) -> tuple[tuple[AscendPrefillBucket, ...], tuple[int, ...]]:
    """Validate the opt-in layouts before the TP plan vote."""
    options = LoopRuntimeConfig.from_additional_config(getattr(config, "additional_config", None))
    buckets: tuple[AscendPrefillBucket, ...]
    if options.ascend_prefill_tokens is not None:
        buckets = (AscendPrefillBucket(options.ascend_prefill_tokens),)
    else:
        layouts = list(options.ascend_prefill_layouts)
        layouts.extend(AscendPrefillBucket(n) for n in options.ascend_prefill_buckets)
        buckets = tuple(sorted(layouts))
    for bucket in buckets:
        scheduler = config.scheduler_config
        if (
            bucket.max_query_len > runner.model_config.max_model_len
            or bucket.tokens > scheduler.max_num_batched_tokens
            or bucket.requests > scheduler.max_num_seqs
        ):
            raise ValueError(f"Ascend prefill {bucket} exceeds the model or batch limit")
        if bucket.decodes and not scheduler.enable_chunked_prefill:
            raise ValueError("Mixed Ascend buckets require chunked prefill")
    pages: tuple[int, ...] = ()
    if buckets and options.ascend_prefill_tokens is None:
        pages = tuple(sorted(set(runner.block_tables.block_sizes)))
        if not pages or pages[0] < 1:
            raise ValueError("Expected positive KV page sizes")
    return buckets, pages


class PrefillPlan:
    """Route fresh prompts to the smallest safe physical token capacity.

    The multi-prompt policy never changes single-query or mixed dispatch.
    Disabling it requires both the row and token counts to match exactly
    for packed prompts. Captured bucket identities stay unchanged.
    """

    def __init__(
        self,
        buckets: tuple[AscendPrefillBucket, ...],
        *,
        allow_row_padding: bool = True,
        allow_multi_padding: bool = True,
    ):
        self.buckets = tuple(sorted(buckets))
        self.enabled = frozenset(buckets)
        self.allow_multi_padding = allow_multi_padding
        self._capacities = (
            tuple(b for b in self.buckets if b.pad_rows)
            if allow_multi_padding and allow_row_padding
            else ()
        )
        self._splits: dict[tuple[int, int], list[AscendPrefillBucket]] = {}
        for bucket in self.buckets:
            self._splits.setdefault((bucket.requests, bucket.decodes), []).append(bucket)

    def resolve(
        self, spans: tuple[LoopSpan, ...], pages: tuple[int, ...]
    ) -> tuple[AscendPrefillBucket | None, str]:
        """Decide only from shared spans, before committing to TP collectives."""
        if not self.buckets:
            return None, "disabled"
        decodes = tokens = longest = 0
        seen: set[str] = set()
        for span in spans:
            if span.request_id in seen:
                return None, "duplicate"
            seen.add(span.request_id)
            tokens += span.token_count
            if span.prefill:
                if span.token_start:
                    return None, "continuation"
                if span.token_count < 2:
                    return None, "short_query"
                longest = max(longest, span.token_count)
            elif span.token_count == 1 and span.token_start > 0:
                decodes += 1
            else:
                return None, "decode_shape"

        rows = len(spans)
        bucket, reason = self._same_split(rows, decodes, tokens, longest, pages)
        if rows < 2 or decodes or reason == "exact" or not pages or not self._capacities:
            return bucket, reason
        # Prefer the live split on ties. An entirely separate, smaller
        # physical layout can still cost fewer tokens than a causal suffix.
        page = min(pages)
        for capacity in self._capacities:
            if bucket is not None and capacity.tokens >= bucket.tokens:
                break
            if capacity.accepts_prompt_rows(rows, tokens, longest) and (
                capacity.tokens - tokens <= (capacity.requests - rows) * page
            ):
                return capacity, "row_padded"
        return bucket, reason

    def _same_split(
        self, rows: int, decodes: int, tokens: int, longest: int, pages: tuple[int, ...]
    ) -> tuple[AscendPrefillBucket | None, str]:
        choices = self._splits.get((rows, decodes))
        if not choices:
            return None, "row_split"
        index = bisect_left(choices, tokens, key=attrgetter("tokens"))
        if index == len(choices):
            return None, "capacity"
        for i in range(index, len(choices)):
            bucket = choices[i]
            padding = bucket.tokens - tokens
            # Only the last (longest) causal query can grow. Larger buckets
            # may relax the query bound but cannot repair a page crossing.
            if padding:
                if not self.allow_multi_padding and rows > 1 and not decodes:
                    return None, "exact_only"
                if bucket.requests > 1 and padding > tokens:
                    return None, "padding"
                if not pages or any(
                    (longest - 1) // p != (longest + padding - 1) // p for p in pages
                ):
                    return None, "page"
            if longest + padding <= bucket.max_query_len:
                return bucket, "padded" if padding else "exact"
        return None, "query_limit"


def prepare_capture_layout(batch: AscendInputBatch, bucket: AscendPrefillBucket) -> None:
    """Turn Ascend's uniform decode dummy into a valid ragged TND batch."""
    from vllm_ascend.attention.attention_v1 import AscendAttentionState
    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    d = bucket.decodes
    prompts = bucket.requests - d
    length, remainder = divmod(bucket.tokens - d, prompts)
    counts = batch.num_scheduled_tokens
    counts[:d] = 1
    counts[d:] = length
    if remainder:
        counts[-remainder:] += 1

    # Give each dummy decode a non-empty context. All writes use dummy slots.
    batch.num_computed_tokens_np[:d] = 1
    batch.prefill_len_np[:] = counts
    batch.num_computed_prefill_tokens_np[:d] = 1
    batch.is_prefilling_np[:] = True
    batch.is_prefilling_np[:d] = False
    batch.has_prefill = True
    batch.decode_graph_eligible = False
    batch.attn_state = (
        AscendAttentionState.ChunkedPrefill if d else AscendAttentionState.PrefillNoCache
    )
    offsets = batch.query_start_loc_np
    np.cumsum(counts, out=offsets[1:])
    batch.query_start_loc.copy_(torch.from_numpy(offsets))
    batch.logits_indices.copy_(batch.query_start_loc[1:] - 1)
    lens = batch.seq_lens_cpu_upper_bound
    lens.copy_(torch.from_numpy(counts))
    if d:
        lens[:d] += 1
    batch.seq_lens_np[: bucket.requests] = lens.numpy()
    batch.seq_lens.copy_(lens)
    positions = np.arange(bucket.tokens, dtype=np.int64) - np.repeat(offsets[:-1], counts)
    positions[:d] = 1
    batch.positions.copy_(torch.from_numpy(positions))
    update_cos_sin(batch.positions)


@dataclass(frozen=True, slots=True)
class PrefillBinding:
    """A captured group's scalar split and borrowed SFA/indexer buffers."""

    layer: str
    decodes: int
    buffers: tuple[tuple[str, torch.Tensor], ...]

    def check(self, metadata: dict[str, Any], tokens: int) -> None:
        item = metadata[self.layer]
        if item.num_actual_tokens != tokens or item.num_decode_tokens != self.decodes:
            raise RuntimeError(f"Ascend prefill split changed for {self.layer}")
        for name, captured in self.buffers:
            current = getattr(item, name, None)
            if (
                current is None
                or current.data_ptr() != captured.data_ptr()
                or current.shape != captured.shape
                or current.stride() != captured.stride()
                or current.dtype != captured.dtype
                or current.device != captured.device
            ):
                raise RuntimeError(f"Incompatible prefill graph metadata for {self.layer}.{name}")


def capture_bindings(
    metadata: dict[str, Any], bucket: AscendPrefillBucket
) -> tuple[PrefillBinding, ...]:
    """Pin one binding per distinct builder, never one per decoder layer."""
    groups: set[int] = set()
    bindings = []
    for layer, item in metadata.items():
        if id(item) in groups:
            continue
        groups.add(id(item))
        # On a single TP group the int8 indexer can leave its optional decode
        # counter at zero. SFA always splits the live query offsets.
        allowed = (
            (bucket.decodes, 0) if hasattr(item, "actual_seq_lengths_query") else (bucket.decodes,)
        )
        if item.num_actual_tokens != bucket.tokens or item.num_decode_tokens not in allowed:
            raise ValueError(f"Unexpected Ascend prefill split for {layer}")
        names = (
            "block_table",
            "slot_mapping",
            "cache_scatter_indices",
            "query_start_loc",
            "cum_query_lens",
            "actual_seq_lengths_query",
            "actual_seq_lengths_key",
            "seq_lens",
            "positions",
        )
        buffers = tuple(
            (name, tensor) for name in names if (tensor := getattr(item, name, None)) is not None
        )
        bindings.append(PrefillBinding(layer, item.num_decode_tokens, buffers))
    return tuple(bindings)
