"""MRv2 metadata and embedding callbacks for staged Ascend GLM execution."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from vllm_rlt.config import AscendPrefillBucket
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import loop_execution
from vllm_rlt.worker.npu_graph import AscendStagePlan, LoopAscendModelStateMixin

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class LoopGlmAscendModelState(LoopAscendModelStateMixin, AscendModelState):
    """Leave MRoPE and both attention banks under the native runner's ownership."""

    def _prefill_view(self, batch: AscendInputBatch, slots: torch.Tensor) -> AscendInputBatch:
        """Give SFA a fixed causal suffix without advancing the live request.

        TND requires the last query offset to equal the physical token count.
        Keep offsets private to the bucket. Never change the offsets MRv2 uses
        for writing slots, computing positions, or sampling the last live row.
        """
        capacity = batch.num_tokens_after_padding
        requests = batch.num_reqs_after_padding
        padding = capacity - batch.num_tokens
        if padding < 0 or requests < 1 or slots.shape[1] != capacity:
            raise ValueError("Expected an Ascend prefill with bucket-sized slots")
        step = loop_execution.get()
        bucket = step.prefill_bucket if step is not None else None
        if bucket is None:
            # At capture there is no scheduler step. The dummy already has
            # its final TND layout, with one token per leading decode.
            decodes = int((batch.num_scheduled_tokens == 1).sum())
            bucket = AscendPrefillBucket(capacity, requests, decodes, batch.max_query_len)
        view = copy(batch)
        view.num_tokens = capacity
        view.max_query_len = bucket.max_query_len
        if len(batch.num_scheduled_tokens) < requests:
            self._append_prompt_rows(view, bucket, padding)
            # Only the private attention view contains the extra queries.
            # All physical padding slots are outside the live token prefix.
            slots[:, batch.num_tokens :].fill_(PAD_SLOT_ID)
            return view
        view.query_start_loc, view.seq_lens = self._prefill_lengths(batch, bucket, padding)
        if padding:
            view.query_start_loc_np = batch.query_start_loc_np.copy()
            view.query_start_loc_np[-1] = capacity
            view.seq_lens_np = batch.seq_lens_np[:requests].copy()
            view.seq_lens_np[-1] += padding
            view.seq_lens_cpu_upper_bound = batch.seq_lens_cpu_upper_bound.clone()
            view.seq_lens_cpu_upper_bound[-1] += padding
            view.num_scheduled_tokens = batch.num_scheduled_tokens.copy()
            view.num_scheduled_tokens[-1] += padding
            view.prefill_len_np = batch.prefill_len_np.copy()
            view.prefill_len_np[-1] += padding
            slots[:, batch.num_tokens :].fill_(PAD_SLOT_ID)
        return view

    def _append_prompt_rows(
        self, view: AscendInputBatch, bucket: AscendPrefillBucket, padding: int
    ) -> None:
        """Fill unused TND rows with independent queries against MRv2's null blocks."""
        live = len(view.num_scheduled_tokens)
        if not bucket.accepts_prompt_rows(
            live, bucket.tokens - padding, int(view.num_scheduled_tokens.max())
        ):
            raise ValueError("Invalid Ascend prefill row capacity")
        count = bucket.requests - live
        width, remainder = divmod(padding, count)
        tail = np.full(count, width, dtype=np.int32)
        if remainder:
            tail[-remainder:] += 1

        # All live queries start at zero. Do not enlarge the scheduler's request
        # count, query ends, sample indices or the seven per-request Top-K states.
        lengths = np.concatenate((view.num_scheduled_tokens, tail))
        offsets = np.empty(bucket.requests + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        view.num_scheduled_tokens = view.seq_lens_np = lengths
        view.seq_lens_cpu_upper_bound = torch.from_numpy(lengths)
        view.query_start_loc_np = offsets
        view.prefill_len_np = np.concatenate((view.prefill_len_np, tail))
        view.is_prefilling_np = np.ones(bucket.requests, dtype=bool)
        view.prefill_runs_as_decode_np = None
        # Reuse the same addresses as capture. A fixed layout is already
        # initialized, while a ragged one needs this replay's actual offsets.
        view.query_start_loc, view.seq_lens = self._prefill_lengths(
            view, bucket, 0, padded_rows=True
        )

    def _prefill_lengths(
        self,
        batch: AscendInputBatch,
        bucket: AscendPrefillBucket,
        padding: int,
        *,
        padded_rows: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind device lengths without reading live contexts back to the host."""
        if not hasattr(self, "_bucket_lengths"):
            self._bucket_lengths: dict[tuple[int, int, int, int], torch.Tensor] = {}
        requests, decodes = bucket.requests, bucket.decodes
        key = bucket.tokens, requests, decodes, bucket.max_query_len
        if key not in self._bucket_lengths:
            storage = batch.query_start_loc.new_empty(2 * requests + 1)
            storage[requests : requests + 1].fill_(bucket.tokens)
            if bucket.fixed_offsets:
                # A single fresh prompt or a packed, fixed-width group.
                # Only ongoing decode contexts vary across replays.
                storage[:requests].copy_(
                    torch.from_numpy(batch.query_start_loc_np[:requests])
                    if padded_rows
                    else batch.query_start_loc[:requests]
                )
                storage[requests + 1 + decodes :].fill_(bucket.max_query_len)
            self._bucket_lengths[key] = storage
        storage = self._bucket_lengths[key]
        offsets, lengths = storage[: requests + 1], storage[requests + 1 :]
        if bucket.fixed_offsets:
            if decodes:
                lengths[:decodes].copy_(batch.seq_lens[:decodes])
        elif padded_rows:
            storage.copy_(
                torch.from_numpy(np.concatenate((batch.query_start_loc_np, batch.seq_lens_np))),
                non_blocking=True,
            )
        else:
            offsets[:-1].copy_(batch.query_start_loc[:requests])
            lengths.copy_(batch.seq_lens[:requests])
            if padding:
                lengths[-1:].add_(padding)
        return offsets, lengths

    def supports_graph_padding(self, runner: Any) -> bool:
        # SFA consumes persistent device tensors. Unlike Ouro's FIA backend,
        # it has no per-launch host length task to rebind.
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend

        backends = {g.backend for groups in runner.attn_groups for g in groups}
        return (
            not runner.model_config.enable_sleep_mode
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
            and bool(backends)
            and all(issubclass(b, (AscendSFABackend, AscendSFAIndexerBackend)) for b in backends)
        )

    def create_loop_graph_capture(
        self, runner: Any, *, has_prefill_shapes: bool
    ) -> AscendStagePlan:
        if has_prefill_shapes or not self.supports_graph_padding(runner):
            raise ValueError(
                "GLM Ascend stage graphs require SFA, native decode-only mode and no sleep mode"
            )
        outer = runner.get_model()
        return getattr(outer, "language_model", outer).model.decode_graph_plan()

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: AscendInputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is not None and step.op is not LoopOp.PRELUDE:
            return self.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)
