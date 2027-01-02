"""Huginn's per-request latent seed, staged on admission and gathered per row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.huginn.latent import latent_seed
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.loop_execution import (
    CachedAttnMetadataMixin,
    EarlyUvaReleaseMixin,
    loop_execution,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_rlt.worker.model_runner import LoopModelRunner


class _HuginnGraphCapture(LoopGraphCapture):
    """FULL decode graphs only: Huginn's layers have no breakable PIECEWISE form."""

    supports_piecewise = False


class HuginnModelState(EarlyUvaReleaseMixin, CachedAttnMetadataMixin, DefaultModelState):
    """Hand each PRELUDE the latent seed of every row."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        # One seed per request slot, and a fixed buffer of one seed per batch row.
        self.seeds = StagedWriteTensor(self.max_num_reqs, dtype=torch.int64, device=self.device)
        self._rows = torch.zeros(self.max_num_tokens, dtype=torch.int64, device=self.device)

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        return _HuginnGraphCapture()

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        seed = params.seed if params is not None else None
        self.seeds.stage_write_elem(req_index, latent_seed(new_req_data.req_id, seed))

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        self.seeds.apply_write()

    def _row_seeds(self, input_batch: InputBatch) -> torch.Tensor:
        """Return one seed per batch row, 0 for padding, in a buffer rewritten in place."""
        num_reqs, num_tokens = input_batch.num_reqs, input_batch.num_tokens
        slots = input_batch.idx_mapping[:num_reqs]
        if num_tokens != num_reqs:  # otherwise each request has exactly one row
            starts = input_batch.query_start_loc[: num_reqs + 1]
            lengths = (starts[1:] - starts[:-1]).long()
            slots = torch.repeat_interleave(slots, lengths, output_size=num_tokens)
        rows = self._rows[: input_batch.num_tokens_after_padding]
        torch.index_select(self.seeds.gpu, 0, slots, out=rows[:num_tokens])
        rows[num_tokens:] = 0
        return rows

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        step = loop_execution.get()
        seeds = None
        if step is None or step.op is LoopOp.PRELUDE:
            # Before super(), which releases the staged input buffers.
            seeds = self._row_seeds(input_batch)
        inputs = super().prepare_inputs(input_batch, req_states)
        if seeds is not None:
            inputs["latent_seeds"] = seeds
        return inputs
