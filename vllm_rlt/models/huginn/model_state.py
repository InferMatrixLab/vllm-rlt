"""Huginn's per-request latent seed, staged on admission and gathered per row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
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


class SlotSeeds:
    """One seed per request slot, and a fixed buffer of one seed per batch row.

    Admission writes the CPU copy; ``apply`` moves it to the device in stream order.
    The row buffer is rewritten in place, so its address never changes.
    """

    def __init__(self, max_reqs: int, max_tokens: int, device: torch.device) -> None:
        self._staged = torch.zeros(max_reqs, dtype=torch.int64, device="cpu")
        self._slots = torch.zeros(max_reqs, dtype=torch.int64, device=device)
        self._rows = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self._dirty = False

    def stage(self, slot: int, seed: int) -> None:
        self._staged[slot] = seed
        self._dirty = True

    def apply(self) -> None:
        if self._dirty:
            self._slots.copy_(self._staged)
            self._dirty = False

    def gather(
        self,
        slots: torch.Tensor,
        starts: torch.Tensor,
        num_tokens: int,
        num_padded: int,
    ) -> torch.Tensor:
        """Seeds of rows ``starts[i]:starts[i + 1]`` from slot ``slots[i]``; padding is 0."""
        lengths = (starts[1:] - starts[:-1]).long()
        self._rows[:num_tokens] = torch.repeat_interleave(
            self._slots[slots.long()], lengths, output_size=num_tokens
        )
        self._rows[num_tokens:num_padded] = 0
        return self._rows[:num_padded]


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
        self.seeds = SlotSeeds(self.max_num_reqs, self.max_num_tokens, self.device)

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> LoopGraphCapture:
        return _HuginnGraphCapture()

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        seed = params.seed if params is not None else None
        self.seeds.stage(req_index, latent_seed(new_req_data.req_id, seed))

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        self.seeds.apply()

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        step = loop_execution.get()
        seeds = None
        if step is None or step.op is LoopOp.PRELUDE:
            # Before super(), which releases the staged input buffers.
            seeds = self.seeds.gather(
                input_batch.idx_mapping[: input_batch.num_reqs],
                input_batch.query_start_loc[: input_batch.num_reqs + 1],
                input_batch.num_tokens,
                input_batch.num_tokens_after_padding,
            )
        inputs = super().prepare_inputs(input_batch, req_states)
        if seeds is not None:
            inputs["latent_seeds"] = seeds
        return inputs
