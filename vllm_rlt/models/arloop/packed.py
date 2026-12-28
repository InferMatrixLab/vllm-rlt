"""Single-traversal cross-depth CORE decode for ARLoop on Ascend."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from vllm_rlt.core.loop_types import LoopOp

from .attnres import attnres_route_torch
from .model_state import _ARLoopState, store_arloop_states

if TYPE_CHECKING:
    from vllm_rlt.worker.loop_execution import LoopExecution

    from .model import ARLoopBlock, LoopARLoopForCausalLM
    from .npu_graph import ARLoopAscendGraphManager


class ARLoopPackedDecode:
    """Select the residual schedule and logical KV pass independently for each row."""

    def __init__(self, model: LoopARLoopForCausalLM) -> None:
        from .npu_kv import AscendPackedKV

        self.model = model
        self.kv = AscendPackedKV(model)
        device = model.attnres_queries.device
        layers = model.config.physical_layers
        width = model.num_slots

        # The partial is always active. The closed prefix can grow between the
        # attention and MLP sublayers of a single physical block.
        masks = [
            [count <= slot < width - 1 for slot in range(width)] for count in model._num_blocks[:-1]
        ]
        self._inactive = torch.tensor(masks, dtype=torch.bool, device=device).view(
            -1, 2 * layers, width
        )

        # Map each destination slot to its old source. Source W is a zero
        # partial, so closing rows start their next block with only attn_out.
        sources = []
        for closes, write in zip(model._closes_block, model._write_slots, strict=True):
            row = list(range(width))
            if write > 0:
                row[write] = width - 1
            elif write == -1:
                row[1:-1] = row[2:]
            if closes:
                row[-1] = width
            sources.append(row)
        self._sources = torch.tensor(sources, dtype=torch.long, device=device).view(
            -1, layers, width
        )
        self._may_close = tuple(any(model._closes_block[i::layers]) for i in range(layers))

    def compute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        depths: torch.Tensor,
        slots: torch.Tensor,
        ve: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The fixed-shape tensor body shared by eager execution and ACLGraph."""
        model = self.model
        entry = depths == 0
        # Continuing rows do not own an input token. Never look up their IDs.
        initial, values = model._init_entry_state(input_ids.masked_fill(~entry, 0))
        slots = torch.where(entry[:, None, None], initial, slots)
        ve = torch.where(entry[:, None], values, ve)
        positions = positions.long()
        route = self.kv.route(depths)
        inactive = self._inactive.index_select(0, depths)
        sources = self._sources.index_select(0, depths)
        offsets = depths * (2 * model.config.physical_layers)
        # Fold the per-sublayer key normalization into the queries in FP32 once,
        # before gathering rows. Avoid a second gather and cast at every sublayer.
        queries = model.attnres_queries.float() * model.attnres_norm_weights.float()

        def residual(sub: int, weight: torch.Tensor) -> torch.Tensor:
            indices = offsets + sub
            return attnres_route_torch(
                slots,
                queries.index_select(0, indices),
                None,
                model.num_slots - 1,
                model.config.rms_norm_eps,
                output_norm_weight=weight,
                inactive_mask=inactive[:, sub],
            )

        for i, raw_block in enumerate(cast(torch.nn.ModuleList, model.transformer["h"])):
            block = cast("ARLoopBlock", raw_block)
            h = residual(2 * i, block.attn_norm.weight)
            attn_out = block.attn(
                h,
                positions,
                model.cos_sin_cache,
                ve,
                None,
                model.qk_norm_weight,
                packed_route=route,
            )
            if self._may_close[i]:
                indices = sources[:, i, :, None].expand_as(slots)
                slots = torch.cat((slots, torch.zeros_like(slots[:, :1])), dim=1).gather(1, indices)
            slots[:, -1].add_(attn_out)
            h = residual(2 * i + 1, block.mlp_norm.weight)
            slots[:, -1].add_(block.mlp(h))

        # The runner selects terminal rows for logits in this same physical order.
        last = depths == model.config.loop_count - 1
        hidden = torch.where(last[:, None], model._finalize(slots), slots[:, -1])
        return hidden, slots, ve

    def run(
        self, step: LoopExecution, input_ids: torch.Tensor | None, positions: torch.Tensor
    ) -> torch.Tensor:
        """Exchange request states with both ordinary CORE and packed batches."""
        model = self.model
        spans = step.ordered_spans
        tokens = positions.shape[0]
        if (
            step.op is not LoopOp.CORE
            or not spans
            or tokens != len(spans)
            or len({span.request_id for span in spans}) != tokens
            or any(
                span.prefill
                or span.token_count != 1
                or not 0 <= span.depth < model.config.loop_count
                or span.check_exit
                or span.block_start is not None
                or span.input_token is not None
                or span.propose_draft
                or span.draft_coda
                for span in spans
            )
        ):
            raise ValueError("ARLoop packed decode requires one unpadded token per request")
        if input_ids is None:
            if any(span.depth == 0 for span in spans):
                raise ValueError("ARLoop requires input_ids at depth 0")
            input_ids = torch.zeros_like(positions)

        if step.prepared_batch is not None:
            step.prepared_batch.unpack_state()
        depths = torch.tensor(
            [span.depth for span in spans],
            dtype=torch.long,
            device="cpu",
            pin_memory=positions.device.type == "npu",
        ).to(positions.device, non_blocking=True)
        # Depth-zero rows need only a placeholder; compute replaces both tensors.
        entry = _ARLoopState(
            model._get_scratch_slots(1, positions), model._get_scratch_ve(1, positions)
        )
        slots, ve = model._pop_core_states(step, tokens, entry=entry)
        manager = cast("ARLoopAscendGraphManager | None", step.cudagraph_manager)
        replay = manager is not None and manager.can_replay_packed(step, tokens)
        args = (input_ids, positions, depths, slots, ve)
        if replay:
            assert manager is not None
            hidden, slots, ve = manager.run_packed(step, *args)
        else:
            hidden, slots, ve = self.compute(*args)
        store_arloop_states(
            step.states_by_request,
            spans,
            slots,
            ve,
            clone=replay,
            terminal_depth=model.config.loop_count - 1,
        )
        return hidden.clone() if replay else hidden
