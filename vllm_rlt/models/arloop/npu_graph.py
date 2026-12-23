"""Per-depth and packed Ascend ACLGraphs for fixed-depth ARLoop decoding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import build_slot_mappings_by_layer

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop_types import LoopLayout, LoopOp
from vllm_rlt.worker import npu_graph as acl
from vllm_rlt.worker.loop_execution import LoopExecution

logger = init_logger("vllm.rlt.arloop")


@dataclass(slots=True)
class _Inputs:
    input_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    ve: torch.Tensor


@dataclass(slots=True)
class _PackedGraph:
    inputs: _Inputs
    depths: torch.Tensor
    kv: Any
    routing: tuple[torch.Tensor, torch.Tensor]
    entry: acl._AscendGraphEntry
    slots_out: torch.Tensor
    ve_out: torch.Tensor


class ARLoopAscendGraphManager(acl.LoopAscendGraphManager):
    """Capture exact-size decode batches. No Ouro fusion, KV backfill, or padding."""

    def __init__(self, config: VllmConfig, mode: CUDAGraphMode, update_stream: Any) -> None:
        super().__init__(config, mode, update_stream)
        self._inputs: dict[int, _Inputs] = {}
        self._packed: dict[int, _PackedGraph] = {}
        self._trace = LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], config.additional_config)
        ).trace_steps

    def discard_profile_captures(self) -> None:
        self._inputs.clear()
        self._packed.clear()
        super().discard_profile_captures()

    def get_padded_num_reqs(self, num_reqs: int, query_len: int = 1) -> int | None:
        # FULL attention metadata must match an exact single-token capture.
        if query_len != 1 or num_reqs not in self.full_decode_sizes:
            return None
        if all(self.has_graph(depth, num_reqs) for depth in range(self._num_loops)):
            return num_reqs
        return None

    def warmup(self, runner: Any, layout: LoopLayout, *, profile_only: bool = False) -> None:
        if not runner.model_state.create_loop_graph_capture(runner, has_prefill_shapes=False):
            self.warmed_up = not profile_only
            return
        self.graph_pool = acl._torch_npu().graph_pool_handle()
        self._num_loops = layout.num_loops
        self.warming_up = True
        try:
            for size in self.decode_sizes:
                try:
                    self._capture_batch(runner, size, profile_only)
                except RuntimeError as exc:
                    self._inputs.pop(size, None)
                    self._packed.pop(size, None)
                    for depth in range(self._num_loops):
                        self.graphs.pop((depth, size), None)
                    if not acl._is_stream_resource_capture_error(exc):
                        raise
                    logger.warning("ARLoop ACLGraph resource limit at batch=%d: %s", size, exc)
                    break
        finally:
            self.warming_up = False
        if not profile_only:
            self.full_decode_sizes = tuple(sorted(self._inputs))
            self.warmed_up = True
            logger.info(
                "ARLoop Ascend ACLGraph capture complete: %d per-depth, %d packed, batches=%s",
                len(self.graphs),
                len(self._packed),
                self.full_decode_sizes,
            )

    def _capture_batch(self, runner: Any, size: int, profile_only: bool) -> None:
        model = runner.get_model()
        batch = acl.AscendInputBatch.make_dummy(
            num_reqs=size, num_tokens=size, input_buffers=runner.input_buffers, max_query_len=1
        )
        tables, mappings = runner.prepare_dummy_attn(batch)
        by_layer = build_slot_mappings_by_layer(mappings, runner.kv_cache_config)
        metadata = runner.model_state.prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            tables,
            mappings,
            runner.attn_groups,
            runner.kv_cache_config,
            for_capture=True,
        )

        # Persistent graph inputs live outside the shared graph memory pool.
        buffers = _Inputs(
            batch.input_ids.clone(),
            batch.positions.clone(),
            model._get_scratch_slots(size, batch.positions),
            model._get_scratch_ve(size, batch.positions),
        )
        self._inputs[size] = buffers
        for depth in range(self._num_loops):
            fn = model._core_graph_fns[depth]
            args = (buffers.slots, buffers.ve, buffers.input_ids, buffers.positions)
            graph, output = self._capture_graph(partial(fn, *args), size, metadata, by_layer)
            self.graphs[(depth, size)] = acl._AscendGraphEntry(graph=graph, output=output)
            if self._trace:
                logger.info(
                    "rlt arloop aclgraph capture depth=%d batch=%d profile=%s",
                    depth,
                    size,
                    profile_only,
                )

        if size > 1 and model.can_pack_decode(runner.attn_groups):
            try:
                self._capture_packed(model.packed_decode, buffers, metadata, profile_only)
            except RuntimeError as exc:
                if not acl._is_stream_resource_capture_error(exc):
                    raise
                # Keep all successful ordinary captures. Mixed rows can still
                # execute together using the eager tensor body.
                logger.warning("ARLoop packed ACLGraph resource limit at batch=%d: %s", size, exc)

    def _capture_packed(
        self, packed: Any, buffers: _Inputs, metadata: dict[str, Any], profile_only: bool
    ) -> None:
        size = buffers.positions.shape[0]
        depths = torch.zeros_like(buffers.positions, dtype=torch.long)
        routed = packed.kv.routed(metadata, depths)
        meta = next(iter(routed.values()))
        routing = (meta.block_tables, meta.slot_mapping)
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def forward() -> torch.Tensor:
            nonlocal outputs
            outputs = packed.compute(
                buffers.input_ids, buffers.positions, depths, buffers.slots, buffers.ve
            )
            return outputs[0]

        graph, hidden = self._capture_graph(
            forward, size, routed, dict.fromkeys(routed, meta.slot_mapping)
        )
        assert outputs is not None
        self._packed[size] = _PackedGraph(
            buffers,
            depths,
            packed.kv,
            routing,
            acl._AscendGraphEntry(graph=graph, output=hidden),
            outputs[1],
            outputs[2],
        )
        if self._trace:
            logger.info("rlt arloop packed capture batch=%d profile=%s", size, profile_only)

    def can_replay_packed(self, step: LoopExecution, tokens: int) -> bool:
        return (
            step.packed_core
            and step.op is LoopOp.CORE
            and not step.explicit_positions
            and step.cudagraph_mode_override is CUDAGraphMode.FULL
            and tokens == len(step.ordered_spans)
            and tokens in self._packed
        )

    def run_packed(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        depths: torch.Tensor,
        slots: torch.Tensor,
        ve: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = positions.shape[0]
        graph = self._packed[size]
        buffers = graph.inputs
        buffers.input_ids.copy_(input_ids)
        buffers.positions.copy_(positions)
        buffers.slots.copy_(slots)
        buffers.ve.copy_(ve)
        graph.depths.copy_(depths)
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            raise ValueError("ARLoop packed replay requires one attention group")
        # Both the captured cache writer and the updatable attention task must
        # use the same routed pages, with this step's live sequence lengths.
        routed = graph.kv.routed(metadata, graph.depths, buffers=graph.routing)
        self._replay_updatable(graph.entry, routed)
        if self._trace:
            logger.info(
                "rlt arloop packed replay batch=%d depths=%s request_ids=%s",
                size,
                [span.depth for span in step.ordered_spans],
                [span.request_id for span in step.ordered_spans],
            )
        return graph.entry.output, graph.slots_out, graph.ve_out

    def mode_for(self, step: LoopExecution) -> CUDAGraphMode:
        spans = step.ordered_spans
        depth = spans[0].depth
        if (
            step.cudagraph_mode_override is CUDAGraphMode.FULL
            and step.op is LoopOp.CORE
            and not step.explicit_positions
            and self.get_padded_num_reqs(len(spans)) is not None
            and depth < self._num_loops
            and all(
                span.depth == depth
                and not span.prefill
                and span.token_count == 1
                and not span.check_exit
                and span.block_start is None
                and span.input_token is None
                for span in spans
            )
        ):
            return CUDAGraphMode.FULL
        if self._trace:
            reason = "prefill" if any(span.prefill for span in spans) else "ineligible"
            logger.info(
                "rlt arloop aclgraph eager depth=%d batch=%d request_ids=%s reason=%s",
                depth,
                len(spans),
                [s.request_id for s in spans],
                reason,
            )
        return CUDAGraphMode.NONE

    def run(
        self,
        key: tuple[str, int],
        step: LoopExecution,
        fn: Any,
        slots: torch.Tensor,
        ve: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        """Replay the single CORE depth chosen by the loop scheduler."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            raise ValueError("ARLoop ACLGraph replay does not support microbatched attention")
        depth = key[1]
        size = positions.shape[0]
        buffers = self._inputs[size]
        buffers.positions.copy_(positions)
        if depth == 0:
            assert input_ids is not None
            buffers.input_ids.copy_(input_ids)
        else:
            assert ve is not None
            if slots is not buffers.slots:
                buffers.slots.copy_(slots)
            if ve is not buffers.ve:
                buffers.ve.copy_(ve)
        entry = self.graphs[(depth, size)]
        self._replay_updatable(entry, metadata)
        if self._trace:
            logger.info(
                "rlt arloop aclgraph replay depth=%d batch=%d request_ids=%s",
                depth,
                size,
                [s.request_id for s in step.ordered_spans],
            )
        # The shared adapter clones graph-backed views on unpack or when storing
        # per-request state. A live PreparedBatch can reuse the captured buffers.
        if depth + 1 < self._num_loops:
            step.graph_stack = buffers.slots
            return entry.output, None
        return entry.output.clone(), None
