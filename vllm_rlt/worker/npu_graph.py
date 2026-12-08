"""Ascend NPU FULL ACLGraph manager and model state for loop execution."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import build_slot_mappings_by_layer

from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.worker.loop_execution import loop_execution

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.utils import AttentionGroup
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.compilation.acl_graph import _is_stream_resource_capture_error
    from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph
    from vllm_ascend.utils import use_updatable_graph
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_states.default import AscendModelState
    from vllm_ascend.worker.v2.utils import communicator_switch
else:
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.compilation.acl_graph import _is_stream_resource_capture_error
        from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph
        from vllm_ascend.utils import use_updatable_graph
        from vllm_ascend.worker.v2.input_batch import AscendInputBatch
        from vllm_ascend.worker.v2.model_states.default import AscendModelState
        from vllm_ascend.worker.v2.utils import communicator_switch
    except ImportError:
        _EXTRA_CTX = None
        _is_stream_resource_capture_error = None
        ContextSource = None
        UpdatableGraph = None
        use_updatable_graph = None
        AscendInputBatch = None
        AscendModelState = object
        communicator_switch = None

logger = init_logger("vllm.rlt.npu_graph")


def _torch_npu() -> Any:
    return getattr(torch, "npu")


class LoopOuroAscendModelState(AscendModelState):
    """Ascend model state reusing per-step metadata and enforcing FULL decode capture."""

    def create_loop_graph_capture(self, runner: Any, *, has_prefill_shapes: bool) -> bool | None:
        del has_prefill_shapes
        config = self.vllm_config
        if (
            runner.device.type != "npu"
            or runner.parallel_config.world_size != 1
            or runner.pcp_manager is not None
            or runner.dcp_size != 1
            or runner.ubatch_runner is not None
            or config.kv_transfer_config is not None
            or config.speculative_config is not None
            or config.lora_config is not None
            or self.model_config.enable_sleep_mode
            or getattr(self.model_config, "rswa_window", None) is not None
            or not all(
                use_updatable_graph(group.backend)
                for groups in runner.attn_groups
                for group in groups
            )
        ):
            logger.warning("Ouro runs decode eagerly on Ascend for this configuration")
            return None
        return True

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        step = loop_execution.get()
        if (
            step is not None
            and not for_capture
            and step.prepared_batch is not None
            and step.prepared_batch.attn_metadata is not None
        ):
            self.attn_metadata = cast(dict[str, Any], step.prepared_batch.attn_metadata)
            return self.attn_metadata
        if step is not None and step.cudagraph_mode_override is CUDAGraphMode.FULL:
            cudagraph_mode = CUDAGraphMode.FULL
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if step is not None and not for_capture and step.prepared_batch is not None:
            step.prepared_batch.attn_metadata = attn_metadata
        return attn_metadata


@dataclass(slots=True)
class _AscendGraphEntry:
    graph: UpdatableGraph
    output: torch.Tensor
    hidden_in: torch.Tensor | None = None
    k_out: torch.Tensor | None = None
    v_out: torch.Tensor | None = None
    gate_out: torch.Tensor | None = None


class LoopAscendGraphManager:
    """Capture and replay fused and per-depth FULL ACLGraphs for Ouro decode."""

    def __init__(self, config: VllmConfig, mode: CUDAGraphMode, update_stream: Any) -> None:
        self.config = config
        self.mode = mode
        self.update_stream = update_stream
        compilation = config.compilation_config
        scheduler = config.scheduler_config
        raw_sizes = (
            compilation.decode_cudagraph_capture_request_sizes
            or compilation.cudagraph_capture_sizes
            or ()
        )
        max_decode_cap = (
            getattr(compilation, "max_decode_cudagraph_capture_requests", None)
            or compilation.max_cudagraph_capture_size
            or scheduler.max_num_seqs
        )
        limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens, max_decode_cap)
        self.decode_sizes: tuple[int, ...] = (
            tuple(sorted({int(s) for s in raw_sizes if 0 < int(s) <= limit}))
            if mode.decode_mode() is CUDAGraphMode.FULL
            else ()
        )
        self.sizes: frozenset[int] = frozenset(self.decode_sizes)
        self.full_decode_sizes: tuple[int, ...] = ()
        self.fused_graphs: dict[int, _AscendGraphEntry] = {}
        self.graphs: dict[tuple[int, int], _AscendGraphEntry] = {}
        self.backfill_graphs: dict[tuple[int, int], Any] = {}
        self.static_hidden: torch.Tensor | None = None
        self.static_k: torch.Tensor | None = None
        self.static_v: torch.Tensor | None = None
        self.static_gate: torch.Tensor | None = None
        self.static_backfill_slots: torch.Tensor | None = None
        self.graph_pool: Any | None = None
        self._num_loops: int = 0
        self.warming_up = False
        self.warmed_up = False

    def padded_decode_size(self, tokens: int) -> int | None:
        index = bisect_left(self.full_decode_sizes, tokens)
        if index >= len(self.full_decode_sizes):
            return None
        return self.full_decode_sizes[index]

    def has_fused_graph(self, batch_size: int) -> bool:
        return batch_size in self.fused_graphs

    def has_graph(self, depth: int, batch_size: int) -> bool:
        return (depth, batch_size) in self.graphs

    def has_backfill_graphs(self, depth: int, batch_size: int) -> bool:
        return self._num_loops > 1 and all(
            (td, batch_size) in self.backfill_graphs for td in range(depth + 1, self._num_loops)
        )

    def warmup(self, runner: Any, layout: LoopLayout, *, profile_only: bool = False) -> None:
        create_capture = getattr(runner.model_state, "create_loop_graph_capture", None)
        capture_ok = (
            bool(create_capture(runner, has_prefill_shapes=False))
            if create_capture is not None
            else False
        )
        if not capture_ok or not self.decode_sizes:
            self.warmed_up = not profile_only
            return

        from vllm_rlt.models.ouro import _backfill_kv

        if profile_only and len(self.decode_sizes) > 2:
            sizes_to_capture = [self.decode_sizes[-1], self.decode_sizes[0]]
        else:
            sizes_to_capture = list(self.decode_sizes)

        self._num_loops = layout.num_loops
        model = runner.get_model()
        hidden_size = int(model.config.hidden_size)
        num_layers = len(model.model.layers)
        kv_size = int(model.model.layers[0].self_attn.kv_size)
        dtype = runner.model_config.dtype
        max_b = max(sizes_to_capture)

        self.static_hidden = torch.zeros((max_b, hidden_size), dtype=dtype, device=runner.device)
        if layout.num_loops > 1:
            self.static_k = torch.empty(
                (num_layers, max_b, kv_size), dtype=dtype, device=runner.device
            )
            self.static_v = torch.empty(
                (num_layers, max_b, kv_size), dtype=dtype, device=runner.device
            )
        else:
            self.static_k = None
            self.static_v = None
        if layout.early_exit and layout.num_loops > 1 and hasattr(model.model, "early_exit_gate"):
            self.static_gate = torch.empty((max_b,), dtype=torch.float32, device=runner.device)
        else:
            self.static_gate = None
        self.static_backfill_slots = None
        self.graph_pool = _torch_npu().graph_pool_handle()

        self.warming_up = True
        captured_sizes: list[int] = []
        try:
            for batch_size in sizes_to_capture:
                input_batch = AscendInputBatch.make_dummy(
                    num_reqs=batch_size,
                    num_tokens=batch_size,
                    input_buffers=runner.input_buffers,
                    max_query_len=1,
                )
                block_tables, slot_mappings = runner.prepare_dummy_attn(input_batch)
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, runner.kv_cache_config
                )
                attn_metadata = runner.model_state.prepare_attn(
                    input_batch,
                    CUDAGraphMode.FULL,
                    block_tables,
                    slot_mappings,
                    runner.attn_groups,
                    runner.kv_cache_config,
                    for_capture=True,
                )
                if self.static_backfill_slots is None and layout.num_loops > 1:
                    self.static_backfill_slots = torch.full(
                        (max_b,), -1, dtype=slot_mappings.dtype, device=runner.device
                    )
                input_ids_in = input_batch.input_ids
                hidden_in = self.static_hidden[:batch_size]
                positions_in = input_batch.positions

                try:
                    if layout.num_loops > 1:
                        with (
                            set_current_vllm_config(self.config),
                            set_forward_context(
                                attn_metadata,
                                self.config,
                                num_tokens=batch_size,
                                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                slot_mapping=slot_mappings_by_layer,
                            ),
                        ):
                            _EXTRA_CTX.capturing = False
                            model._run_all_passes_static(input_ids_in, positions_in)
                        _torch_npu().synchronize()

                        fused_graph = UpdatableGraph()
                        with (
                            set_current_vllm_config(self.config),
                            communicator_switch(),
                            set_forward_context(
                                attn_metadata,
                                self.config,
                                num_tokens=batch_size,
                                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                slot_mapping=slot_mappings_by_layer,
                            ),
                            _torch_npu().graph(fused_graph, pool=self.graph_pool),
                        ):
                            _EXTRA_CTX.capturing = True
                            try:
                                fused_output = model._run_all_passes_static(
                                    input_ids_in, positions_in
                                )
                            finally:
                                _EXTRA_CTX.capturing = False
                        self.fused_graphs[batch_size] = _AscendGraphEntry(
                            graph=fused_graph,
                            output=fused_output,
                        )

                    for depth in range(layout.num_loops):
                        k_out = (
                            self.static_k[:, :batch_size, :]
                            if self.static_k is not None and depth + 1 < layout.num_loops
                            else None
                        )
                        v_out = (
                            self.static_v[:, :batch_size, :]
                            if self.static_v is not None and depth + 1 < layout.num_loops
                            else None
                        )
                        gate_out = (
                            self.static_gate[:batch_size]
                            if self.static_gate is not None and depth + 1 < layout.num_loops
                            else None
                        )
                        with (
                            set_current_vllm_config(self.config),
                            set_forward_context(
                                attn_metadata,
                                self.config,
                                num_tokens=batch_size,
                                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                slot_mapping=slot_mappings_by_layer,
                            ),
                        ):
                            _EXTRA_CTX.capturing = False
                            if depth == 0:
                                model._run_depth0_static(
                                    input_ids_in, positions_in, k_out, v_out, gate_out
                                )
                            else:
                                model._run_pass_static(
                                    positions_in, hidden_in, depth, k_out, v_out, gate_out
                                )
                        _torch_npu().synchronize()

                        graph = UpdatableGraph()
                        with (
                            set_current_vllm_config(self.config),
                            communicator_switch(),
                            set_forward_context(
                                attn_metadata,
                                self.config,
                                num_tokens=batch_size,
                                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                slot_mapping=slot_mappings_by_layer,
                            ),
                            _torch_npu().graph(graph, pool=self.graph_pool),
                        ):
                            _EXTRA_CTX.capturing = True
                            try:
                                if depth == 0:
                                    output = model._run_depth0_static(
                                        input_ids_in, positions_in, k_out, v_out, gate_out
                                    )
                                else:
                                    output = model._run_pass_static(
                                        positions_in, hidden_in, depth, k_out, v_out, gate_out
                                    )
                            finally:
                                _EXTRA_CTX.capturing = False
                        self.graphs[(depth, batch_size)] = _AscendGraphEntry(
                            graph=graph,
                            output=output,
                            hidden_in=None if depth == 0 else hidden_in,
                            k_out=k_out,
                            v_out=v_out,
                            gate_out=gate_out,
                        )

                    if (
                        layout.num_loops > 1
                        and self.static_k is not None
                        and self.static_v is not None
                        and self.static_backfill_slots is not None
                    ):
                        bf_slots = self.static_backfill_slots[:batch_size]
                        bf_slots.fill_(-1)
                        try:
                            for target_depth in range(1, layout.num_loops):
                                cache_idx = target_depth - 1
                                bf_slot_map = {
                                    layer.pass_caches[cache_idx].layer_name: bf_slots
                                    for layer in model.model.layers
                                }
                                with (
                                    set_current_vllm_config(self.config),
                                    set_forward_context(
                                        None,
                                        self.config,
                                        num_tokens=batch_size,
                                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                        slot_mapping=bf_slot_map,
                                    ),
                                ):
                                    for layer_idx, layer in enumerate(model.model.layers):
                                        _backfill_kv(
                                            layer.pass_caches[cache_idx],
                                            self.static_k[layer_idx, :batch_size, :],
                                            self.static_v[layer_idx, :batch_size, :],
                                        )
                                _torch_npu().synchronize()

                                bf_graph = _torch_npu().NPUGraph()
                                with (
                                    set_current_vllm_config(self.config),
                                    set_forward_context(
                                        None,
                                        self.config,
                                        num_tokens=batch_size,
                                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                                        slot_mapping=bf_slot_map,
                                    ),
                                    _torch_npu().graph(bf_graph, pool=self.graph_pool),
                                ):
                                    for layer_idx, layer in enumerate(model.model.layers):
                                        _backfill_kv(
                                            layer.pass_caches[cache_idx],
                                            self.static_k[layer_idx, :batch_size, :],
                                            self.static_v[layer_idx, :batch_size, :],
                                        )
                                self.backfill_graphs[(target_depth, batch_size)] = bf_graph
                        except RuntimeError as exc:
                            for td in range(1, layout.num_loops):
                                self.backfill_graphs.pop((td, batch_size), None)
                            if not _is_stream_resource_capture_error(exc):
                                raise
                            logger.warning(
                                "Ascend ACLGraph stream resource limit capturing backfill at "
                                "batch_size=%d; using eager KV backfill (%s)",
                                batch_size,
                                exc,
                            )

                    captured_sizes.append(batch_size)
                except RuntimeError as exc:
                    self.fused_graphs.pop(batch_size, None)
                    for depth in range(layout.num_loops):
                        self.graphs.pop((depth, batch_size), None)
                    for td in range(1, layout.num_loops):
                        self.backfill_graphs.pop((td, batch_size), None)
                    if _is_stream_resource_capture_error(exc):
                        logger.warning(
                            "Ascend ACLGraph stream resource limit at batch_size=%d; "
                            "stopping further capture (%s)",
                            batch_size,
                            exc,
                        )
                        break
                    raise
        finally:
            self.warming_up = False

        if not profile_only:
            self.warmed_up = True
            self.full_decode_sizes = tuple(sorted(captured_sizes))
            logger.info(
                "RLT Ascend ACLGraph capture complete: %d fused, %d per-depth, %d backfill "
                "graphs across batch_sizes=%s",
                len(self.fused_graphs),
                len(self.graphs),
                len(self.backfill_graphs),
                list(self.full_decode_sizes),
            )

    def discard_profile_captures(self) -> None:
        self.fused_graphs.clear()
        self.graphs.clear()
        self.backfill_graphs.clear()
        self.static_hidden = None
        self.static_k = None
        self.static_v = None
        self.static_gate = None
        self.static_backfill_slots = None
        self.graph_pool = None
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            npu.empty_cache()

    def resolve_tasks(
        self, depth: int, batch_size: int, attn_metadata: dict[str, Any]
    ) -> Any | None:
        entry = self.graphs.get((depth, batch_size))
        if entry is None:
            return None
        return entry.graph.resolve_tasks(ContextSource(attn_metadata))

    def _replay_updatable(
        self,
        entry: _AscendGraphEntry,
        attn_metadata: dict[str, Any],
        resolved_tasks: Any | None = None,
    ) -> None:
        if resolved_tasks is None:
            resolved_tasks = entry.graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(_torch_npu().current_stream())
        entry.graph.replay()
        entry.graph.update(self.update_stream, resolved_tasks)

    def replay_fused(self, batch_size: int, attn_metadata: dict[str, Any]) -> torch.Tensor:
        entry = self.fused_graphs[batch_size]
        self._replay_updatable(entry, attn_metadata)
        return entry.output

    def replay_depth0(
        self, batch_size: int, attn_metadata: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        entry = self.graphs[(0, batch_size)]
        self._replay_updatable(entry, attn_metadata)
        return entry.output, entry.k_out, entry.v_out, entry.gate_out

    def replay(
        self,
        depth: int,
        batch_size: int,
        hidden: torch.Tensor,
        attn_metadata: dict[str, Any],
        resolved_tasks: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        entry = self.graphs[(depth, batch_size)]
        assert entry.hidden_in is not None
        num_real = hidden.shape[0]
        entry.hidden_in[:num_real].copy_(hidden)
        if num_real < batch_size:
            entry.hidden_in[num_real:].zero_()
        self._replay_updatable(entry, attn_metadata, resolved_tasks=resolved_tasks)
        return entry.output, entry.k_out, entry.v_out, entry.gate_out

    def replay_backfill(
        self,
        depth: int,
        batch_size: int,
        src_slots: torch.Tensor,
        active: torch.Tensor | None = None,
    ) -> None:
        assert self.static_backfill_slots is not None
        dst = self.static_backfill_slots[:batch_size]
        dst.copy_(src_slots)
        if active is not None:
            dst.masked_fill_(~active, -1)
        for target_depth in range(depth + 1, self._num_loops):
            self.backfill_graphs[(target_depth, batch_size)].replay()
