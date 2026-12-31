"""Ascend NPU stage ACLGraph manager and model state for loop execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import build_slot_mappings_by_layer

from vllm_rlt.config import AscendPrefillBucket
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.worker.ascend_piecewise import (
    BreakableRegion,
    BreakableStage,
    copy_static,
    prefill_capacity,
)
from vllm_rlt.worker.ascend_prefill import (
    PrefillBinding,
    PrefillPlan,
    capture_bindings,
    capture_plan,
    prepare_capture_layout,
)
from vllm_rlt.worker.graph_utils import get_full_decode_sizes, get_padded_size, graph_stages
from vllm_rlt.worker.loop_execution import loop_execution, prepare_cached_attn_metadata

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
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


class LoopAscendModelStateMixin:
    """Ascend model state reusing per-step metadata and enforcing FULL decode capture."""

    if TYPE_CHECKING:
        vllm_config: VllmConfig
        model_config: Any

    def create_loop_graph_capture(
        self, runner: Any, *, has_prefill_shapes: bool
    ) -> bool | AscendStagePlan | None:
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
            logger.warning("Running loop decode eagerly on Ascend for this configuration")
            return None
        return True

    def _prefill_view(self, batch: AscendInputBatch, slots: torch.Tensor) -> AscendInputBatch:
        return batch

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
        build_attn = super().prepare_attn  # type: ignore[misc]
        step = loop_execution.get()
        # Preserve the live MRv2 batch for caching, slot writes and sampling.
        prefill = cudagraph_mode is not CUDAGraphMode.PIECEWISE and (
            (for_capture and getattr(input_batch, "has_prefill", False))
            or (step is not None and step.prefill_bucket is not None)
        )
        attn_metadata = prepare_cached_attn_metadata(
            step,
            cast("InputBatch", input_batch),
            cudagraph_mode,
            block_tables,
            slot_mappings,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
            build=lambda mode: cast(
                dict[str, Any],
                build_attn(
                    self._prefill_view(input_batch, slot_mappings) if prefill else input_batch,
                    mode,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    kv_cache_config,
                    for_capture=for_capture,
                    ubatch_idx=ubatch_idx,
                    model_specific_attn_metadata=model_specific_attn_metadata,
                ),
            ),
        )
        self.attn_metadata = attn_metadata
        return attn_metadata


class LoopOuroAscendModelState(LoopAscendModelStateMixin, AscendModelState):
    """Ouro uses the default Ascend loop metadata and capture checks."""


@dataclass(frozen=True, slots=True)
class AscendStagePlan:
    """Model-owned tensor computation. Request state stays outside the graph."""

    hidden_size: int
    forward: Callable[[LoopOp, int, torch.Tensor, torch.Tensor], torch.Tensor]
    signature: tuple[Any, ...]
    piecewise: BreakableRegion | None = None


def _agree_stage_capture(runner: Any, local: tuple[Any, ...] | None) -> None:
    """Rendezvous once before HCCL. A failed rank votes None, then re-raises locally."""
    tp = runner.parallel_config.tensor_parallel_size
    if tp == 1:
        return
    plans: list[tuple[Any, ...] | None] = [None] * tp
    torch.distributed.all_gather_object(plans, local, group=get_tp_group().cpu_group)
    if local is None:
        return
    failed = [rank for rank, plan in enumerate(plans) if plan is None]
    if failed:
        raise RuntimeError(f"Ascend stage capture plans failed on TP ranks {failed}")
    if any(plan != local for plan in plans):
        raise RuntimeError("Inconsistent Ascend stage capture plans across TP ranks")


@dataclass(slots=True)
class _AscendGraphEntry:
    graph: UpdatableGraph
    output: torch.Tensor
    hidden_in: torch.Tensor | None = None
    k_out: torch.Tensor | None = None
    v_out: torch.Tensor | None = None
    gate_out: torch.Tensor | None = None


@dataclass(slots=True)
class _StageEntry:
    graph: UpdatableGraph
    output: torch.Tensor
    data: torch.Tensor
    positions: torch.Tensor
    replays: int = 0
    live_rows: int = 0
    bindings: tuple[PrefillBinding, ...] = ()


class LoopAscendGraphManager:
    """Own staged FULL and breakable ACLGraphs and Ouro's per-depth KV backfill."""

    def __init__(self, config: VllmConfig, mode: CUDAGraphMode, update_stream: Any) -> None:
        self.config = config
        self.mode = mode
        self.update_stream = update_stream
        self.decode_sizes: tuple[int, ...] = (
            get_full_decode_sizes(config) if mode.decode_mode() is CUDAGraphMode.FULL else ()
        )
        self.sizes: frozenset[int] = frozenset(self.decode_sizes)
        self.full_decode_sizes: tuple[int, ...] = ()
        self.piecewise_sizes: tuple[int, ...] = ()
        self.piecewise_graphs: dict[tuple[LoopOp, int, int], BreakableStage] = {}
        self.stage_graphs: dict[tuple[LoopOp, int, int], _StageEntry] = {}
        self.prefill_graphs: dict[tuple[LoopOp, int, AscendPrefillBucket], _StageEntry] = {}
        self.prefill_plan = PrefillPlan(())
        self.prefill_page_sizes: tuple[int, ...] = ()
        self._stage_signature: tuple[Any, ...] = ()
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

    def get_padded_num_reqs(self, num_reqs: int, query_len: int = 1) -> int | None:
        if query_len != 1:
            return None
        return get_padded_size(self.full_decode_sizes, num_reqs)

    def padded_piecewise_size(self, tokens: int) -> int | None:
        return get_padded_size(self.piecewise_sizes, tokens)

    def select_piecewise_prefill(self, spans: tuple[LoopSpan, ...]) -> int | None:
        return prefill_capacity(self.piecewise_sizes, spans)

    @property
    def prefill_buckets(self) -> tuple[AscendPrefillBucket, ...]:
        return self.prefill_plan.buckets

    @prefill_buckets.setter
    def prefill_buckets(self, buckets: tuple[AscendPrefillBucket, ...]) -> None:
        # TP coordination can narrow the local inventory after capture.
        self.prefill_plan = PrefillPlan(buckets)

    def select_prefill_bucket(self, spans: tuple[LoopSpan, ...]) -> AscendPrefillBucket | None:
        bucket, _ = self.prefill_plan.resolve(spans, self.prefill_page_sizes)
        return bucket

    def has_graph(self, depth: int, batch_size: int) -> bool:
        return (depth, batch_size) in self.graphs

    def has_backfill_graphs(self, depth: int, batch_size: int) -> bool:
        return self._num_loops > 1 and all(
            (td, batch_size) in self.backfill_graphs for td in range(depth + 1, self._num_loops)
        )

    def warmup(self, runner: Any, layout: LoopLayout, *, profile_only: bool = False) -> None:
        try:
            capture = runner.model_state.create_loop_graph_capture(runner, has_prefill_shapes=False)
        except Exception:
            _agree_stage_capture(runner, None)
            raise
        if not capture or not self.decode_sizes:
            _agree_stage_capture(runner, ())
            self.warmed_up = not profile_only
            return

        if profile_only and len(self.decode_sizes) > 2:
            sizes_to_capture = [self.decode_sizes[-1], self.decode_sizes[0]]
        else:
            sizes_to_capture = list(self.decode_sizes)

        if isinstance(capture, AscendStagePlan):
            self._warm_stages(runner, layout, capture, sizes_to_capture, profile_only)
            return

        self._num_loops = layout.num_loops
        self._profile_only = profile_only
        model = runner.get_model()
        max_b = max(sizes_to_capture)
        self._allocate_static_buffers(runner, model, layout, max_b)

        self.warming_up = True
        captured_sizes: list[int] = []
        try:
            for batch_size in sizes_to_capture:
                if not self._capture_batch_size(runner, model, layout, batch_size, max_b):
                    break
                captured_sizes.append(batch_size)
        finally:
            self.warming_up = False

        if not profile_only:
            self.warmed_up = True
            self.full_decode_sizes = tuple(sorted(captured_sizes))
            logger.info(
                "RLT Ascend ACLGraph capture complete: %d per-depth, %d backfill "
                "graphs across batch_sizes=%s",
                len(self.graphs),
                len(self.backfill_graphs),
                list(self.full_decode_sizes),
            )

    def capture_inventory(self, layout: LoopLayout) -> dict:
        """Publish a bucket only when all of its collective participants are captured."""
        stages = graph_stages(layout)
        inventory: dict = {
            (CUDAGraphMode.FULL, size): (stages, self._stage_signature)
            for size in self.full_decode_sizes
            if all((op, depth, size) in self.stage_graphs for op, depth in stages)
        }
        for bucket in self.prefill_buckets:
            if all((op, depth, bucket) in self.prefill_graphs for op, depth in stages):
                inventory["prefill", bucket] = stages, self._stage_signature
        for size in self.piecewise_sizes:
            if all((op, depth, size) in self.piecewise_graphs for op, depth in stages):
                entries = (self.piecewise_graphs[op, depth, size] for op, depth in stages)
                inventory[CUDAGraphMode.PIECEWISE, size] = (
                    stages,
                    self._stage_signature,
                    tuple((e.breaks, e.segments) for e in entries),
                )
        return inventory

    def _warm_stages(
        self,
        runner: Any,
        layout: LoopLayout,
        plan: AscendStagePlan,
        sizes: list[int],
        profile_only: bool,
    ) -> None:
        # Reserve the initial buffers before agreeing on a plan so that a
        # local allocation failure can't strand peers in the first collective.
        try:
            stages = graph_stages(layout)
            prefill, pages, piecewise = capture_plan(self.config, runner)
            if piecewise and plan.piecewise is None:
                raise ValueError("This model has no breakable Ascend stage plan")
            shapes: list[tuple[int, AscendPrefillBucket | None, bool]] = [
                (n, None, False) for n in sizes
            ]
            shapes.extend((b.tokens, b, False) for b in prefill)
            # Only the width survives capture. Attention is rebuilt on live requests.
            shapes.extend((n, AscendPrefillBucket(n), True) for n in piecewise)
            shapes.sort(key=lambda shape: shape[0], reverse=True)
            dtype = runner.model_config.dtype
            signature = (plan.hidden_size, dtype, runner.uses_inputs_embeds, plan.signature, pages)
            pool = _torch_npu().graph_pool_handle()
            hidden = torch.zeros(
                (shapes[0][0], plan.hidden_size), device=runner.device, dtype=dtype
            )
        except Exception:
            _agree_stage_capture(runner, None)
            raise
        _agree_stage_capture(runner, (self.mode, profile_only, tuple(shapes), stages, signature))
        self.graph_pool = pool
        self._stage_signature = signature
        self.warming_up = True
        try:
            # Match MRv2's collective capture context. Warmup and capture must
            # use the same stream, largest bucket first for graph pool reuse.
            with communicator_switch(), graph_capture(runner.device):
                for size, shape, breakable in shapes:
                    self._capture_stages(runner, plan, stages, shape, hidden[:size], breakable)
        except Exception as exc:
            self._reset_stage_captures()
            parallel = runner.parallel_config
            if parallel.tensor_parallel_size > 1 and parallel.distributed_executor_backend == "mp":
                # Peers may already be inside HCCL. An RPC reply can sit behind
                # a blocked rank. Notify the worker monitor without a new barrier.
                logger.exception("Ascend TP stage capture failed after collective admission")
                raise SystemExit(f"Ascend TP stage capture failed: {exc}") from exc
            raise
        finally:
            self.warming_up = False
        if not profile_only:
            self.full_decode_sizes = tuple(sorted(sizes))
            self.piecewise_sizes = piecewise
            self.sizes = frozenset((*self.full_decode_sizes, *piecewise))
            self.prefill_buckets = prefill
            self.prefill_page_sizes = pages
            self.warmed_up = True
            logger.info(
                "RLT Ascend stage captures: decode=%d, FULL prefill=%d, PIECEWISE=%d, "
                "decode sizes=%s, prefill layouts=%s, piecewise sizes=%s",
                len(self.stage_graphs),
                len(self.prefill_graphs),
                len(self.piecewise_graphs),
                self.full_decode_sizes,
                self.prefill_buckets,
                self.piecewise_sizes,
            )

    def _capture_stages(
        self,
        runner: Any,
        plan: AscendStagePlan,
        stages: tuple[tuple[LoopOp, int], ...],
        bucket: AscendPrefillBucket | None,
        hidden: torch.Tensor,
        breakable: bool = False,
    ) -> None:
        size = hidden.shape[0]
        mode = CUDAGraphMode.PIECEWISE if breakable else CUDAGraphMode.FULL
        batch, by_layer, prepare = self._prepare_capture_batch(
            runner, size, bucket=bucket, mode=mode
        )
        # Borrow MRv2's persistent IDs, MRoPE axes and padded SFA cache tables.
        dummy = runner.model_state.prepare_dummy_inputs(batch.num_reqs, size)
        positions = dummy.get("positions", batch.positions)
        if bucket is not None:
            positions.copy_(batch.positions)
        else:
            positions.zero_()
        batch.is_padding.fill_(bucket is None)
        for op, depth in stages:
            use_ids = op is LoopOp.PRELUDE and not runner.uses_inputs_embeds
            data = batch.input_ids if use_ids else hidden
            data.zero_()
            forward = partial(plan.forward, op, depth, positions, data)
            if breakable:
                assert plan.piecewise is not None
                self._warm_graph(forward, size, prepare(), by_layer, batch.is_padding)
                with (
                    set_current_vllm_config(self.config),
                    set_forward_context(
                        prepare(),
                        self.config,
                        num_tokens=size,
                        cudagraph_runtime_mode=mode,
                        slot_mapping=by_layer,
                        is_padding=batch.is_padding,
                    ),
                ):
                    self.piecewise_graphs[op, depth, size] = BreakableStage.capture(
                        self.config, plan.piecewise, op, depth, positions, data, self.graph_pool
                    )
                continue
            graph, output = self._capture_graph(
                forward,
                size,
                prepare(),
                by_layer,
                refresh=prepare,
                is_padding=batch.is_padding,
                collective_stream=_torch_npu().current_stream(),
            )
            entry = _StageEntry(graph, output, data, positions)
            if bucket is None:
                self.stage_graphs[op, depth, size] = entry
            else:
                entry.bindings = capture_bindings(runner.model_state.attn_metadata, bucket)
                self.prefill_graphs[op, depth, bucket] = entry

    @staticmethod
    def _stage_stats(
        op: LoopOp, depth: int, size: int, entry: _StageEntry | BreakableStage
    ) -> dict[str, str | int]:
        return {
            "op": op.value,
            "depth": depth,
            "size": size,
            "replays": entry.replays,
            "live_rows": entry.live_rows,
            "padding_rows": size * entry.replays - entry.live_rows,
        }

    def piecewise_replay_stats(self) -> list[dict[str, str | int]]:
        """Snapshot logical stage replays independently of the graph segment count."""
        return [
            dict(
                self._stage_stats(op, depth, size, entry),
                breaks=entry.breaks,
                segments=entry.segments,
            )
            for (op, depth, size), entry in self.piecewise_graphs.items()
        ]

    def stage_replay_stats(self, *, prefill: bool = False) -> list[dict[str, str | int]]:
        """Snapshot per-rank stage counts since capture, without querying the device.

        Each stage counts its own rows. Use one stage when calculating decode
        bucket utilization across tokens, not the sum over all loop stages.
        """

        if prefill:
            return [
                dict(
                    self._stage_stats(op, depth, b.tokens, entry),
                    requests=b.requests,
                    decodes=b.decodes,
                    max_query_len=b.max_query_len,
                    fixed_offsets=b.fixed_offsets,
                )
                for (op, depth, b), entry in self.prefill_graphs.items()
            ]
        return [
            self._stage_stats(op, depth, size, entry)
            for (op, depth, size), entry in self.stage_graphs.items()
        ]

    def replay_piecewise(
        self, op: LoopOp, depth: int, positions: torch.Tensor, data: torch.Tensor, live_rows: int
    ) -> torch.Tensor:
        size = positions.shape[-1]
        if size not in self.piecewise_sizes or not 0 < live_rows <= size:
            raise RuntimeError(f"Uncoordinated Ascend PIECEWISE stage bucket {size}")
        return self.piecewise_graphs[op, depth, size].replay(positions, data, live_rows)

    def replay_stage(
        self,
        op: LoopOp,
        depth: int,
        positions: torch.Tensor,
        data: torch.Tensor,
        attn_metadata: dict[str, Any],
        *,
        live_rows: int,
        bucket: AscendPrefillBucket | None = None,
    ) -> torch.Tensor:
        size = positions.shape[-1]
        if bucket is None:
            if size not in self.full_decode_sizes:
                raise RuntimeError(f"Uncoordinated Ascend stage bucket {size}")
            entry = self.stage_graphs[op, depth, size]
        else:
            if bucket.tokens != size or bucket not in self.prefill_plan.enabled:
                raise RuntimeError(f"Uncoordinated Ascend prefill bucket {bucket}")
            entry = self.prefill_graphs[op, depth, bucket]
            for binding in entry.bindings:
                binding.check(attn_metadata, size)
        copy_static(entry.data, data)
        copy_static(entry.positions, positions)
        self._replay_updatable(entry, attn_metadata)
        entry.replays += 1
        entry.live_rows += live_rows
        return entry.output

    def _allocate_static_buffers(
        self, runner: Any, model: Any, layout: LoopLayout, max_batch_size: int
    ) -> None:
        hidden_size = int(model.config.hidden_size)
        num_layers = len(model.model.layers)
        kv_size = int(model.model.layers[0].self_attn.kv_size)
        dtype = runner.model_config.dtype

        self.static_hidden = torch.zeros(
            (max_batch_size, hidden_size), dtype=dtype, device=runner.device
        )
        if layout.num_loops > 1:
            self.static_k = torch.empty(
                (num_layers, max_batch_size, kv_size), dtype=dtype, device=runner.device
            )
            self.static_v = torch.empty(
                (num_layers, max_batch_size, kv_size), dtype=dtype, device=runner.device
            )
        else:
            self.static_k = None
            self.static_v = None
        if layout.early_exit and layout.num_loops > 1 and hasattr(model.model, "early_exit_gate"):
            self.static_gate = torch.empty(
                (max_batch_size,), dtype=torch.float32, device=runner.device
            )
        else:
            self.static_gate = None
        self.static_backfill_slots = None
        self.graph_pool = _torch_npu().graph_pool_handle()

    def _prepare_capture_inputs(
        self, runner: Any, layout: LoopLayout, batch_size: int, max_batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], dict[str, torch.Tensor]]:
        batch, by_layer, prepare = self._prepare_capture_batch(
            runner, batch_size, backfill_capacity=max_batch_size if self.static_k is not None else 0
        )
        return batch.input_ids, batch.positions, prepare(), by_layer

    def _prepare_capture_batch(
        self,
        runner: Any,
        size: int,
        *,
        bucket: AscendPrefillBucket | None = None,
        mode: CUDAGraphMode = CUDAGraphMode.FULL,
        backfill_capacity: int = 0,
    ) -> tuple[AscendInputBatch, dict[str, torch.Tensor], Callable[[], dict[str, Any]]]:
        """Bind persistent MRv2 buffers once. The callback rebuilds mutable metadata."""
        batch = AscendInputBatch.make_dummy(
            num_reqs=bucket.requests if bucket is not None else size,
            num_tokens=size,
            input_buffers=runner.input_buffers,
            max_query_len=bucket.max_query_len if bucket is not None else 1,
        )
        if bucket is not None:
            prepare_capture_layout(batch, bucket)
        tables, slots = runner.prepare_dummy_attn(batch)
        by_layer = build_slot_mappings_by_layer(slots, runner.kv_cache_config)
        prepare = partial(
            runner.model_state.prepare_attn,
            batch,
            mode,
            tables,
            slots,
            runner.attn_groups,
            runner.kv_cache_config,
            for_capture=True,
        )
        if backfill_capacity and self.static_backfill_slots is None:
            self.static_backfill_slots = torch.full(
                (backfill_capacity,), -1, dtype=slots.dtype, device=runner.device
            )
        return batch, by_layer, prepare

    def _capture_batch_size(
        self, runner: Any, model: Any, layout: LoopLayout, batch_size: int, max_batch_size: int
    ) -> bool:
        try:
            self._capture_batch(runner, model, layout, batch_size, max_batch_size)
        except RuntimeError as exc:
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
                return False
            raise
        return True

    def _capture_batch(
        self, runner: Any, model: Any, layout: LoopLayout, batch_size: int, max_batch_size: int
    ) -> None:
        input_ids, positions, attn_metadata, slot_mappings_by_layer = self._prepare_capture_inputs(
            runner, layout, batch_size, max_batch_size
        )
        for depth in range(layout.num_loops):
            self._capture_depth_graph(
                model,
                layout,
                depth,
                batch_size,
                input_ids,
                positions,
                attn_metadata,
                slot_mappings_by_layer,
            )
        self._capture_backfill_graphs(model, layout, batch_size)

    def _warm_graph(
        self,
        forward: Callable[[], torch.Tensor],
        batch_size: int,
        attn_metadata: dict[str, Any],
        slot_mappings_by_layer: dict[str, torch.Tensor],
        is_padding: torch.Tensor | None,
    ) -> None:
        with (
            set_current_vllm_config(self.config),
            set_forward_context(
                attn_metadata,
                self.config,
                num_tokens=batch_size,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                slot_mapping=slot_mappings_by_layer,
                is_padding=is_padding,
            ),
        ):
            _EXTRA_CTX.capturing = False
            forward()
        _torch_npu().synchronize()

    def _capture_graph(
        self,
        forward: Callable[[], torch.Tensor],
        batch_size: int,
        attn_metadata: dict[str, Any],
        slot_mappings_by_layer: dict[str, torch.Tensor],
        *,
        refresh: Callable[[], dict[str, Any]] | None = None,
        is_padding: torch.Tensor | None = None,
        collective_stream: Any = None,
    ) -> tuple[Any, torch.Tensor]:
        self._warm_graph(forward, batch_size, attn_metadata, slot_mappings_by_layer, is_padding)
        # SFA translations created by warmup must not be captured as constants.
        if refresh is not None:
            attn_metadata = refresh()
        graph = UpdatableGraph()
        # _warm_stages owns the communicator for its entire collective stream.
        # Per-depth captures switch only around the graph recording itself.
        with (
            set_current_vllm_config(self.config),
            communicator_switch() if collective_stream is None else nullcontext(),
            set_forward_context(
                attn_metadata,
                self.config,
                num_tokens=batch_size,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                slot_mapping=slot_mappings_by_layer,
                is_padding=is_padding,
            ),
            _torch_npu().graph(graph, pool=self.graph_pool, stream=collective_stream),
        ):
            _EXTRA_CTX.capturing = True
            try:
                output = forward()
            finally:
                _EXTRA_CTX.capturing = False
        return graph, output

    def _capture_depth_graph(
        self,
        model: Any,
        layout: LoopLayout,
        depth: int,
        batch_size: int,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict[str, Any],
        slot_mappings_by_layer: dict[str, torch.Tensor],
    ) -> None:
        assert self.static_hidden is not None
        hidden_in = self.static_hidden[:batch_size]
        has_next = depth + 1 < layout.num_loops
        k_out = self.static_k[:, :batch_size, :] if self.static_k is not None and has_next else None
        v_out = self.static_v[:, :batch_size, :] if self.static_v is not None and has_next else None
        gate_out = (
            self.static_gate[:batch_size] if self.static_gate is not None and has_next else None
        )

        def forward() -> torch.Tensor:
            if depth == 0:
                return model._run_depth0_static(input_ids, positions, k_out, v_out, gate_out)
            return model._run_pass_static(positions, hidden_in, depth, k_out, v_out, gate_out)

        graph, output = self._capture_graph(
            forward, batch_size, attn_metadata, slot_mappings_by_layer
        )
        self.graphs[(depth, batch_size)] = _AscendGraphEntry(
            graph=graph,
            output=output,
            hidden_in=None if depth == 0 else hidden_in,
            k_out=k_out,
            v_out=v_out,
            gate_out=gate_out,
        )

    def _backfill_layers(self, model: Any, cache_idx: int, batch_size: int) -> None:
        from vllm_rlt.models.ouro.model import _backfill_kv

        assert self.static_k is not None and self.static_v is not None
        for layer_idx, layer in enumerate(model.model.layers):
            _backfill_kv(
                layer.pass_caches[cache_idx],
                self.static_k[layer_idx, :batch_size, :],
                self.static_v[layer_idx, :batch_size, :],
            )

    def _capture_backfill_graphs(self, model: Any, layout: LoopLayout, batch_size: int) -> None:
        if (
            layout.num_loops <= 1
            or self.static_k is None
            or self.static_v is None
            or self.static_backfill_slots is None
        ):
            return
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
                    self._backfill_layers(model, cache_idx, batch_size)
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
                    self._backfill_layers(model, cache_idx, batch_size)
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

    def _reset_stage_captures(self) -> None:
        self.stage_graphs.clear()
        self.prefill_graphs.clear()
        self.piecewise_graphs.clear()
        self.piecewise_sizes = ()
        self.sizes = frozenset(self.decode_sizes)
        self.prefill_buckets = self.prefill_page_sizes = ()
        self._stage_signature = ()
        self.full_decode_sizes = ()
        self.warmed_up = False
        self.graph_pool = None

    def discard_profile_captures(self) -> None:
        self.graphs.clear()
        self.backfill_graphs.clear()
        self.static_hidden = None
        self.static_k = None
        self.static_v = None
        self.static_gate = None
        self.static_backfill_slots = None
        self._reset_stage_captures()
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            npu.empty_cache()

    def _replay_updatable(
        self,
        entry: _AscendGraphEntry | _StageEntry,
        attn_metadata: dict[str, Any],
    ) -> None:
        resolved_tasks = entry.graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(_torch_npu().current_stream())
        entry.graph.replay()
        entry.graph.update(self.update_stream, resolved_tasks)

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
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        entry = self.graphs[(depth, batch_size)]
        assert entry.hidden_in is not None
        num_real = hidden.shape[0]
        entry.hidden_in[:num_real].copy_(hidden)
        if num_real < batch_size:
            entry.hidden_in[num_real:].zero_()
        self._replay_updatable(entry, attn_metadata)
        return entry.output, entry.k_out, entry.v_out, entry.gate_out

    def replay_pass(
        self,
        depth: int,
        batch_size: int,
        hidden: torch.Tensor | None,
        attn_metadata: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if depth == 0:
            return self.replay_depth0(batch_size, attn_metadata)
        assert hidden is not None
        return self.replay(depth, batch_size, hidden, attn_metadata)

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
