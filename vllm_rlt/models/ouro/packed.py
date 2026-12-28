"""Packed cross-depth decode execution and CUDA graph capture for Ouro."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.config import kv_cache_dtype_supports_packed_ouro
from vllm_rlt.worker.cuda_graph import LoopGraphCapture
from vllm_rlt.worker.kv_cache_view import _PagedView, backfill_kv_pages, route_kv_pages


@dataclass(slots=True)
class _OuroState:
    hidden_states: torch.Tensor | None
    survival_probability: torch.Tensor | None = None
    slot: int | None = None
    sparse_slot: int | None = None


class _MetaRing:
    """Event-retired pinned host ring for async packed-decode metadata H2D copies."""

    def __init__(self, rows: int, device: torch.device, ring_slots: int = 8) -> None:
        pin = device.type == "cuda"
        self.capacity = rows
        self.device = device
        self.no_exit_thresholds = torch.full((rows,), 2.0, dtype=torch.float32, device=device)
        self._meta_cpu = torch.empty((ring_slots, 3 * rows), dtype=torch.long, pin_memory=pin)
        self._meta_np: np.ndarray = self._meta_cpu.numpy()
        self._meta_gpu = torch.empty((3 * rows,), dtype=torch.long, device=device)
        self._thresh_cpu = torch.empty((ring_slots, rows), dtype=torch.float32, pin_memory=pin)
        self._thresh_np: np.ndarray = self._thresh_cpu.numpy()
        self._thresh_gpu = torch.empty((rows,), dtype=torch.float32, device=device)
        self._events = [torch.cuda.Event() if pin else None for _ in range(ring_slots)]
        self._index = 0

    def copy(
        self,
        slot_ids: list[int],
        depths: list[int],
        planned_last: list[int],
        row_thresholds: list[float] | None,
        padded: int,
        pad_slot: int,
    ):
        num_reqs = len(slot_ids)
        ring = self._index
        self._index = (ring + 1) % len(self._events)
        event = self._events[ring]
        if event is not None:
            event.synchronize()
        meta_np = self._meta_np[ring, : 3 * padded].reshape(3, padded)
        meta_np[0, :num_reqs] = slot_ids
        meta_np[0, num_reqs:] = pad_slot
        meta_np[1, :num_reqs] = depths
        meta_np[1, num_reqs:] = 0
        meta_np[2, :num_reqs] = planned_last
        meta_np[2, num_reqs:] = 0
        meta_gpu = self._meta_gpu[: 3 * padded]
        meta_gpu.copy_(self._meta_cpu[ring, : 3 * padded], non_blocking=True)
        if row_thresholds is not None:
            thresh_np = self._thresh_np[ring, :padded]
            thresh_np[:num_reqs] = row_thresholds
            thresh_np[num_reqs:] = 2.0
            thresholds = self._thresh_gpu[:padded]
            thresholds.copy_(self._thresh_cpu[ring, :padded], non_blocking=True)
        else:
            thresholds = self.no_exit_thresholds[:padded]
        if event is not None:
            event.record()
        return meta_gpu.view(3, padded), thresholds


class _OuroGraphCapture(LoopGraphCapture):
    def __init__(self, runner, model, packed: bool):
        # TritonAttentionMetadataBuilder owns persistent scratch buffers; avoid
        # copying them during replay metadata staging.
        storage = set()
        for group_list in getattr(runner, "attn_groups", ()) or ():
            for group in group_list:
                builders = getattr(group, "metadata_builders", None) or ()
                if (
                    not builders
                    and (single := getattr(group, "metadata_builder", None)) is not None
                ):
                    builders = (single,)
                for builder in builders:
                    for attr in ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"):
                        tensor = getattr(builder, attr, None)
                        if isinstance(tensor, torch.Tensor):
                            storage.add(tensor.untyped_storage().data_ptr())
        self._persistent_storage = storage
        if packed:
            layers, layer_ptrs = model.packed_decode.build_layers()
            if layers and _has_single_shared_attn_group(
                layers, getattr(runner, "attn_groups", None)
            ):
                self.full_packed_decode = partial(model.packed_decode.warm, layers, layer_ptrs)

    def persistent_metadata_storage(self) -> set[int]:
        return self._persistent_storage

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return True


def _has_single_shared_attn_group(layers, attn_groups) -> bool:
    if attn_groups is None:
        return True
    flat = [group for group_list in attn_groups for group in group_list]
    if len(flat) != 1:
        return False
    names = getattr(flat[0], "layer_names", None)
    if names is None:
        return True
    name_set = set(names)
    return all(n in name_set for _, layer_names in layers for n in layer_names)


def _shared_triton_slot_mapping(layers, metadata):
    if not isinstance(metadata, dict) or not layers:
        return None
    first = metadata.get(layers[0][1][0])
    if first is None or type(first).__name__ != "TritonAttentionMetadata":
        return None
    base_slots = getattr(first, "slot_mapping", None)
    if base_slots is None or any(
        metadata.get(n) is not first for _, names in layers for n in names
    ):
        return None
    return base_slots


class OuroPackedDecode:
    """Owns persistent MRv2 slot buffers and packed cross-depth decode execution."""

    def __init__(self, model, max_num_reqs: int) -> None:
        self._owner = model
        self._max_num_reqs = max_num_reqs
        self._layers_cache: (
            tuple[int, tuple[tuple[_PagedView, tuple[str, ...]], ...], torch.Tensor | None] | None
        ) = None
        self._ready_cache: tuple[object, object, bool] | None = None
        self._slot_hidden: torch.Tensor | None = None
        self._slot_survival: torch.Tensor | None = None
        self._slot_exited: torch.Tensor | None = None
        self._ring: _MetaRing | None = None

    def slot_hidden_row(self, slot: int) -> torch.Tensor:
        assert self._slot_hidden is not None
        return self._slot_hidden[slot : slot + 1]

    def slot_survival(self, slot: int) -> torch.Tensor:
        assert self._slot_survival is not None
        return self._slot_survival[slot]

    def _ensure_buffers(self, device: torch.device, dtype: torch.dtype, min_rows: int) -> None:
        rows = self._max_num_reqs + 1
        if (
            self._slot_hidden is None
            or self._slot_hidden.device != device
            or self._slot_hidden.dtype != dtype
        ):
            self._slot_hidden = torch.zeros(
                (rows, self._owner.config.hidden_size), dtype=dtype, device=device
            )
        if self._slot_survival is None or self._slot_survival.device != device:
            self._slot_survival = torch.ones((rows,), dtype=torch.float32, device=device)
        if self._slot_exited is None or self._slot_exited.device != device:
            self._slot_exited = torch.zeros((rows,), dtype=torch.bool, device=device)
        ring_rows = max(rows, min_rows)
        if self._ring is None or self._ring.device != device or self._ring.capacity < ring_rows:
            self._ring = _MetaRing(ring_rows, device)

    def ready(self, attn_groups=None) -> bool:
        layers = self._get_layers()[0]
        if not layers:
            return False
        cached = self._ready_cache
        if cached is not None and cached[0] is layers and cached[1] is attn_groups:
            return cached[2]
        result = _has_single_shared_attn_group(layers, attn_groups)
        self._ready_cache = (layers, attn_groups, result)
        return result

    def _get_layers(self):
        layers = self._owner.model.layers
        if not layers:
            return (), None
        first_cache = getattr(layers[0].self_attn.attn, "kv_cache", None)
        if not isinstance(first_cache, torch.Tensor) or not first_cache.numel():
            return (), None
        ptr = first_cache.untyped_storage().data_ptr()
        if self._layers_cache is not None and self._layers_cache[0] == ptr:
            return self._layers_cache[1], self._layers_cache[2]
        packed, layer_ptrs = self.build_layers()
        self._layers_cache = (ptr, packed, layer_ptrs)
        return packed, layer_ptrs

    def build_layers(self):
        packed = []
        for layer in self._owner.model.layers:
            owners = (layer.self_attn.attn, *layer.pass_caches)
            for owner in owners:
                impl = getattr(owner, "impl", None)
                if impl is not None and type(impl).__name__ != "TritonAttentionImpl":
                    return (), None
                if getattr(owner, "query_quant", None) is not None:
                    return (), None
                kv_dtype = str(getattr(owner, "kv_cache_dtype", "auto"))
                if not kv_cache_dtype_supports_packed_ouro(kv_dtype):
                    return (), None
            caches = tuple(getattr(owner, "kv_cache", None) for owner in owners)
            if any(not isinstance(cache, torch.Tensor) for cache in caches):
                return (), None
            view = _PagedView.from_passes(caches)
            if view is None:
                return (), None
            packed.append((view, tuple(owner.layer_name for owner in owners)))
        layers = tuple(packed)
        if not layers:
            return (), None
        first_view = layers[0][0]
        first_cache = first_view.cache
        if not first_cache.is_cuda:
            return layers, None
        uniform_cuda = (
            first_cache.stride(3) == 1
            and first_cache.element_size() in (1, 2, 4)
            and all(
                v.first_pages == first_view.first_pages
                and v.cache.shape == first_cache.shape
                and v.cache.stride() == first_cache.stride()
                and v.cache.dtype == first_cache.dtype
                for v, _ in layers[1:]
            )
        )
        if not uniform_cuda:
            return (), None
        layer_ptrs = torch.tensor(
            [v.cache.data_ptr() for v, _ in layers], dtype=torch.int64, device=first_cache.device
        )
        return layers, layer_ptrs

    def try_same_depth_backfill(self, depth: int, backfill, counts) -> bool:
        """Use the 1-launch multi-layer KV copy kernel on same-depth adaptive exits."""
        layers, layer_ptrs = self._get_layers()
        if layer_ptrs is None:
            return False
        base_slots = _shared_triton_slot_mapping(
            layers, getattr(get_forward_context(), "attn_metadata", None)
        )
        if base_slots is None:
            return False
        total_tokens = base_slots.numel()
        rows = [
            terminal for terminal, count in zip(backfill, counts, strict=True) for _ in range(count)
        ]
        device = base_slots.device
        exited = async_tensor_h2d(
            rows + [False] * (total_tokens - len(rows)), dtype=torch.bool, device=device
        )
        backfill_kv_pages(layer_ptrs, layers[0][0], base_slots, depth, exited)
        return True

    def _hidden_dtype(self) -> torch.dtype:
        embed = self._owner.model.embed_tokens
        return getattr(embed, "params_dtype", None) or embed.weight.dtype

    def warm(self, layers, layer_ptrs, step, input_ids, positions) -> None:
        tokens = positions.numel()
        device = positions.device
        self._ensure_buffers(device, self._hidden_dtype(), min_rows=tokens)
        assert self._ring is not None
        int_meta = torch.stack(
            (
                torch.arange(tokens, dtype=torch.long, device=device).clamp_(
                    max=self._max_num_reqs
                ),
                torch.zeros(tokens, dtype=torch.long, device=device),
                torch.zeros(tokens, dtype=torch.long, device=device),
            )
        )
        self._execute(
            step,
            input_ids,
            positions,
            int_meta,
            self._ring.no_exit_thresholds[:tokens],
            layers,
            layer_ptrs,
        )

    def run(self, step, input_ids, positions) -> torch.Tensor:
        spans = step.ordered_spans
        padded = positions.numel()
        num_reqs = len(spans)
        device = positions.device
        self._ensure_buffers(device, self._hidden_dtype(), min_rows=padded)
        assert (
            self._slot_hidden is not None
            and self._slot_survival is not None
            and self._slot_exited is not None
            and self._ring is not None
            and step.prepared_batch is not None
        )
        slot_ids = [row[1] for row in step.prepared_batch.row_keys]
        sparse = getattr(self._owner, "sparse_pool", None)

        # Migrate states arriving from a same-depth step into persistent MRv2 slots
        # while collecting per-row depths and host-gated exit thresholds.
        hidden_slots, hidden_rows = [], []
        surv_slots, surv_rows = [], []
        depths: list[int] = []
        planned_last: list[int] = []
        row_thresholds: list[float] = []
        needs_exit_check = False
        for i, span in enumerate(spans):
            depth = span.depth
            depths.append(depth)
            planned_last.append(1 if span.last_core else 0)
            if span.check_exit and not span.last_core and depth + 1 >= span.min_loops:
                assert span.exit_threshold is not None
                row_thresholds.append(span.exit_threshold)
                needs_exit_check = True
            else:
                row_thresholds.append(2.0)
            if depth == 0:
                # Reclaim any stale state left by an earlier async early exit on this request.
                req_states = step.states_by_request.get(span.request_id)
                if req_states:
                    if sparse is not None:
                        # A restart at the same position replaces this state too.
                        sparse.release(req_states.pop(span.token_start, None))
                    for pos in [p for p in req_states if p < span.token_start]:
                        stale = req_states.pop(pos)
                        if sparse is not None:
                            sparse.release(stale)
                continue
            state = step.states_by_request[span.request_id].pop(span.token_start)
            if sparse is not None:
                sparse.release(state)
            if state.hidden_states is not None:
                hidden_slots.append(slot_ids[i])
                hidden_rows.append(state.hidden_states)
            if span.check_exit and state.survival_probability is not None:
                surv_slots.append(slot_ids[i])
                surv_rows.append(state.survival_probability.reshape(1))
        hidden_idx = None
        if hidden_slots:
            hidden_idx = async_tensor_h2d(hidden_slots, dtype=torch.long, device=device)
            src = hidden_rows[0] if len(hidden_rows) == 1 else torch.cat(hidden_rows)
            self._slot_hidden.index_copy_(0, hidden_idx, src)
            self._slot_exited.index_fill_(0, hidden_idx, False)
        if surv_slots:
            surv_idx = (
                hidden_idx
                if hidden_idx is not None and surv_slots == hidden_slots
                else async_tensor_h2d(surv_slots, dtype=torch.long, device=device)
            )
            src = surv_rows[0] if len(surv_rows) == 1 else torch.cat(surv_rows)
            self._slot_survival.index_copy_(0, surv_idx, src.to(torch.float32))

        int_meta, thresholds = self._ring.copy(
            slot_ids,
            depths,
            planned_last,
            row_thresholds if needs_exit_check else None,
            padded,
            self._max_num_reqs,
        )
        layers, layer_ptrs = self._get_layers()
        hidden_states, exited_gpu, terminal_gpu = self._execute(
            step, input_ids, positions, int_meta, thresholds, layers, layer_ptrs
        )

        if step.async_adaptive_gate:
            step.terminal_mask_gpu = terminal_gpu[:num_reqs]
            for i, span in enumerate(spans):
                if not span.last_core:
                    step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                        _OuroState(hidden_states=None, slot=slot_ids[i])
                    )
            return hidden_states

        exited = exited_gpu[:num_reqs].tolist() if needs_exit_check else None
        for i, span in enumerate(spans):
            if span.last_core or (exited is not None and exited[i]):
                if span.check_exit:
                    step.exit_depths[span.request_id] = span.depth
            else:
                step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                    _OuroState(hidden_states=None, slot=slot_ids[i])
                )
        return hidden_states

    def _execute(self, step, input_ids, positions, int_meta, thresholds, layers, layer_ptrs):
        graphs = step.cudagraph_manager
        mode = (
            graphs.mode_for(step)
            if graphs is not None and getattr(graphs.config, "lora_config", None) is None
            else CUDAGraphMode.NONE
        )
        if mode is not CUDAGraphMode.FULL:
            return self._run_pass(input_ids, positions, int_meta, thresholds, layers, layer_ptrs)
        output, _ = graphs.run(
            ("packed_decode",),
            step,
            lambda meta_stack, pos, ids, thresh: self._run_pass(
                ids, pos, meta_stack, thresh, layers, layer_ptrs
            ),
            int_meta,
            positions,
            input_ids,
            thresholds,
            mode=CUDAGraphMode.FULL,
            stack_input_blocks=3,
            stack_output_blocks=0,
            positions_index=1,
        )
        return output

    def _run_pass(self, input_ids, positions, int_meta, thresholds, layers, layer_ptrs):
        assert (
            self._slot_hidden is not None
            and self._slot_survival is not None
            and self._slot_exited is not None
        )
        model = self._owner.model
        slots, depths, planned_last = int_meta[0], int_meta[1], int_meta[2]
        first_pass = depths.eq(0)
        already_exited = ~first_pass & self._slot_exited.index_select(0, slots)
        active = ~already_exited
        safe_positions = torch.where(already_exited, 0, positions)
        embedded = model.embed_input_ids(input_ids)
        previous = self._slot_hidden.index_select(0, slots)
        hidden_states = torch.where(first_pass.unsqueeze(-1), embedded, previous)
        metadata = get_forward_context().attn_metadata
        # Every layer shares the Triton group and the same per-pass page offsets.
        first_view, names = layers[0]
        entries = tuple(metadata[name] for name in names)
        layer_metadata = route_kv_pages(
            first_view,
            entries,
            depths,
            entries[0].query_start_loc,
            positions.numel(),
            1,
            padded=True,
        )
        # Superseded optimistic rows must neither write KV nor read unallocated blocks.
        layer_metadata = replace(
            layer_metadata,
            slot_mapping=torch.where(already_exited, -1, layer_metadata.slot_mapping),
            seq_lens=torch.where(already_exited, 1, layer_metadata.seq_lens),
        )
        residual = None
        for layer, (view, _) in zip(model.layers, layers, strict=True):
            hidden_states, residual = layer(
                safe_positions, hidden_states, residual, None, packed=(view, layer_metadata)
            )
        hidden_states, _ = model.norm(hidden_states, residual)
        new_hidden = torch.where(active.unsqueeze(-1), hidden_states, previous)
        self._slot_hidden.index_copy_(0, slots, new_hidden)

        hazards = model.early_exit_gate(hidden_states).float().sigmoid().squeeze(-1)
        prev_surv = self._slot_survival.index_select(0, slots)
        prev_surv.masked_fill_(first_pass, 1.0)
        survival = prev_surv * (1.0 - hazards)
        new_surv = torch.where(active, survival, prev_surv)
        self._slot_survival.index_copy_(0, slots, new_surv)
        exited = (
            active
            & ((1.0 - survival) >= thresholds)
            & (depths < self._owner.config.total_ut_steps - 1)
        )
        new_exited = already_exited | exited
        self._slot_exited.index_copy_(0, slots, new_exited)
        if layer_ptrs is not None:
            base_slots = _shared_triton_slot_mapping(layers, metadata)
            assert base_slots is not None, "Ouro packed decode requires one shared Triton KV group"
            backfill_kv_pages(layer_ptrs, first_view, base_slots, depths, exited)
        terminal = (active & planned_last.bool()) | exited
        return hidden_states, exited, terminal
