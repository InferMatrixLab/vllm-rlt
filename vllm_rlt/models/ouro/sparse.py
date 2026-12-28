"""Token-owned reference slots for fixed-depth Ouro decode on one model stream."""

import math

import torch

from vllm_rlt.ops.ouro_sparse_attention import ReferenceLayer, SplitWorkspace


def validate_sparse_config(config, options):
    if options.ouro_sparse_mode == "off":
        return
    cache = config.cache_config
    model = config.model_config
    if cache.enable_prefix_caching:
        raise ValueError("sparse Ouro requires enable_prefix_caching=False")
    if model.dtype != torch.bfloat16 or cache.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("sparse Ouro requires bfloat16 model and KV cache")
    if config.parallel_config.tensor_parallel_size != 1:
        raise ValueError("sparse Ouro requires tensor_parallel_size=1")
    if getattr(model.hf_config, "sliding_window", None) is not None:
        raise ValueError("sparse Ouro requires full causal attention")
    if model.hf_config.total_ut_steps < 3:
        raise ValueError("sparse Ouro requires total_ut_steps >= 3")
    # EngineCore resolves automatic layout after loading weights, before KV binding.
    if cache.kv_cache_layout is not None and cache.get_resolved_kv_cache_layout().name != "LBNHC":
        raise ValueError("sparse Ouro requires LBNHC KV layout")
    backend = config.attention_config.backend
    if backend is not None and getattr(backend, "name", backend) != "TRITON_ATTN":
        raise ValueError("sparse Ouro requires TRITON_ATTN")


class OuroSparseReferencePool:
    """Persistent references live from P2 submission through the final consumer.

    Slot reuse is ordered by the model stream, including replay. Only the pinned
    host staging rows need events to prevent CPU reuse before DMA completes.
    """

    def __init__(self, max_slots, num_layers, heads, dim, max_seq_len, device, options):
        self.options = options
        self.pad_slot = max_slots
        self._free = list(reversed(range(max_slots)))
        self.k_max = math.ceil(max_seq_len * options.ouro_sparse_ratio)
        shape = (max_slots + 1, num_layers)
        self.selected_count = torch.zeros(shape, dtype=torch.int32, device=device)
        self.selected_pos = self.selected_count.new_full((*shape, heads, self.k_max), -1)
        self.mass = torch.zeros((*shape, heads), dtype=torch.float32, device=device)
        self.bg_out = self.mass.new_zeros((*shape, heads, dim))
        self.scores = self.mass.new_empty((max_slots, heads, max_seq_len))
        self.lse = self.mass.new_empty((max_slots, heads))
        self.splits = 32
        self.workspace = SplitWorkspace(self.scores, self.lse, dim, self.splits)
        self.ref_slots_gpu = self.selected_count.new_full((max_slots,), self.pad_slot)
        pin = self.ref_slots_gpu.is_cuda
        self._host = torch.empty((8, max_slots), dtype=torch.int32, pin_memory=pin, device="cpu")
        self._host_rows = self._host.numpy()
        self._events = [torch.cuda.Event() if pin else None for _ in range(len(self._host))]
        self._next = 0

    @classmethod
    def for_model(cls, config, layers, options):
        validate_sparse_config(config, options)
        for layer in layers:
            for attn in (layer.self_attn.attn, *layer.pass_caches):
                if attn.get_attn_backend().get_name() != "TRITON_ATTN":
                    raise ValueError("sparse Ouro requires TRITON_ATTN at every depth")
                if attn.sliding_window is not None:
                    raise ValueError("sparse Ouro requires full causal attention")
        first = layers[0].self_attn.attn
        return cls(
            config.scheduler_config.max_num_seqs,
            len(layers),
            first.num_heads,
            first.head_size,
            config.model_config.max_model_len,
            config.device_config.device,
            options,
        )

    @property
    def available(self):
        return len(self._free)

    def layer(self, index, rows):
        return ReferenceLayer(
            self.ref_slots_gpu[:rows],
            self.selected_pos[:, index],
            self.selected_count[:, index],
            self.mass[:, index],
            self.bg_out[:, index],
        )

    def release(self, state):
        if state is not None and state.sparse_slot is not None:
            self._free.append(state.sparse_slot)
            state.sparse_slot = None

    def clear_stale(self, step):
        for span in step.ordered_spans:
            states = step.states_by_request.get(span.request_id, {})
            # Older dense prefill chunks may still be active.
            for pos, state in list(states.items()):
                if pos <= span.token_start and state.sparse_slot is not None:
                    self.release(states.pop(pos))

    def stage_slots(self, slots, padded):
        if not len(slots) <= padded <= self.pad_slot:
            raise ValueError("invalid Ouro sparse batch size")
        if len(set(slots)) != len(slots) or any(not 0 <= slot < self.pad_slot for slot in slots):
            raise ValueError("invalid or aliased Ouro sparse slot")
        i = self._next
        self._next = (i + 1) % len(self._events)
        event = self._events[i]
        if event is not None and not event.query():
            event.synchronize()
        self._host_rows[i, : len(slots)] = slots
        self._host_rows[i, len(slots) : padded] = self.pad_slot
        self.ref_slots_gpu[:padded].copy_(self._host[i, :padded], non_blocking=True)
        if event is not None:
            event.record()

    def prepare(self, step, states, padded):
        """Return dense (0), capture (1) or consume (2) for this physical batch."""
        spans = step.ordered_spans
        depth = spans[0].depth
        if depth == 0:
            self.clear_stale(step)
            return 0
        if depth > 3 or any(
            s.depth != depth
            or s.prefill
            or s.token_count != 1
            or s.check_exit
            or s.block_start is not None
            or s.propose_draft
            for s in spans
        ):
            return 0
        stage = 1 if depth == 1 else 2
        if getattr(step.cudagraph_manager, "warming_up", False):
            # No fictitious request ever owns a live slot during graph capture.
            self.ref_slots_gpu[:padded].fill_(self.pad_slot)
            return stage
        if depth == 1:
            owners = {id(s) for s in states if s.sparse_slot is None}
            if not len(owners) == len(states) == len(spans) <= self.available:
                raise RuntimeError("Ouro sparse reference ownership mismatch")
            # Commit ownership only after staging succeeds.
            slots = self._free[-len(states) :]
            slots.reverse()
            self.stage_slots(slots, padded)
            for state in states:
                state.sparse_slot = self._free.pop()
        else:
            slots = [s.sparse_slot for s in states]
            if None in slots:
                return 0
            self.stage_slots(slots, padded)
        return stage

    def finish(self, spans, states, stage):
        # Dense fallback abandons the reference for the rest of this token.
        for span, state in zip(spans, states, strict=True):
            if not stage or span.last_core or span.depth >= 3:
                self.release(state)
