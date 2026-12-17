"""ARLoop's recurrent Block Sliding-Window AttnRes execution on vLLM."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from vllm import _custom_ops as vllm_ops
from vllm import ir
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.llama import LlamaMLP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.platforms import current_platform

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.arloop.attnres import attnres_route
from vllm_rlt.models.arloop.config import _VE_GATE_CHANNELS, ARLoopConfig
from vllm_rlt.models.arloop.model_state import (
    LoopARLoopModelState,
    _ARLoopBatchState,
    _ARLoopState,
    store_arloop_states,
)
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.sequence import IntermediateTensors

_FUSED_QKNORM_ROPE_DIMS = (64, 128, 256)
_QK_NORM_EPS = float(torch.finfo(torch.float32).eps)
__all__ = ["ARLoopConfig", "LoopARLoopForCausalLM", "LoopARLoopModelState"]


def _single_step_decode(spans: tuple[LoopSpan, ...]) -> bool:
    if len(spans) != 1 or getattr(current_platform, "device_type", None) != "npu":
        return False
    span = spans[0]
    return (
        span.fused_loops == 3
        and span.depth == 0
        and span.last_core
        and span.sample
        and not span.prefill
        and span.token_count == 1
        and not span.check_exit
        and not span.explicit_position
        and span.block_start is None
        and span.input_token is None
        and not span.draft_coda
        and not span.propose_draft
    )


def _build_attnres_schedule(
    num_hidden_layers: int,
    attnres_block_size: int,
    sw_blocks: int,
) -> tuple[tuple[int, ...], tuple[bool, ...], tuple[int, ...]]:
    """Precompute active closed-block counts and block-close transitions for all sublayers.

    Slots layout is ``[b0, recent_0, ..., recent_{sw_blocks-2}, partial]`` with width
    ``W = sw_blocks + 1``. Active non-partial slots always occupy the contiguous prefix
    ``slots[:, :num_blocks]`` while ``partial`` sits at ``slots[:, -1]``.

    Returns:
        ``(num_blocks, closes_block, write_slot)`` where:
        - ``num_blocks`` has length ``2 * num_hidden_layers + 1``, indexed by sublayer
          ``2 * effective`` (attn), ``2 * effective + 1`` (MLP), and
          ``2 * num_hidden_layers`` (final routing).
        - ``closes_block[effective]`` is True when the current partial closes right
          after attention routing at ``effective``.
        - ``write_slot[effective]`` is the destination closed-block slot (``>= 1``),
          ``-1`` when the recent window is full and must shift left before writing
          slot ``W - 2``, or ``0`` when no closed-block write is needed.
    """
    recent_cap = sw_blocks - 1
    layers_per_block = attnres_block_size // 2
    num_blocks: list[int] = []
    closes: list[bool] = []
    write_slots: list[int] = []
    num_closed = 0

    for effective in range(num_hidden_layers):
        num_blocks.append(1 + min(num_closed, recent_cap))
        should_close = effective > 0 and effective % layers_per_block == 0
        closes.append(should_close)
        if should_close:
            if recent_cap == 0:
                write_slots.append(0)
            elif num_closed < recent_cap:
                write_slots.append(1 + num_closed)
            else:
                write_slots.append(-1)
            num_closed += 1
        else:
            write_slots.append(0)
        num_blocks.append(1 + min(num_closed, recent_cap))

    num_blocks.append(1 + min(num_closed, recent_cap))
    return tuple(num_blocks), tuple(closes), tuple(write_slots)


class ARLoopAttention(nn.Module):
    """Shared QKV/O projections with per-pass vLLM Attention KV caches."""

    def __init__(
        self,
        config: ARLoopConfig,
        layer_idx: int,
        *,
        cache_config: Any,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        proj = self.qkv_proj
        self.num_heads = proj.num_heads
        self.num_kv_heads = proj.num_kv_heads
        kv_shard = proj.tp_rank // proj.num_kv_head_replicas
        self.kv_head_start = kv_shard * self.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qk_norm: RMSNorm | None = (
            RMSNorm(self.head_dim, eps=_QK_NORM_EPS, has_weight=False) if config.qk_norm else None
        )
        self._use_fused_qk_norm_rope = config.qk_norm and self.head_dim in _FUSED_QKNORM_ROPE_DIMS

        self.c_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "c_proj"),
        )

        has_ve = layer_idx % 2 == (config.physical_layers - 1) % 2
        self.ve_gate: nn.Linear | None = (
            nn.Linear(_VE_GATE_CHANNELS, self.num_kv_heads, bias=False) if has_ve else None
        )

        self.pass_attns = nn.ModuleList(
            [
                Attention(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, f"pass{depth}"),
                )
                for depth in range(config.loop_count)
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions_i64: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        value_embedding: torch.Tensor,
        depth: int,
        qk_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        if (
            qkv.is_cuda
            and self._use_fused_qk_norm_rope
            and qkv.dtype in (torch.float16, torch.bfloat16)
        ):
            assert qk_norm_weight is not None
            vllm_ops.fused_qk_norm_rope(
                qkv,
                self.num_heads,
                self.num_kv_heads,
                self.num_kv_heads,
                self.head_dim,
                _QK_NORM_EPS,
                qk_norm_weight,
                qk_norm_weight,
                cos_sin_cache,
                False,
                positions_i64,
            )
            q_2d, k_2d, v_2d = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        else:
            qk_size = self.q_size + self.kv_size
            qk_2d, v_2d = qkv.split([qk_size, self.kv_size], dim=-1)
            qk = qk_2d.view(num_tokens, self.num_heads + self.num_kv_heads, self.head_dim)
            if qk.is_cuda:
                vllm_ops.rotary_embedding(
                    positions_i64,
                    qk,
                    None,
                    self.head_dim,
                    cos_sin_cache,
                    False,
                )
                if self.qk_norm is not None:
                    # Call vLLM's C++ RMSNorm directly because ARLoop is not
                    # torch.compile-d and vLLM's default Inductor IR priority
                    # routes RMSNorm(has_weight=False) to unfused PyTorch ops.
                    qk_out = torch.empty(qk.shape, device=qk.device, dtype=qk.dtype)
                    vllm_ops.rms_norm(qk_out, qk, None, _QK_NORM_EPS)
                    qk = qk_out
            else:
                # Preserve ARLoop's FP32 rotation before the BF16 cast on Ascend.
                on_npu = qk.device.type == "npu"
                qk, _ = RotaryEmbedding.forward_static(
                    positions_i64,
                    qk.float() if on_npu else qk,
                    None,
                    self.head_dim,
                    self.head_dim,
                    cos_sin_cache,
                    False,
                )
                qk = qk.view(num_tokens, self.num_heads + self.num_kv_heads, self.head_dim)
                if on_npu:
                    qk = qk.to(qkv.dtype)
                    if self.qk_norm is not None:
                        qk = nn.functional.rms_norm(qk, (self.head_dim,))
                elif self.qk_norm is not None:
                    qk = self.qk_norm(qk)
            q_2d, k_2d = qk.reshape(num_tokens, qk_size).split([self.q_size, self.kv_size], dim=-1)

        if self.ve_gate is not None:
            v_3d = v_2d.view(num_tokens, self.num_kv_heads, self.head_dim)
            ve = value_embedding.view(num_tokens, self.total_num_kv_heads, self.head_dim)
            if self.num_kv_heads != self.total_num_kv_heads:
                ve = ve[:, self.kv_head_start : self.kv_head_start + self.num_kv_heads]
            gate = 2.0 * torch.sigmoid(self.ve_gate(hidden_states[..., :_VE_GATE_CHANNELS]))
            v_2d = (v_3d + gate.unsqueeze(-1) * ve.to(v_3d.dtype)).reshape(num_tokens, self.kv_size)

        attn_output = self.pass_attns[depth](q_2d, k_2d, v_2d)
        output, _ = self.c_proj(attn_output)
        return output


class ARLoopBlock(nn.Module):
    """One shared physical transformer block."""

    def __init__(
        self,
        config: ARLoopConfig,
        layer_idx: int,
        *,
        cache_config: Any,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = ARLoopAttention(
            config,
            layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "attn"),
        )
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act="silu",
            quant_config=quant_config,
            bias=False,
            prefix=maybe_prefix(prefix, "mlp"),
        )


class LoopARLoopForCausalLM(nn.Module):
    """vLLM-RLT loop adapter for ARLoopForCausalLM (0.6B & 1.2B/1.3B)."""

    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_core_fast_path = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            ".mlp.fc.": ".mlp.gate_up_proj.",
            ".mlp.proj.": ".mlp.down_proj.",
        },
        orig_to_new_stacked={
            ".attn.c_q.": (".attn.qkv_proj.", "q"),
            ".attn.c_k.": (".attn.qkv_proj.", "k"),
            ".attn.c_v.": (".attn.qkv_proj.", "v"),
        },
    )

    cos_sin_cache: torch.Tensor
    qk_norm_weight: torch.Tensor | None

    @staticmethod
    def get_model_state_cls() -> type:
        if getattr(current_platform, "device_type", None) == "npu":
            from vllm_rlt.models.arloop.npu_state import LoopARLoopAscendModelState

            return LoopARLoopAscendModelState
        return LoopARLoopModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast(ARLoopConfig, vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.quant_config = quant_config
        self.num_slots = config.sw_blocks + 1
        self.recent_cap = config.sw_blocks - 1

        kv_dim = config.num_key_value_heads * config.head_dim
        wte = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "transformer.wte"),
        )
        blocks = nn.ModuleList(
            [
                ARLoopBlock(
                    config,
                    i,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, f"transformer.h.{i}"),
                )
                for i in range(config.physical_layers)
            ]
        )
        ln_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.transformer = nn.ModuleDict({"wte": wte, "h": blocks, "ln_f": ln_f})
        self.shared_value_embedding = VocabParallelEmbedding(
            config.vocab_size,
            kv_dim,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "shared_value_embedding"),
        )

        num_sublayers = 2 * config.num_hidden_layers
        self.attnres_queries = nn.Parameter(torch.zeros(num_sublayers, config.hidden_size))
        self.attnres_norm_weights = nn.Parameter(torch.ones(num_sublayers, config.hidden_size))
        self.final_attnres_query = nn.Parameter(torch.zeros(config.hidden_size))
        self.final_attnres_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(wte)
        self.logits_processor = LogitsProcessor(config.vocab_size, soft_cap=config.logit_softcap)

        num_blocks, closes_block, write_slots = _build_attnres_schedule(
            config.num_hidden_layers,
            config.attnres_block_size,
            config.sw_blocks,
        )
        self._num_blocks = num_blocks
        self._closes_block = closes_block
        self._write_slots = write_slots

        max_pos = max(
            config.max_position_embeddings,
            int(getattr(vllm_config.model_config, "max_model_len", 0) or 0),
        )
        if config.rope_condense_ratio != 1:
            factor = float(config.rope_condense_ratio)
            rope = get_rope(
                head_size=config.head_dim,
                max_position=math.ceil(max_pos / factor),
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "linear",
                    "factor": factor,
                    "rope_theta": config.rope_theta,
                },
                dtype=torch.float32,
            )
        else:
            rope = get_rope(
                head_size=config.head_dim,
                max_position=max_pos,
                is_neox_style=False,
                rope_parameters={"rope_theta": config.rope_theta},
                dtype=torch.float32,
            )
        # Keep the RoPE table in FP32 and clone off vLLM's global cache so device moves stay local.
        self.register_buffer(
            "cos_sin_cache",
            rope.cos_sin_cache.to(torch.float32).contiguous().clone(),
            persistent=False,
        )
        model_dtype = (
            vllm_config.model_config.dtype
            if isinstance(vllm_config.model_config.dtype, torch.dtype)
            else None
        )
        qk_norm_weight = (
            torch.ones(config.head_dim, dtype=model_dtype)
            if config.qk_norm and config.head_dim in _FUSED_QKNORM_ROPE_DIMS
            else None
        )
        self.register_buffer("qk_norm_weight", qk_norm_weight, persistent=False)

        self._scratch_slots: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._scratch_ve: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._core_graph_fns: tuple[Callable[..., torch.Tensor], ...] = tuple(
            self._make_core_graph_fn(depth) for depth in range(config.loop_count)
        )

    def _make_core_graph_fn(self, depth: int) -> Callable[..., torch.Tensor]:
        if depth == 0 and self.config.loop_count == 1:
            return self._graph_core_single
        if depth == 0:
            return self._graph_core_d0
        if depth + 1 == self.config.loop_count:
            return partial(self._graph_core_last, depth=depth)
        return partial(self._graph_core_mid, depth=depth)

    def clear_scratch_buffers(self) -> None:
        self._scratch_slots.clear()
        self._scratch_ve.clear()

    def _get_scratch_slots(self, tokens: int, ref: torch.Tensor) -> torch.Tensor:
        dtype = self.attnres_queries.dtype
        key = (tokens, dtype, ref.device)
        buf = self._scratch_slots.get(key)
        if buf is None:
            buf = torch.zeros(
                (tokens, self.num_slots, self.config.hidden_size),
                dtype=dtype,
                device=ref.device,
            )
            self._scratch_slots[key] = buf
        return buf

    def _get_scratch_ve(self, tokens: int, ref: torch.Tensor) -> torch.Tensor:
        dtype = self.attnres_queries.dtype
        key = (tokens, dtype, ref.device)
        buf = self._scratch_ve.get(key)
        if buf is None:
            kv_dim = self.config.num_key_value_heads * self.config.head_dim
            buf = torch.zeros((tokens, kv_dim), dtype=dtype, device=ref.device)
            self._scratch_ve[key] = buf
        return buf

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded: torch.Tensor = self.transformer["wte"](input_ids)
        if self.config.embedding_scale != 1.0:
            embedded = embedded * self.config.embedding_scale
        return embedded

    def _init_entry_state(
        self,
        input_ids: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        ve_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embed_input_ids(input_ids)
        ve: torch.Tensor = self.shared_value_embedding(input_ids)
        if ve_out is not None:
            ve_out.copy_(ve)
            ve = ve_out
        if slots is None:
            slots = embedded.new_zeros((embedded.shape[0], self.num_slots, embedded.shape[-1]))
        else:
            slots.zero_()
        slots[:, 0] = embedded
        slots[:, -1] = embedded
        return slots, ve

    def _graph_core_single(
        self,
        slots: torch.Tensor,
        _ve: torch.Tensor | None,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        slots, ve = self._init_entry_state(input_ids, slots=slots)
        self._run_pass(0, slots, ve, positions)
        return self._finalize(slots)

    def _graph_core_d0(
        self,
        slots: torch.Tensor,
        _ve: torch.Tensor | None,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        ve_buf = self._get_scratch_ve(input_ids.shape[0], input_ids)
        slots, ve = self._init_entry_state(input_ids, slots=slots, ve_out=ve_buf)
        self._run_pass(0, slots, ve, positions)
        return ve

    def _graph_core_mid(
        self,
        slots: torch.Tensor,
        ve: torch.Tensor,
        _input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        depth: int,
    ) -> torch.Tensor:
        self._run_pass(depth, slots, ve, positions)
        return slots[:, -1, :]

    def _graph_core_last(
        self,
        slots: torch.Tensor,
        ve: torch.Tensor,
        _input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        depth: int,
    ) -> torch.Tensor:
        self._run_pass(depth, slots, ve, positions)
        return self._finalize(slots)

    def _run_pass(
        self,
        depth: int,
        slots: torch.Tensor,
        ve: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.config.rms_norm_eps
        physical_layers = self.config.physical_layers
        blocks = cast(nn.ModuleList, self.transformer["h"])
        num_blocks_schedule = self._num_blocks
        num_slots = self.num_slots
        recent_cap = self.recent_cap
        positions_i64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)
        cos_sin_cache = self.cos_sin_cache
        qk_norm_weight = self.qk_norm_weight

        for layer_idx, raw_block in enumerate(blocks):
            block = cast(ARLoopBlock, raw_block)
            effective = depth * physical_layers + layer_idx
            attn_sub = 2 * effective
            mlp_sub = attn_sub + 1

            h = attnres_route(
                slots,
                self.attnres_queries[attn_sub],
                self.attnres_norm_weights[attn_sub],
                num_blocks_schedule[attn_sub],
                eps,
                output_norm_weight=block.attn_norm.weight,
            )

            closes = self._closes_block[effective]
            if closes:
                write_slot = self._write_slots[effective]
                if write_slot > 0:
                    slots[:, write_slot] = slots[:, -1]
                elif write_slot == -1:
                    if recent_cap > 1:
                        slots[:, 1 : num_slots - 2] = slots[:, 2 : num_slots - 1].clone()
                    slots[:, num_slots - 2] = slots[:, -1]

            attn_out = block.attn(h, positions_i64, cos_sin_cache, ve, depth, qk_norm_weight)
            if closes:
                slots[:, -1] = attn_out
            else:
                slots[:, -1].add_(attn_out)

            h = attnres_route(
                slots,
                self.attnres_queries[mlp_sub],
                self.attnres_norm_weights[mlp_sub],
                num_blocks_schedule[mlp_sub],
                eps,
                output_norm_weight=block.mlp_norm.weight,
            )
            slots[:, -1].add_(block.mlp(h))

        return slots

    def _finalize(self, slots: torch.Tensor) -> torch.Tensor:
        ln_f = cast(RMSNorm, self.transformer["ln_f"])
        routed = attnres_route(
            slots,
            self.final_attnres_query,
            self.final_attnres_norm.weight,
            self._num_blocks[-1],
            self.config.rms_norm_eps,
        )
        return cast(
            torch.Tensor,
            ir.ops.rms_norm.impls["native"].impl_fn(routed, ln_f.weight, ln_f.variance_epsilon),
        )

    @staticmethod
    def _stash_nonterminal_state(
        step: LoopExecution,
        prepared: PreparedBatch | None,
        slots: torch.Tensor,
        ve: torch.Tensor,
        *,
        from_graph: bool,
    ) -> None:
        if prepared is not None:
            prepared.packed_state = _ARLoopBatchState(
                slots,
                ve,
                step.ordered_spans,
                step.states_by_request,
                from_graph=from_graph,
            )
        else:
            store_arloop_states(
                step.states_by_request,
                step.ordered_spans,
                slots,
                ve,
                clone=from_graph,
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step = loop_execution.get()

        if step is None:
            if input_ids is None:
                raise ValueError("ARLoop requires input_ids for token-dependent value embeddings")
            slots, ve = self._init_entry_state(input_ids)
            for depth in range(self.config.loop_count):
                slots = self._run_pass(depth, slots, ve, positions)
            return self._finalize(slots)

        spans = step.ordered_spans
        depth = spans[0].depth
        loops = spans[0].fused_loops
        if any(span.depth != depth or span.fused_loops != loops for span in spans[1:]):
            raise ValueError("ARLoop requires a separate forward for each CORE depth")
        if loops > 1 and (
            step.op is not LoopOp.CORE
            or step.explicit_positions
            or positions.shape[0] != 1
            or loops != self.config.loop_count
            or not _single_step_decode(spans)
        ):
            raise ValueError("ARLoop multi-pass spans require one fixed-depth decode token")
        is_last = depth + loops == self.config.loop_count
        tokens = positions.shape[0]
        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None

        graphs = step.cudagraph_manager
        graph_mode = graphs.mode_for(step) if graphs is not None else CUDAGraphMode.NONE
        use_full_graph = (
            graphs is not None
            and graph_mode is CUDAGraphMode.FULL
            and (graphs.warming_up or tokens in graphs.full_decode_sizes)
        )

        if depth == 0:
            if input_ids is None:
                raise ValueError(
                    "ARLoop requires input_ids at depth 0 for token-dependent value embeddings"
                )
            if prepared is not None:
                prepared.unpack_state()
            if use_full_graph:
                assert graphs is not None
                slots = self._get_scratch_slots(tokens, positions)
                if not is_last:
                    # Pre-allocate persistent VE buffer outside the CUDA graph memory pool
                    # so subsequent depth replays cannot overwrite depth-0 VE outputs.
                    self._get_scratch_ve(tokens, positions)
                out, _ = graphs.run(
                    ("core", 0),
                    step,
                    self._core_graph_fns[0],
                    slots,
                    None,
                    input_ids,
                    positions,
                    mode=graph_mode,
                    stack_input_blocks=0,
                    stack_output_blocks=0 if is_last else tokens,
                    positions_index=3,
                )
                if is_last:
                    return out
                ve = out
                if step.graph_stack is not None:
                    slots = step.graph_stack
                self._stash_nonterminal_state(step, prepared, slots, ve, from_graph=True)
                return slots[:, -1, :]

            slots, ve = self._init_entry_state(input_ids)
            # Complete every scheduled pass even when capture was unavailable.
            for pass_depth in range(loops):
                slots = self._run_pass(pass_depth, slots, ve, positions)
            if is_last:
                return self._finalize(slots)
            self._stash_nonterminal_state(step, prepared, slots, ve, from_graph=False)
            return slots[:, -1, :]

        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _ARLoopBatchState)
            assert prepared is not None
            prepared.packed_state = None
            slots, ve = pending.slots, pending.ve
        else:
            slots, ve = self._pop_core_states(step, tokens)

        if use_full_graph:
            assert graphs is not None
            out, _ = graphs.run(
                ("core", depth),
                step,
                self._core_graph_fns[depth],
                slots,
                ve,
                None,
                positions,
                mode=graph_mode,
                stack_input_blocks=tokens,
                stack_output_blocks=0 if is_last else tokens,
                positions_index=3,
            )
            if is_last:
                return out
            if step.graph_stack is not None:
                slots = step.graph_stack
            self._stash_nonterminal_state(step, prepared, slots, ve, from_graph=True)
            return out

        slots = self._run_pass(depth, slots, ve, positions)
        if is_last:
            return self._finalize(slots)

        self._stash_nonterminal_state(step, prepared, slots, ve, from_graph=False)
        return slots[:, -1, :]

    @staticmethod
    def _pop_core_states(
        step: LoopExecution,
        total_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        states: list[_ARLoopState] = []
        for span in step.ordered_spans:
            saved = step.states_by_request[span.request_id].pop(span.token_start)
            assert isinstance(saved, _ARLoopState)
            states.append(saved)
        first = states[0]
        if len(states) == 1 and first.slots.shape[0] == total_rows:
            return first.slots, first.ve
        slots = first.slots.new_empty((total_rows, *first.slots.shape[1:]))
        ve = first.ve.new_empty((total_rows, *first.ve.shape[1:]))
        if len(states) == 1:
            live_rows = first.slots.shape[0]
            slots[:live_rows].copy_(first.slots)
            ve[:live_rows].copy_(first.ve)
        else:
            live_rows = sum(s.slots.shape[0] for s in states)
            torch.cat([s.slots for s in states], dim=0, out=slots[:live_rows])
            torch.cat([s.ve for s in states], dim=0, out=ve[:live_rows])
        if live_rows < total_rows:
            slots[live_rows:].zero_()
            ve[live_rows:].zero_()
        return slots, ve

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_attnres_norms: set[int] = set()
        expected_norms = 2 * self.config.num_hidden_layers

        def _standard_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if name == "lm_head.weight" and self.config.tie_word_embeddings:
                    continue

                if name.startswith("attnres_norms.") and name.endswith(".weight"):
                    idx = int(name.split(".")[1])
                    if not 0 <= idx < expected_norms:
                        raise ValueError(f"Out-of-range attnres_norms index in weight {name!r}")
                    self.attnres_norm_weights.data[idx].copy_(loaded_weight)
                    loaded_attnres_norms.add(idx)
                    continue

                if name.endswith(".attn.ve_gate.weight"):
                    param = params_dict[name]
                    layer_idx = int(name.split(".")[2])
                    blocks = cast(nn.ModuleList, self.transformer["h"])
                    attn = cast(ARLoopBlock, blocks[layer_idx]).attn
                    if attn.num_kv_heads != attn.total_num_kv_heads:
                        loaded_weight = loaded_weight[
                            attn.kv_head_start : attn.kv_head_start + attn.num_kv_heads
                        ]
                    default_weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

                yield name, loaded_weight

        loader = AutoWeightsLoader(self)
        loaded_params.update(
            loader.load_weights(_standard_weights(), mapper=self.hf_to_vllm_mapper)
        )

        if len(loaded_attnres_norms) == expected_norms:
            loaded_params.add("attnres_norm_weights")
        elif loaded_attnres_norms:
            raise ValueError(
                f"Incomplete attnres_norms weights: loaded {len(loaded_attnres_norms)} of "
                f"{expected_norms}"
            )

        return loaded_params
