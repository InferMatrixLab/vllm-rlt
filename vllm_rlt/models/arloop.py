"""ARLoop's recurrent Block Sliding-Window AttnRes execution on vLLM."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm import _custom_ops as vllm_ops
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.math_utils import round_up
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_rlt.ops.attnres import attnres_route
from vllm_rlt.ops.rope_qk_norm import rope_qk_norm
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore, loop_execution

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.sequence import IntermediateTensors
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.worker.model_runner import LoopModelRunner

_VE_GATE_CHANNELS = 32
_FUSED_QKNORM_ROPE_DIMS = (64, 128, 256)


class ARLoopConfig(PretrainedConfig):
    """Hugging Face configuration for ARLoop (0.6B & 1.2B/1.3B)."""

    model_type = "arloop"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 2048,
        intermediate_size: int = 5632,
        physical_layers: int = 24,
        loop_count: int = 3,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        max_position_embeddings: int = 4096,
        rope_theta: float = 50000.0,
        rope_condense_ratio: int = 1,
        rms_norm_eps: float = 1e-5,
        attnres_block_size: int = 24,
        sw_blocks: int = 3,
        qk_norm: bool = True,
        embedding_scale: float = 1.0,
        logit_softcap: float | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("num_hidden_layers", None)
        kwargs["tie_word_embeddings"] = True
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.physical_layers = physical_layers
        self.loop_count = loop_count
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_condense_ratio = rope_condense_ratio
        self.rms_norm_eps = rms_norm_eps
        self.attnres_block_size = attnres_block_size
        self.sw_blocks = sw_blocks
        self.qk_norm = qk_norm
        self.embedding_scale = embedding_scale
        self.logit_softcap = logit_softcap
        self.use_cache = use_cache
        self.num_hidden_layers = physical_layers * loop_count
        self.head_dim = hidden_size // num_attention_heads

        if physical_layers < 1 or loop_count < 1:
            raise ValueError("physical_layers and loop_count must be positive")
        if hidden_size % num_attention_heads or num_attention_heads % num_key_value_heads:
            raise ValueError("Invalid grouped-query attention dimensions")
        if self.head_dim % 2 or hidden_size < _VE_GATE_CHANNELS:
            raise ValueError("RoPE needs even head_dim; value gating needs hidden_size >= 32")
        if attnres_block_size < 2 or attnres_block_size % 2 or sw_blocks < 1:
            raise ValueError("Invalid residual block/window size")


def _build_attnres_schedule(
    num_hidden_layers: int,
    attnres_block_size: int,
    sw_blocks: int,
) -> tuple[torch.Tensor, tuple[bool, ...], tuple[int, ...]]:
    """Precompute active slot masks and block-close transitions for all sublayers.

    Slots layout is ``[b0, recent_0, ..., recent_{sw_blocks-2}, partial]`` with width
    ``W = sw_blocks + 1``.

    Returns:
        ``(slot_masks, closes_block, write_slot)`` where:
        - ``slot_masks`` has shape ``[2 * num_hidden_layers + 1, W]`` (bool),
          indexed by sublayer ``2 * effective`` (attn), ``2 * effective + 1`` (MLP),
          and ``2 * num_hidden_layers`` (final routing).
        - ``closes_block[effective]`` is True when the current partial closes right
          after attention routing at ``effective``.
        - ``write_slot[effective]`` is the destination closed-block slot (``>= 1``),
          ``-1`` when the recent window is full and must shift left before writing
          slot ``W - 2``, or ``0`` when no closed-block write is needed.
    """
    num_slots = sw_blocks + 1
    recent_cap = sw_blocks - 1
    layers_per_block = attnres_block_size // 2
    masks = torch.zeros((2 * num_hidden_layers + 1, num_slots), dtype=torch.bool)
    closes: list[bool] = []
    write_slots: list[int] = []
    num_closed = 0

    def _fill_mask(row: int, closed_count: int) -> None:
        masks[row, 0] = True
        masks[row, num_slots - 1] = True
        for c in range(min(closed_count, recent_cap)):
            masks[row, 1 + c] = True

    for effective in range(num_hidden_layers):
        _fill_mask(2 * effective, num_closed)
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
        _fill_mask(2 * effective + 1, num_closed)

    _fill_mask(2 * num_hidden_layers, num_closed)
    return masks, tuple(closes), tuple(write_slots)


class ARLoopRMSNorm(nn.Module):
    """ARLoop RMSNorm preserving FP32 statistics and post-cast weight multiply."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            x32 = hidden_states.float()
            normed = x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(hidden_states.dtype) * self.weight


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
        self.qk_norm = config.qk_norm

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        if self.total_num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.total_num_heads}) must be divisible by TP ({tp_size})"
            )
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size != 0:
                raise ValueError(
                    f"num_key_value_heads ({self.total_num_kv_heads}) must be divisible by TP "
                    f"({tp_size})"
                )
            self.num_kv_heads = self.total_num_kv_heads // tp_size
            self.kv_head_start = tp_rank * self.num_kv_heads
        else:
            if tp_size % self.total_num_kv_heads != 0:
                raise ValueError(
                    f"TP ({tp_size}) must be divisible by num_key_value_heads "
                    f"({self.total_num_kv_heads})"
                )
            self.num_kv_heads = 1
            self.kv_head_start = tp_rank // (tp_size // self.total_num_kv_heads)

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.c_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.c_proj",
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
                    prefix=f"{prefix}.pass{depth}",
                )
                for depth in range(config.loop_count)
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        value_embedding: torch.Tensor,
        depth: int,
        *,
        cos_sin_cache: torch.Tensor | None = None,
        qk_norm_weight: torch.Tensor | None = None,
        positions_i64: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)

        use_vllm_fused = (
            self.qk_norm
            and self.head_dim in _FUSED_QKNORM_ROPE_DIMS
            and qkv.is_cuda
            and cos_sin_cache is not None
            and qk_norm_weight is not None
            and positions_i64 is not None
        )
        if use_vllm_fused:
            assert cos_sin_cache is not None
            assert qk_norm_weight is not None
            assert positions_i64 is not None
            vllm_ops.fused_qk_norm_rope(
                qkv,
                self.num_heads,
                self.num_kv_heads,
                self.num_kv_heads,
                self.head_dim,
                float(
                    torch.finfo(torch.float64 if qkv.dtype == torch.float64 else torch.float32).eps
                ),
                qk_norm_weight,
                qk_norm_weight,
                cos_sin_cache,
                False,
                positions_i64,
            )
            q_2d, k_2d, v_2d = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            if self.ve_gate is not None:
                v_3d = v_2d.view(num_tokens, self.num_kv_heads, self.head_dim)
                ve = value_embedding.view(num_tokens, self.total_num_kv_heads, self.head_dim)
                if self.num_kv_heads != self.total_num_kv_heads:
                    ve = ve[:, self.kv_head_start : self.kv_head_start + self.num_kv_heads]
                gate = 2.0 * torch.sigmoid(self.ve_gate(hidden_states[..., :_VE_GATE_CHANNELS]))
                v_2d = (v_3d + gate.unsqueeze(-1) * ve.to(v_3d.dtype)).reshape(
                    num_tokens, self.kv_size
                )
            attn_output = self.pass_attns[depth](q_2d, k_2d, v_2d)
        else:
            assert cos is not None and sin is not None
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = q.view(num_tokens, self.num_heads, self.head_dim)
            k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            v = v.view(num_tokens, self.num_kv_heads, self.head_dim)

            if self.ve_gate is not None:
                ve = value_embedding.view(num_tokens, self.total_num_kv_heads, self.head_dim)
                if self.num_kv_heads != self.total_num_kv_heads:
                    ve = ve[:, self.kv_head_start : self.kv_head_start + self.num_kv_heads]
                gate = 2.0 * torch.sigmoid(self.ve_gate(hidden_states[..., :_VE_GATE_CHANNELS]))
                v = v + gate.unsqueeze(-1) * ve.to(v.dtype)

            q, k = rope_qk_norm(q, k, cos, sin, qk_norm=self.qk_norm)
            attn_output = self.pass_attns[depth](
                q.reshape(num_tokens, self.q_size),
                k.reshape(num_tokens, self.kv_size),
                v.reshape(num_tokens, self.kv_size),
            )
        output, _ = self.c_proj(attn_output)
        return output


class ARLoopMLP(nn.Module):
    """SwiGLU MLP matching ARLoop's fused [gate, up] fc projection."""

    def __init__(
        self,
        config: ARLoopConfig,
        *,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.fc = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size, config.intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc",
        )
        self.act_fn = SiluAndMul()
        self.proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.fc(hidden_states)
        activated = self.act_fn(gate_up)
        output, _ = self.proj(activated)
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
        self.attn_norm = ARLoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = ARLoopAttention(
            config,
            layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp_norm = ARLoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = ARLoopMLP(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )


@dataclass(slots=True)
class _ARLoopState:
    slots: torch.Tensor  # [token_count, W, D]
    ve: torch.Tensor  # [token_count, kv_dim]


@dataclass(slots=True)
class _ARLoopBatchState:
    """Packed batch state kept across depths while a PreparedBatch stays live."""

    slots: torch.Tensor  # [padded_tokens, W, D]
    ve: torch.Tensor  # [padded_tokens, kv_dim]
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore

    def unpack(self) -> None:
        offset = 0
        for span in self.spans:
            end = offset + span.token_count
            self.states_by_request.setdefault(span.request_id, {})[span.token_start] = _ARLoopState(
                self.slots[offset:end].clone(),
                self.ve[offset:end].clone(),
            )
            offset = end


class _PassthroughGraphMetadata:
    """Pass live attention metadata when PIECEWISE capture is not used."""

    def stage(self, metadata: dict[str, Any]) -> dict[str, Any] | None:
        return metadata


def _configure_fa3_cudagraph_builders(
    attn_groups: list[list[AttentionGroup]],
    max_batch_size: int,
) -> list[Any]:
    """Enable FA3 persistent scheduler_metadata buffers for RLT FULL graphs."""
    configured = []
    for groups in attn_groups:
        for group in groups_with_metadata_builders(groups):
            builder: Any = group.get_metadata_builder()
            if getattr(builder, "aot_schedule", False) and hasattr(builder, "use_full_cuda_graph"):
                if (
                    not builder.use_full_cuda_graph
                    or getattr(builder, "scheduler_metadata", None) is None
                    or getattr(builder, "max_cudagraph_size", 0) < max_batch_size
                ):
                    builder.use_full_cuda_graph = True
                    builder.max_cudagraph_size = max_batch_size
                    size = 1 + round_up(max_batch_size, 4) * 4
                    builder.scheduler_metadata = torch.zeros(
                        size, dtype=torch.int32, device=builder.device
                    )
                    builder.max_num_splits = (
                        builder.attention_config.flash_attn_max_num_splits_for_cuda_graph
                    )
                configured.append((group.layer_names, builder))
    return configured


class _ARLoopGraphCapture:
    """Supply FULL-decode loop graph capture capabilities for ARLoop."""

    supports_piecewise = False

    def __init__(self, runner: LoopModelRunner) -> None:
        self._runner = runner

    def persistent_metadata_storage(self) -> set[int]:
        storage: set[int] = set()
        for groups in self._runner.attn_groups:
            for group in groups_with_metadata_builders(groups):
                builder = group.get_metadata_builder()
                sched = getattr(builder, "scheduler_metadata", None)
                if isinstance(sched, torch.Tensor):
                    storage.add(sched.untyped_storage().data_ptr())
        return storage

    @staticmethod
    def piecewise_metadata(
        metadata: dict[str, Any], max_reqs: int, persistent_storage: set[int]
    ) -> _PassthroughGraphMetadata:
        return _PassthroughGraphMetadata()

    def core_graph(self, tokens: int) -> None:
        return None

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return False


class LoopARLoopModelState(DefaultModelState):
    """Enable FULL-decode loop CUDA Graphs and PreparedBatch metadata reuse."""

    _fa3_builders: list[tuple[list[str], Any]] | None = None
    _fa3_capture_sched_lens: dict[tuple[int, int], int] | None = None
    _bound_attn_groups: object = None

    def create_loop_graph_capture(
        self, runner: LoopModelRunner, *, has_prefill_shapes: bool
    ) -> _ARLoopGraphCapture:
        graphs = runner._loop_cudagraph_manager
        max_batch = max(
            self.vllm_config.scheduler_config.max_num_seqs,
            max(graphs.decode_sizes) if graphs is not None and graphs.decode_sizes else 0,
        )
        self._fa3_builders = _configure_fa3_cudagraph_builders(runner.attn_groups, max_batch)
        self._fa3_capture_sched_lens = {}
        self._bound_attn_groups = runner.attn_groups
        return _ARLoopGraphCapture(runner)

    def prepare_attn(
        self,
        input_batch: InputBatch,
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
        prepared = step.prepared_batch if step is not None else None
        if step is not None:
            if step.cudagraph_mode_override is not None:
                cudagraph_mode = step.cudagraph_mode_override
            elif (
                not for_capture
                and step.cudagraph_manager is not None
                and step.cudagraph_manager.mode_for(step) is CUDAGraphMode.FULL
                and input_batch.num_tokens_after_padding in step.cudagraph_manager.full_decode_sizes
            ):
                cudagraph_mode = CUDAGraphMode.FULL
        eligible = (
            prepared is not None
            and prepared.input_batch is input_batch
            and prepared.attn_inputs is not None
            and prepared.attn_inputs[0] is block_tables
            and prepared.attn_inputs[1] is slot_mappings
            and not for_capture
            and not ubatch_idx
            and model_specific_attn_metadata is None
        )
        if eligible and prepared.attn_metadata is not None:  # type: ignore[union-attr]
            return prepared.attn_metadata  # type: ignore[union-attr]
        if prepared is not None:
            prepared.attn_metadata = None
            prepared.graph_cache = None

        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if (
            (for_capture or cudagraph_mode is CUDAGraphMode.FULL)
            and self._fa3_builders
            and self._fa3_capture_sched_lens is not None
            and isinstance(metadata, dict)
        ):
            # FA3's _store_scheduler_metadata writes live entries into the persistent
            # buffer[:n] and zeros buffer[n:]. Match the captured slice length so
            # FULL CUDA Graph replay uses the persistent buffer without eager fallback.
            tokens = input_batch.num_tokens_after_padding
            seen: set[int] = set()
            for builder_idx, (layer_names, builder) in enumerate(self._fa3_builders):
                buf = getattr(builder, "scheduler_metadata", None)
                if not isinstance(buf, torch.Tensor):
                    continue
                for name in layer_names:
                    meta = metadata.get(name)
                    if meta is None or id(meta) in seen:
                        continue
                    sched = getattr(meta, "scheduler_metadata", None)
                    if not isinstance(sched, torch.Tensor):
                        continue
                    seen.add(id(meta))
                    key = (builder_idx, tokens)
                    if for_capture:
                        self._fa3_capture_sched_lens[key] = sched.shape[0]
                    else:
                        captured_n = self._fa3_capture_sched_lens.get(key)
                        if captured_n is not None and sched.shape[0] <= captured_n:
                            meta.scheduler_metadata = buf[:captured_n]
        if eligible and isinstance(metadata, dict):
            assert prepared is not None
            prepared.attn_metadata = metadata
        return metadata


class LoopARLoopForCausalLM(nn.Module):
    """vLLM-RLT loop adapter for ARLoopForCausalLM (0.6B & 1.2B/1.3B)."""

    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_fixed_core_layout = True

    slot_masks: torch.Tensor
    inv_freq: torch.Tensor
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor
    cos_sin_cache: torch.Tensor
    qk_norm_weight: torch.Tensor

    @staticmethod
    def get_model_state_cls() -> type[LoopARLoopModelState]:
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
            prefix=f"{prefix}.transformer.wte" if prefix else "transformer.wte",
        )
        blocks = nn.ModuleList(
            [
                ARLoopBlock(
                    config,
                    i,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.transformer.h.{i}" if prefix else f"transformer.h.{i}",
                )
                for i in range(config.physical_layers)
            ]
        )
        ln_f = ARLoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.transformer = nn.ModuleDict({"wte": wte, "h": blocks, "ln_f": ln_f})
        self.shared_value_embedding = VocabParallelEmbedding(
            config.vocab_size,
            kv_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_value_embedding" if prefix else "shared_value_embedding",
        )

        num_sublayers = 2 * config.num_hidden_layers
        self.attnres_queries = nn.Parameter(torch.zeros(num_sublayers, config.hidden_size))
        self.attnres_norm_weights = nn.Parameter(torch.ones(num_sublayers, config.hidden_size))
        self.final_attnres_query = nn.Parameter(torch.zeros(config.hidden_size))
        self.final_attnres_norm = ARLoopRMSNorm(config.hidden_size, config.rms_norm_eps)

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.lm_head" if prefix else "lm_head",
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(wte)
        self.logits_processor = LogitsProcessor(config.vocab_size, soft_cap=config.logit_softcap)

        slot_masks, closes_block, write_slots = _build_attnres_schedule(
            config.num_hidden_layers,
            config.attnres_block_size,
            config.sw_blocks,
        )
        self._closes_block = closes_block
        self._write_slots = write_slots
        self.register_buffer("slot_masks", slot_masks.to(torch.uint8), persistent=False)

        max_pos = max(
            config.max_position_embeddings,
            int(getattr(vllm_config.model_config, "max_model_len", 0) or 0),
        )
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        positions = torch.arange(max_pos, dtype=torch.float32) / config.rope_condense_ratio
        freqs = torch.outer(positions, inv_freq)
        cos_c = freqs.cos()
        sin_c = freqs.sin()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cache", cos_c, persistent=False)
        self.register_buffer("sin_cache", sin_c, persistent=False)
        self.register_buffer(
            "cos_sin_cache",
            torch.cat([cos_c, sin_c], dim=-1).contiguous(),
            persistent=False,
        )
        model_dtype = (
            vllm_config.model_config.dtype
            if isinstance(vllm_config.model_config.dtype, torch.dtype)
            else None
        )
        self.register_buffer(
            "qk_norm_weight",
            torch.ones(config.head_dim, dtype=model_dtype),
            persistent=False,
        )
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

    def _graph_core_single(
        self,
        slots: torch.Tensor,
        _ve: torch.Tensor | None,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        embedded = self.embed_input_ids(input_ids)
        ve: torch.Tensor = self.shared_value_embedding(input_ids)
        slots.zero_()
        slots[:, 0] = embedded
        slots[:, -1] = embedded
        self._run_pass(0, slots, ve, positions)
        return self._finalize(slots)

    def _graph_core_d0(
        self,
        slots: torch.Tensor,
        _ve: torch.Tensor | None,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        embedded = self.embed_input_ids(input_ids)
        ve = self._get_scratch_ve(input_ids.shape[0], input_ids)
        ve.copy_(self.shared_value_embedding(input_ids))
        slots.zero_()
        slots[:, 0] = embedded
        slots[:, -1] = embedded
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

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded: torch.Tensor = self.transformer["wte"](input_ids)
        if self.config.embedding_scale != 1.0:
            embedded = embedded * self.config.embedding_scale
        return embedded

    def _init_entry_state(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embed_input_ids(input_ids)
        ve: torch.Tensor = self.shared_value_embedding(input_ids)
        slots = embedded.new_zeros((embedded.shape[0], self.num_slots, embedded.shape[-1]))
        slots[:, 0] = embedded
        slots[:, -1] = embedded
        return slots, ve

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
        slot_masks = self.slot_masks
        num_slots = self.num_slots
        recent_cap = self.recent_cap

        use_vllm_fused = (
            self.config.qk_norm
            and self.config.head_dim in _FUSED_QKNORM_ROPE_DIMS
            and slots.is_cuda
        )
        if use_vllm_fused:
            cos: torch.Tensor | None = None
            sin: torch.Tensor | None = None
            pos_i64: torch.Tensor | None = (
                positions if positions.dtype == torch.int64 else positions.to(torch.int64)
            )
            cos_sin_cache: torch.Tensor | None = self.cos_sin_cache
            qk_norm_weight: torch.Tensor | None = self.qk_norm_weight
        else:
            cos = self.cos_cache[positions]
            sin = self.sin_cache[positions]
            pos_i64 = None
            cos_sin_cache = None
            qk_norm_weight = None

        for layer_idx, raw_block in enumerate(blocks):
            block = cast(ARLoopBlock, raw_block)
            effective = depth * physical_layers + layer_idx
            attn_sub = 2 * effective
            mlp_sub = attn_sub + 1

            h = attnres_route(
                slots,
                self.attnres_queries[attn_sub],
                self.attnres_norm_weights[attn_sub],
                slot_masks[attn_sub],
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

            attn_out = block.attn(
                h,
                cos,
                sin,
                ve,
                depth,
                cos_sin_cache=cos_sin_cache,
                qk_norm_weight=qk_norm_weight,
                positions_i64=pos_i64,
            )
            if closes:
                slots[:, -1] = attn_out
            else:
                slots[:, -1] = slots[:, -1] + attn_out

            h = attnres_route(
                slots,
                self.attnres_queries[mlp_sub],
                self.attnres_norm_weights[mlp_sub],
                slot_masks[mlp_sub],
                eps,
                output_norm_weight=block.mlp_norm.weight,
            )
            slots[:, -1] = slots[:, -1] + block.mlp(h)

        return slots

    def _finalize(self, slots: torch.Tensor) -> torch.Tensor:
        routed = attnres_route(
            slots,
            self.final_attnres_query,
            self.final_attnres_norm.weight,
            self.slot_masks[-1],
            self.config.rms_norm_eps,
        )
        return self.transformer["ln_f"](routed)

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
        is_last = depth + 1 == self.config.loop_count
        tokens = positions.shape[0]
        prepared = step.prepared_batch
        if prepared is not None and not prepared.keep_model_state:
            prepared = None

        graphs = step.cudagraph_manager
        graph_mode = graphs.mode_for(step) if graphs is not None else CUDAGraphMode.NONE
        use_full_graph = graphs is not None and graph_mode is CUDAGraphMode.FULL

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
                out = graphs.run(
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
                )
                if is_last:
                    return out
                ve = out
                if step.graph_stack is not None:
                    slots = step.graph_stack
                if prepared is not None:
                    prepared.packed_state = _ARLoopBatchState(
                        slots, ve, spans, step.states_by_request
                    )
                else:
                    self._save_core_states(step, slots, ve)
                return slots[:, -1, :]

            slots, ve = self._init_entry_state(input_ids)
            slots = self._run_pass(0, slots, ve, positions)
            if is_last:
                return self._finalize(slots)
            if prepared is not None:
                prepared.packed_state = _ARLoopBatchState(slots, ve, spans, step.states_by_request)
            else:
                self._save_core_states(step, slots, ve)
            return slots[:, -1, :]

        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _ARLoopBatchState)
            assert prepared is not None
            prepared.packed_state = None
            slots, ve = pending.slots, pending.ve
        else:
            slots, ve = self._pop_core_states(step)
            if slots.shape[0] < tokens:
                pad_slots = slots.new_zeros((tokens, self.num_slots, slots.shape[-1]))
                pad_slots[: slots.shape[0]] = slots
                pad_ve = ve.new_zeros((tokens, ve.shape[-1]))
                pad_ve[: ve.shape[0]] = ve
                slots, ve = pad_slots, pad_ve

        if use_full_graph:
            assert graphs is not None
            out = graphs.run(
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
            )
            if is_last:
                return out
            if step.graph_stack is not None:
                slots = step.graph_stack
            if prepared is not None:
                prepared.packed_state = _ARLoopBatchState(slots, ve, spans, step.states_by_request)
            else:
                self._save_core_states(step, slots, ve)
            return out

        slots = self._run_pass(depth, slots, ve, positions)
        if is_last:
            return self._finalize(slots)

        if prepared is not None:
            prepared.packed_state = _ARLoopBatchState(slots, ve, spans, step.states_by_request)
        else:
            self._save_core_states(step, slots, ve)
        return slots[:, -1, :]

    @staticmethod
    def _pop_core_states(step: LoopExecution) -> tuple[torch.Tensor, torch.Tensor]:
        states: list[_ARLoopState] = []
        for span in step.ordered_spans:
            saved = step.states_by_request[span.request_id].pop(span.token_start)
            assert isinstance(saved, _ARLoopState)
            states.append(saved)
        if len(states) == 1:
            return states[0].slots, states[0].ve
        return (
            torch.cat([s.slots for s in states], dim=0),
            torch.cat([s.ve for s in states], dim=0),
        )

    @staticmethod
    def _save_core_states(
        step: LoopExecution,
        slots: torch.Tensor,
        ve: torch.Tensor,
    ) -> None:
        spans = step.ordered_spans
        single = len(spans) == 1 and slots.shape[0] == spans[0].token_count
        offset = 0
        for span in spans:
            end = offset + span.token_count
            part_slots = slots if single else slots[offset:end].clone()
            part_ve = ve if single else ve[offset:end].clone()
            step.states_by_request.setdefault(span.request_id, {})[span.token_start] = _ARLoopState(
                part_slots, part_ve
            )
            offset = end

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_attnres_norms: set[int] = set()
        qkv_map = {"c_q": "q", "c_k": "k", "c_v": "v"}
        expected_norms = 2 * self.config.num_hidden_layers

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

            qkv_loaded = False
            for src_proj, shard_id in qkv_map.items():
                marker = f".attn.{src_proj}."
                if marker in name:
                    param_name = name.replace(marker, ".attn.qkv_proj.")
                    param = params_dict[param_name]
                    shard_loader: Any = getattr(param, "weight_loader", default_weight_loader)
                    shard_loader(param, loaded_weight, shard_id)
                    loaded_params.add(param_name)
                    qkv_loaded = True
                    break
            if qkv_loaded:
                continue

            if name.endswith(".mlp.fc.weight"):
                param = params_dict[name]
                fc_loader: Any = getattr(param, "weight_loader", default_weight_loader)
                gate_w, up_w = loaded_weight.chunk(2, dim=0)
                fc_loader(param, gate_w, 0)
                fc_loader(param, up_w, 1)
                loaded_params.add(name)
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

            if name not in params_dict:
                raise ValueError(f"Unexpected ARLoop checkpoint weight {name!r}")

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        if len(loaded_attnres_norms) == expected_norms:
            loaded_params.add("attnres_norm_weights")
        elif loaded_attnres_norms:
            raise ValueError(
                f"Incomplete attnres_norms weights: loaded {len(loaded_attnres_norms)} of "
                f"{expected_norms}"
            )

        return loaded_params
