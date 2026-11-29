# SPDX-License-Identifier: Apache-2.0
# Architecture adapted from OSU-NLP-Group/ARLoop (osunlp/ARLoop-0.6B and
# osunlp/ARLoop-1.2B modeling_arloop.py, MIT / Apache-2.0 compatible inference).
"""Native ARLoop execution with Block Sliding-Window Attention Residuals.

ARLoop shares one stack of ``physical_layers`` transformer blocks across
``loop_count`` recurrent passes (e.g. 18x3 for ARLoop-0.6B, 24x3 for
ARLoop-1.2B). Unlike standard additive residuals, every attention and MLP
sublayer routes over the initial token embedding plus a sliding window of
recent residual blocks using depth-specific queries and RMSNorm weights.

The runner carries a packed flat hidden state of width
``(1 + sw_blocks) * d_model + kv_dim`` containing:
  ``[b0, recent_closed_blocks..., partial_block, shared_value_embedding]``

Because ARLoop has no prelude/coda attention layers, ``requires_boundary_kv``
is False. Depth-dependent AttnRes parameters and block-closing boundaries are
indexed vectorially from ``batch.depth_ids``, keeping mixed-depth Continuous
Depth Batching and CUDA Graph capture branch-free.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from vllm_rlt.kernels.attnres import attnres_route
from vllm_rlt.layers import RMSNorm

if TYPE_CHECKING:
    from vllm_rlt.core.kv_cache_manager import KVCacheManager
    from vllm_rlt.worker.metadata import DeviceKVMetadata, KVMetadata


def _has_value_embedding(layer_idx: int, physical_layers: int) -> bool:
    """Alternating value-embedding placement; the final physical layer always has VE."""
    return layer_idx % 2 == (physical_layers - 1) % 2


def _build_slot_masks(
    physical_layers: int,
    loop_count: int,
    layers_per_block: int,
    sw_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute active-slot masks for attention, MLP, and final coda routing.

    Slots are ordered ``[b0, oldest_recent, ..., newest_recent, partial]`` with
    total width ``W = sw_blocks + 1``. Slot 0 (``b0``) and slot ``W - 1``
    (``partial``) are always active. Recent closed-block slots ``1 .. W - 2``
    fill from right (``W - 2``) to left (``1``) as AttnRes blocks close.
    """
    num_slots = sw_blocks + 1
    num_recent = num_slots - 2
    total_effective = physical_layers * loop_count

    def _mask_for_closed(closed: int) -> list[bool]:
        row = [False] * num_slots
        row[0] = True
        row[-1] = True
        active_recent = min(closed, num_recent)
        for offset in range(active_recent):
            row[num_slots - 2 - offset] = True
        return row

    attn_rows = []
    mlp_rows = []
    for effective in range(total_effective):
        closed_before = max(0, (effective - 1) // layers_per_block)
        closed_after = effective // layers_per_block
        attn_rows.append(_mask_for_closed(closed_before))
        mlp_rows.append(_mask_for_closed(closed_after))

    coda_closed = max(0, (total_effective - 1) // layers_per_block)
    return (
        torch.tensor(attn_rows, dtype=torch.bool),
        torch.tensor(mlp_rows, dtype=torch.bool),
        torch.tensor(_mask_for_closed(coda_closed), dtype=torch.bool),
    )


@dataclass(frozen=True)
class ARLoopConfig:
    """ARLoop configuration with strict inference-only validation.

    ``d_model`` is the transformer width (``hidden_size`` in HF ``config.json``).
    ``hidden_size`` is the runner's carried state width containing the active
    AttnRes sliding window plus the token-dependent shared value embedding.
    ``num_hidden_layers`` returns ``physical_layers`` for vllm-rlt's per-depth
    KV cache manager; HF ``config.json`` stores ``physical_layers * loop_count``.
    """

    vocab_size: int = 49152
    d_model: int = 2048
    intermediate_size: int = 5632
    physical_layers: int = 24
    loop_count: int = 3
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 4096
    rope_theta: float = 50000.0
    rope_condense_ratio: int = 1
    rms_norm_eps: float = 1e-5
    attnres_block_size: int = 24
    sw_blocks: int = 3
    qk_norm: bool = True
    embedding_scale: float = 1.0
    logit_softcap: float | None = None
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    bos_token_id: int | None = 0
    eos_token_id: int | None = 0
    pad_token_id: int | None = 0

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "d_model",
            "intermediate_size",
            "physical_layers",
            "loop_count",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rope_condense_ratio",
            "attnres_block_size",
            "sw_blocks",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model != self.num_attention_heads * self.head_dim:
            raise ValueError("d_model must equal num_attention_heads * head_dim")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for adjacent-pair RoPE")
        if self.d_model < 32:
            raise ValueError("ARLoop value-embedding gating requires d_model >= 32")
        if self.attnres_block_size < 2 or self.attnres_block_size % 2:
            raise ValueError("attnres_block_size must be an even integer >= 2")
        if self.physical_layers % self.layers_per_attnres_block:
            raise ValueError("physical_layers must be divisible by attnres_block_size // 2")
        if not self.tie_word_embeddings:
            raise ValueError("Only tied-embedding ARLoop checkpoints are supported")
        for name in ("rope_theta", "rms_norm_eps", "initializer_range"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.embedding_scale) or self.embedding_scale <= 0:
            raise ValueError("embedding_scale must be finite and positive")
        if self.logit_softcap is not None and (
            not math.isfinite(self.logit_softcap) or self.logit_softcap <= 0
        ):
            raise ValueError("logit_softcap must be finite and positive when set")
        if not isinstance(self.qk_norm, bool):
            raise ValueError("qk_norm must be a boolean")
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < self.vocab_size
            ):
                raise ValueError(f"{name} must be a vocabulary index or None")

    @property
    def num_hidden_layers(self) -> int:
        return self.physical_layers

    @property
    def total_ut_steps(self) -> int:
        return self.loop_count

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def layers_per_attnres_block(self) -> int:
        return self.attnres_block_size // 2

    @property
    def attnres_slots(self) -> int:
        return self.sw_blocks + 1

    @property
    def hidden_size(self) -> int:
        return self.attnres_slots * self.d_model + self.kv_dim

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ARLoopConfig:
        if values.get("model_type") != "arloop":
            raise ValueError("Only model_type='arloop' is supported")
        if values.get("architectures", ["ARLoopForCausalLM"]) != ["ARLoopForCausalLM"]:
            raise ValueError("Only the ARLoopForCausalLM architecture is supported")
        if values.get("quantization_config"):
            raise ValueError("Quantized ARLoop checkpoints are not supported")

        names = {field.name for field in fields(cls)}
        metadata = {
            "architectures",
            "auto_map",
            "model_type",
            "torch_dtype",
            "dtype",
            "transformers_version",
            "use_cache",
            "_name_or_path",
            "hidden_size",
            "num_hidden_layers",
            "quantization_config",
        }
        unknown = values.keys() - names - metadata
        if unknown:
            raise ValueError(f"Unsupported ARLoop configuration fields: {sorted(unknown)}")

        config_values = {key: value for key, value in values.items() if key in names}
        if "hidden_size" in values:
            if "d_model" in config_values and config_values["d_model"] != values["hidden_size"]:
                raise ValueError("Conflicting hidden_size and d_model in ARLoop config")
            config_values["d_model"] = values["hidden_size"]
        if "head_dim" not in config_values and "d_model" in config_values:
            heads = config_values.get("num_attention_heads", cls.num_attention_heads)
            if config_values["d_model"] % heads:
                raise ValueError("hidden_size must be divisible by num_attention_heads")
            config_values["head_dim"] = config_values["d_model"] // heads

        config = cls(**config_values)
        if "num_hidden_layers" in values:
            expected_effective = config.physical_layers * config.loop_count
            if values["num_hidden_layers"] != expected_effective:
                raise ValueError(
                    "num_hidden_layers must equal physical_layers * loop_count "
                    f"({expected_effective}), got {values['num_hidden_layers']}"
                )
        return config

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        d_model = raw.pop("d_model")
        return {
            "model_type": "arloop",
            "architectures": ["ARLoopForCausalLM"],
            "hidden_size": d_model,
            "num_hidden_layers": self.physical_layers * self.loop_count,
            **raw,
        }


class ARLoopAttention(nn.Module):
    def __init__(self, config: ARLoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.c_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.c_k = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.c_v = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.ve_gate = (
            nn.Linear(32, config.num_key_value_heads, bias=False)
            if _has_value_embedding(layer_idx, config.physical_layers)
            else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        value_embedding: torch.Tensor,
        batch: KVMetadata | DeviceKVMetadata,
        cache: KVCacheManager,
    ) -> torch.Tensor:
        count = hidden.shape[0]
        q = self.c_q(hidden).view(count, self.num_heads, self.head_dim)
        k = self.c_k(hidden).view(count, self.num_kv_heads, self.head_dim)
        v = self.c_v(hidden).view(count, self.num_kv_heads, self.head_dim)
        if self.ve_gate is not None:
            gate = 2.0 * torch.sigmoid(self.ve_gate(hidden[..., :32]))
            v = v + gate.unsqueeze(-1) * value_embedding.view_as(v).to(v.dtype)

        # Adjacent-pair RoPE in FP32, matching modeling_arloop.py.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            q_pairs = q.float().unflatten(-1, (-1, 2))
            k_pairs = k.float().unflatten(-1, (-1, 2))
            q_rot = torch.stack(
                (
                    q_pairs[..., 0] * cos - q_pairs[..., 1] * sin,
                    q_pairs[..., 1] * cos + q_pairs[..., 0] * sin,
                ),
                dim=-1,
            ).flatten(-2)
            k_rot = torch.stack(
                (
                    k_pairs[..., 0] * cos - k_pairs[..., 1] * sin,
                    k_pairs[..., 1] * cos + k_pairs[..., 0] * sin,
                ),
                dim=-1,
            ).flatten(-2)
        q, k = q_rot.to(hidden.dtype), k_rot.to(hidden.dtype)

        if self.config.qk_norm:
            # Matches modeling_arloop.py: parameterless F.rms_norm with dtype-default eps.
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))

        cache._write_prepared(self.layer_idx, batch, k, v)
        output = cache._attend_prepared(self.layer_idx, batch, q)
        return self.c_proj(output.reshape(count, self.config.d_model))


class ARLoopMLP(nn.Module):
    def __init__(self, config: ARLoopConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.d_model, 2 * config.intermediate_size, bias=False)
        self.proj = nn.Linear(config.intermediate_size, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc(hidden).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * value)


class ARLoopBlock(nn.Module):
    def __init__(self, config: ARLoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = ARLoopAttention(config, layer_idx)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = ARLoopMLP(config)


class ARLoopForCausalLM(nn.Module):
    """Inference-only native ARLoop with checkpoint-compatible parameter names."""

    requires_boundary_kv = False
    fixed_loop_count = True
    supports_recurrent_gate = False

    def __init__(self, config: ARLoopConfig) -> None:
        super().__init__()
        if not isinstance(config, ARLoopConfig):
            raise TypeError("config must be an ARLoopConfig")
        self.config = config
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.d_model),
                "h": nn.ModuleList(ARLoopBlock(config, i) for i in range(config.physical_layers)),
                "ln_f": RMSNorm(config.d_model, eps=config.rms_norm_eps),
            }
        )
        self.shared_value_embedding = nn.Embedding(config.vocab_size, config.kv_dim)
        total_sublayers = 2 * config.physical_layers * config.loop_count
        self.attnres_queries = nn.Parameter(torch.zeros(total_sublayers, config.d_model))
        self.attnres_norms = nn.ModuleList(
            RMSNorm(config.d_model, eps=config.rms_norm_eps) for _ in range(total_sublayers)
        )
        self.final_attnres_query = nn.Parameter(torch.zeros(config.d_model))
        self.final_attnres_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        attn_mask, mlp_mask, coda_mask = _build_slot_masks(
            config.physical_layers,
            config.loop_count,
            config.layers_per_attnres_block,
            config.sw_blocks,
        )
        self.register_buffer("_attn_slot_mask", attn_mask, persistent=False)
        self.register_buffer("_mlp_slot_mask", mlp_mask, persistent=False)
        self.register_buffer("_coda_slot_mask", coda_mask, persistent=False)
        self.register_buffer("_rope_inv_freq", self._compute_inv_freq(), persistent=False)
        self.register_buffer(
            "_attnres_norm_weights",
            torch.empty(total_sublayers, config.d_model),
            persistent=False,
        )

        self.apply(self._initialize)
        if not self.attnres_queries.is_meta:
            self._refresh_attnres_tables()
        self.requires_grad_(False)
        self.eval()

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _compute_inv_freq(self, device: torch.device | str | None = None) -> torch.Tensor:
        return 1.0 / (
            self.config.rope_theta
            ** (
                torch.arange(0, self.config.head_dim, 2, dtype=torch.float32, device=device)
                / self.config.head_dim
            )
        )

    def _refresh_attnres_tables(self) -> None:
        self._attnres_norm_weights = torch.stack(
            [norm.weight.detach() for norm in self.attnres_norms], dim=0
        ).contiguous()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if not self._rope_inv_freq.is_meta:
            # Keep RoPE frequencies in FP32 regardless of model.to(dtype).
            self._rope_inv_freq = self._compute_inv_freq(device=self._rope_inv_freq.device)
        if not self.attnres_queries.is_meta:
            self._refresh_attnres_tables()
        return self

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=positions.device.type, enabled=False):
            angles = (
                positions.float().unsqueeze(-1)
                / self.config.rope_condense_ratio
                * self._rope_inv_freq
            )
            return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)

    def _resolve_depth_ids(
        self, batch: KVMetadata | DeviceKVMetadata, rows: int, device: torch.device
    ) -> torch.Tensor:
        depth_ids = getattr(batch, "depth_ids", None)
        if depth_ids is not None:
            return depth_ids[:rows]
        host_rows = getattr(batch, "rows", None)
        if host_rows is None:
            raise ValueError("ARLoop requires batch.depth_ids for depth-aware AttnRes routing")
        depths = [depth for _, depth, _ in host_rows]
        if len(depths) < rows:
            depths.extend([0] * (rows - len(depths)))
        return torch.tensor(depths[:rows], dtype=torch.long, device=device)

    def prelude(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 1:
            raise ValueError("prelude expects packed token_ids with shape [N]")
        embedded = self.transformer.wte(token_ids)
        if self.config.embedding_scale != 1.0:
            embedded = embedded * self.config.embedding_scale
        ve = self.shared_value_embedding(token_ids)
        num_tokens = token_ids.shape[0]
        slots = embedded.new_zeros((num_tokens, self.config.attnres_slots, self.config.d_model))
        slots[:, 0] = embedded
        slots[:, -1] = embedded
        return torch.cat((slots.flatten(1), ve.to(embedded.dtype)), dim=-1)

    def recurrent(
        self,
        hidden: torch.Tensor,
        request_ids: Sequence[str],
        depths: Sequence[int],
        positions: Sequence[int] | torch.Tensor,
        cache: KVCacheManager,
        *,
        compute_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute one full shared core pass; depths are zero-based loop indices."""
        if hidden.ndim != 2 or hidden.shape[1] != self.config.hidden_size:
            raise ValueError("recurrent expects hidden with shape [N, hidden_size]")
        count = hidden.shape[0]
        if count == 0 or not (len(request_ids) == len(depths) == len(positions) == count):
            raise ValueError("recurrent requires matching, nonempty packed metadata")
        batch = cache._prepare_batch(request_ids, depths, positions)
        return self.recurrent_prepared(hidden, batch, cache, compute_gate=compute_gate)

    def recurrent_prepared(
        self,
        hidden: torch.Tensor,
        batch: KVMetadata | DeviceKVMetadata,
        cache: KVCacheManager,
        *,
        compute_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one depth pass per row with vectorized, branch-free AttnRes routing."""
        cfg = self.config
        rows = hidden.shape[0]
        slot_width = cfg.attnres_slots * cfg.d_model
        slots = hidden[:, :slot_width].view(rows, cfg.attnres_slots, cfg.d_model).clone()
        ve = hidden[:, slot_width:]

        depth_ids = self._resolve_depth_ids(batch, rows, hidden.device)
        cos, sin = self._rope_cos_sin(batch.position_ids[:rows])
        base_effective = depth_ids * cfg.physical_layers
        layers_per_block = cfg.layers_per_attnres_block
        eps = cfg.rms_norm_eps

        for layer_idx, block in enumerate(self.transformer.h):
            effective = base_effective + layer_idx
            attn_sublayer = 2 * effective
            h = attnres_route(
                slots,
                self.attnres_queries,
                self._attnres_norm_weights,
                self._attn_slot_mask,
                eps,
                sublayer_idx=attn_sublayer,
                effective_idx=effective,
                output_norm_weight=block.attn_norm.weight,
            )
            attn_out = block.attn(h, cos, sin, ve, batch, cache)

            if layer_idx == 0:
                close_mask = depth_ids > 0
                shifted = torch.cat((slots[:, :1], slots[:, 2:], attn_out.unsqueeze(1)), dim=1)
                accumulated = torch.cat(
                    (slots[:, :-1], (slots[:, -1] + attn_out).unsqueeze(1)), dim=1
                )
                slots = torch.where(close_mask[:, None, None], shifted, accumulated)
            elif layer_idx % layers_per_block == 0:
                slots = torch.cat((slots[:, :1], slots[:, 2:], attn_out.unsqueeze(1)), dim=1)
            else:
                slots[:, -1] = slots[:, -1] + attn_out

            mlp_sublayer = attn_sublayer + 1
            h = attnres_route(
                slots,
                self.attnres_queries,
                self._attnres_norm_weights,
                self._mlp_slot_mask,
                eps,
                sublayer_idx=mlp_sublayer,
                effective_idx=effective,
                output_norm_weight=block.mlp_norm.weight,
            )
            slots[:, -1] = slots[:, -1] + block.mlp(h)

        output = torch.cat((slots.flatten(1), ve), dim=-1)
        gate = (
            torch.full((rows,), -1e4, device=hidden.device, dtype=hidden.dtype)
            if compute_gate
            else None
        )
        return output, gate

    def coda(self, hidden: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        rows = hidden.shape[0]
        slot_width = cfg.attnres_slots * cfg.d_model
        slots = hidden[:, :slot_width].view(rows, cfg.attnres_slots, cfg.d_model)
        routed = attnres_route(
            slots,
            self.final_attnres_query,
            self.final_attnres_norm.weight,
            self._coda_slot_mask,
            cfg.rms_norm_eps,
        )
        h = self.transformer.ln_f(routed)
        logits = F.linear(h, self.transformer.wte.weight)
        if cfg.logit_softcap is not None:
            cap = cfg.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path,
        *,
        revision: str | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        config: ARLoopConfig | None = None,
    ) -> ARLoopForCausalLM:
        """Stream strictly checked safetensors into a meta model; never execute Hub code."""
        from safetensors import safe_open

        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("dtype must be float32, float16, or bfloat16")
        folder = Path(path_or_repo).expanduser()
        if not folder.is_dir():
            from vllm_rlt.models import resolve_model_config

            source, revision, _ = resolve_model_config(path_or_repo, revision=revision)
            folder = Path(source)
        if config is None:
            config = ARLoopConfig.from_dict(json.loads((folder / "config.json").read_text()))
        elif not isinstance(config, ARLoopConfig):
            raise TypeError("config must be an ARLoopConfig")

        index_path = folder / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())["weight_map"] if index_path.is_file() else None
        if index is None:
            shards = [folder / "model.safetensors"]
        else:
            filenames = set(index.values())
            if any(
                Path(name).name != name or not name.endswith(".safetensors") for name in filenames
            ):
                raise ValueError("Checkpoint index must reference local safetensors basenames")
            shards = [folder / name for name in sorted(filenames)]
        if any(not shard.is_file() for shard in shards):
            raise FileNotFoundError(
                "A complete safetensors checkpoint is required (pickle .bin is unsupported)"
            )

        with torch.device("meta"):
            model = cls(config)
        expected = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
        discovered: dict[str, Path] = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as checkpoint:
                for name in checkpoint.keys():
                    if name in discovered:
                        raise ValueError(f"Duplicate checkpoint tensor: {name}")
                    if name not in expected:
                        raise ValueError(f"Unexpected checkpoint tensor: {name}")
                    if tuple(checkpoint.get_slice(name).get_shape()) != expected[name]:
                        raise ValueError(f"Checkpoint shape mismatch for {name}")
                    if index is not None and index.get(name) != shard.name:
                        raise ValueError(f"Checkpoint index mismatch for {name}")
                    discovered[name] = shard
        missing = expected.keys() - discovered.keys()
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        if index is not None and set(index) != set(expected):
            raise ValueError("Checkpoint index does not match ARLoop parameter names")

        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as checkpoint:
                for name in checkpoint.keys():
                    tensor = checkpoint.get_tensor(name)
                    if not tensor.is_floating_point():
                        raise ValueError(f"Checkpoint tensor must be floating point: {name}")
                    module_path, parameter_name = name.rsplit(".", 1) if "." in name else ("", name)
                    module = model.get_submodule(module_path)
                    setattr(
                        module,
                        parameter_name,
                        nn.Parameter(tensor.to(device=device, dtype=dtype), requires_grad=False),
                    )

        attn_mask, mlp_mask, coda_mask = _build_slot_masks(
            config.physical_layers,
            config.loop_count,
            config.layers_per_attnres_block,
            config.sw_blocks,
        )
        model._attn_slot_mask = attn_mask.to(device=device)
        model._mlp_slot_mask = mlp_mask.to(device=device)
        model._coda_slot_mask = coda_mask.to(device=device)
        model._rope_inv_freq = model._compute_inv_freq(device=device)
        model._refresh_attnres_tables()
        return model.eval()
