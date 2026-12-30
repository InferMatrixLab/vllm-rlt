"""Huginn-0125 (``RavenForCausalLM``): 2 Prelude, 4 recurrent Core and 2 Coda blocks.

Token ``p`` has a fixed injection (the Prelude output) and a recurrent latent:

* PRELUDE saves ``(latent, injection)``, two separate ``[rows, hidden]`` tensors.
* CORE pass ``k`` runs ``adapter(cat([latent, injection]))`` and the Core blocks
  against the KV history of pass ``k``, and saves the new latent.
* CODA applies ``ln_f``, the Coda blocks and ``ln_f`` again to the last latent.

The starting latent is a function of the request's seed and the token's absolute
position (``latent``), so chunking, batching and replay do not change it.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.huginn.latent import initial_latent
from vllm_rlt.models.huginn.layers import HuginnBlock
from vllm_rlt.models.huginn.limits import MAX_POSITIONS
from vllm_rlt.models.huginn.model_state import HuginnModelState
from vllm_rlt.worker.loop_execution import (
    LoopExecution,
    LoopStateStore,
    PreparedBatch,
    loop_execution,
)


def _pad_rows(hidden: torch.Tensor, rows: int) -> torch.Tensor:
    """Append zero rows up to the width of a padded batch."""
    missing = rows - hidden.shape[0]
    return hidden if missing == 0 else F.pad(hidden, (0, 0, 0, missing))


@dataclass(slots=True)
class _HuginnState:
    """One span's recurrent state. ``injection`` is dropped after the last pass."""

    latent: torch.Tensor
    injection: torch.Tensor | None


def _store_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    latent: torch.Tensor,
    injection: torch.Tensor,
    finished: tuple[bool, ...],
) -> None:
    """Cut a forward's ``[rows, hidden]`` tensors into states that own their rows.

    A finished span keeps its latent only, so that nothing keeps the injection
    alive until CODA.
    """
    whole = len(spans) == 1 and latent.shape[0] == spans[0].token_count
    offset = 0
    for span, last in zip(spans, finished, strict=True):
        end = offset + span.token_count
        part = latent if whole else latent[offset:end].clone()
        kept = None
        if not last:
            kept = injection if whole else injection[offset:end].clone()
        states_by_request.setdefault(span.request_id, {})[span.token_start] = _HuginnState(
            part, kept
        )
        offset = end


@dataclass(slots=True)
class _HuginnBatchState:
    """The packed state kept across passes while a PreparedBatch stays live."""

    latent: torch.Tensor
    injection: torch.Tensor
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore

    def unpack(self) -> None:
        _store_states(
            self.states_by_request,
            self.spans,
            self.latent,
            self.injection,
            (False,) * len(self.spans),
        )


class _HuginnBackbone(nn.Module):
    def __init__(self, config, cache_config, prefix: str) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "embed_tokens")
        )
        first_core = config.n_layers_in_prelude
        first_coda = first_core + config.n_layers_in_recurrent_block
        # One index per physical block, so each attention name holds a unique layer index.
        self.layers = nn.ModuleList(
            HuginnBlock(
                config,
                cache_config,
                config.mean_recurrence if first_core <= index < first_coda else 1,
                maybe_prefix(prefix, f"layers.{index}"),
            )
            for index in range(config.num_hidden_layers)
        )
        self.adapter = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "adapter"),
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)  # Raven ln_f, used twice


class HuginnForCausalLM(nn.Module):
    rlt_loop_ops = True
    rlt_core_samples = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        config.check_supported()
        self.config = config
        self.model = _HuginnBackbone(
            config, vllm_config.cache_config, maybe_prefix(prefix, "model")
        )
        lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            bias=False,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head = lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        if current_platform.is_cuda():
            # Head size 96 was only confirmed for FlashAttention.
            backend = self._blocks()[0].self_attn.attn.get_attn_backend().get_name()
            if backend != "FLASH_ATTN":
                raise ValueError(f"Huginn requires --attention-backend FLASH_ATTN, got {backend}")

    @staticmethod
    def get_model_state_cls() -> type[HuginnModelState]:
        return HuginnModelState

    def _blocks(self) -> list[HuginnBlock]:
        return cast(list[HuginnBlock], list(self.model.layers))

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        latent_seeds=None,
    ):
        step = loop_execution.get()
        if step is not None and step.op is LoopOp.CORE:
            return self._core_step(step, positions)
        if step is not None and step.op is LoopOp.CODA:
            latent = _pad_rows(self._pop_coda_latents(step), positions.shape[0])
            return self._replayable(
                step, ("coda",), lambda h, pos: self._coda(pos, h), (latent,), positions
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if step is None:
            # vLLM profiling and warmup: one dense forward over every pass.
            injection = self._prelude(positions, inputs_embeds)
            latent = self._initial_latent(positions, latent_seeds)
            for depth in range(self.config.mean_recurrence):
                latent = self._core_pass(positions, latent, injection, depth)
            return self._coda(positions, latent)
        graphs = step.cudagraph_manager
        if latent_seeds is None and not (graphs is not None and graphs.warming_up):
            raise RuntimeError("Huginn PRELUDE needs latent_seeds from HuginnModelState")
        prepared = self._live_prepared(step)
        if prepared is not None:
            prepared.unpack_state()
        injection = self._replayable(
            step,
            ("prelude",),
            lambda h, pos: self._prelude(pos, h),
            (inputs_embeds,),
            positions,
        )
        # Outside the graph, so that a replay always sees this batch's seeds.
        latent = self._initial_latent(positions, latent_seeds)
        self._save_states(step, latent, injection)
        return injection

    def _initial_latent(self, positions: torch.Tensor, seeds: torch.Tensor | None) -> torch.Tensor:
        """Return the ``[rows, hidden]`` starting latent, never the injection.

        ``positions`` are absolute, so a row does not depend on the batch layout.
        A dense forward without a request uses seed 0.
        """
        if seeds is None:
            seeds = torch.zeros_like(positions, dtype=torch.int64)
        dtype = cast(torch.Tensor, self.model.embed_tokens.weight).dtype
        return initial_latent(seeds, positions, self.config.hidden_size, dtype=dtype)

    def _prelude(self, positions, hidden_states):
        for block in self._blocks()[: self.config.n_layers_in_prelude]:
            hidden_states = block(positions, hidden_states)
        return hidden_states

    def _core_pass(self, positions, latent, injection, depth: int):
        # Raven's order: the recurrent state first, then the injection.
        hidden_states = self.model.adapter(torch.cat((latent, injection), dim=-1))
        first = self.config.n_layers_in_prelude
        for block in self._blocks()[first : first + self.config.n_layers_in_recurrent_block]:
            hidden_states = block(positions, hidden_states, depth)
        return hidden_states

    def _coda(self, positions, latent):
        hidden_states = self.model.norm(latent)
        for block in self._blocks()[-self.config.n_layers_in_coda :]:
            hidden_states = block(positions, hidden_states)
        return self.model.norm(hidden_states)

    def _core_step(self, step: LoopExecution, positions: torch.Tensor) -> torch.Tensor:
        # Each pass has its own KV history, so one forward can serve only one depth.
        depths = {span.depth for span in step.ordered_spans}
        if len(depths) != 1:
            raise RuntimeError(f"Huginn CORE batch mixes depths {sorted(depths)}")
        prepared = self._live_prepared(step)
        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _HuginnBatchState)
            assert prepared is not None
            prepared.packed_state = None
            latent, injection = pending.latent, pending.injection
        else:
            latent, injection = self._pop_core_states(step)
            latent = _pad_rows(latent, positions.shape[0])
            injection = _pad_rows(injection, positions.shape[0])
        depth = depths.pop()
        latent = self._replayable(
            step,
            ("core", depth),
            lambda h, inj, pos: self._core_pass(pos, h, inj, depth),
            (latent, injection),
            positions,
        )
        self._save_states(step, latent, injection)
        return latent

    @staticmethod
    def _replayable(
        step: LoopExecution,
        variant: tuple,
        function: Callable[..., torch.Tensor],
        hidden: tuple[torch.Tensor, ...],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``function(*hidden, positions)``; ``hidden`` tensors are ``[rows, width]``.

        A FULL decode CUDA Graph replays it when this batch width was captured.
        """
        graphs = step.cudagraph_manager
        if (
            graphs is None
            or graphs.mode_for(step) is not CUDAGraphMode.FULL
            or not (graphs.warming_up or hidden[0].shape[0] in graphs.full_decode_sizes)
        ):
            return function(*hidden, positions)
        # One stack, so that every graph shares the same input buffer.
        output, _ = graphs.run(
            variant,
            step,
            lambda stack, pos: function(*stack.unbind(0), pos),
            torch.stack(hidden),
            positions,
            mode=CUDAGraphMode.FULL,
            stack_input_blocks=len(hidden),
            stack_output_blocks=0,
            positions_index=1,
        )
        # The graph owns its output, and the next replay overwrites it.
        return output.clone()

    @staticmethod
    def _live_prepared(step: LoopExecution) -> PreparedBatch | None:
        prepared = step.prepared_batch
        return prepared if prepared is not None and prepared.keep_model_state else None

    def _save_states(
        self, step: LoopExecution, latent: torch.Tensor, injection: torch.Tensor
    ) -> None:
        """Keep the batch packed for the next pass, or cut it into per-span states."""
        spans = step.ordered_spans
        finished = tuple(step.op is LoopOp.CORE and span.last_core for span in spans)
        prepared = self._live_prepared(step)
        if prepared is not None and not any(finished):
            prepared.packed_state = _HuginnBatchState(
                latent, injection, spans, step.states_by_request
            )
        else:
            _store_states(step.states_by_request, spans, latent, injection, finished)

    @staticmethod
    def _pop_states(step: LoopExecution) -> list[_HuginnState]:
        return [
            cast(_HuginnState, step.states_by_request[span.request_id].pop(span.token_start))
            for span in step.ordered_spans
        ]

    def _pop_core_states(self, step: LoopExecution) -> tuple[torch.Tensor, torch.Tensor]:
        states = self._pop_states(step)
        latents = [state.latent for state in states]
        injections = [cast(torch.Tensor, state.injection) for state in states]
        if len(states) == 1:
            return latents[0], injections[0]
        return torch.cat(latents), torch.cat(injections)

    def _pop_coda_latents(self, step: LoopExecution) -> torch.Tensor:
        latents = [state.latent for state in self._pop_states(step)]
        return latents[0] if len(latents) == 1 else torch.cat(latents)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids) * math.sqrt(self.config.hidden_size)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def _checkpoint_name_map(self) -> dict[str, str]:
        """Map checkpoint tensors to parameters, without the two checked separately."""
        config = self.config
        names = {
            "transformer.wte.weight": "model.embed_tokens.weight",
            "transformer.adapter.weight": "model.adapter.weight",
            "transformer.ln_f.weight": "model.norm.weight",
        }
        block_names = {
            **{f"norm_{i}.weight": f"norm_{i}.weight" for i in range(1, 5)},
            "attn.Wqkv.weight": "self_attn.qkv.weight",
            "attn.qk_bias": "self_attn.qk_bias",
            "attn.proj.weight": "self_attn.proj.weight",
            "mlp.fc.weight": "mlp.fc.weight",
            "mlp.proj.weight": "mlp.proj.weight",
        }
        index = 0
        for group, count in (
            ("prelude", config.n_layers_in_prelude),
            ("core_block", config.n_layers_in_recurrent_block),
            ("coda", config.n_layers_in_coda),
        ):
            for local in range(count):
                for source, target in block_names.items():
                    names[f"transformer.{group}.{local}.{source}"] = (
                        f"model.layers.{index}.{target}"
                    )
                index += 1
        return names

    def load_weights(self, weights):
        """Load a Raven checkpoint; every tensor must appear exactly once."""
        names = self._checkpoint_name_map()
        expected = {*names, "freqs_cis", "lm_head.weight"}
        parameters = dict(self.named_parameters())
        seen: set[str] = set()
        loaded: set[str] = set()
        head = None
        for name, tensor in weights:
            if name not in expected or name in seen:
                raise ValueError(f"unexpected or duplicate Huginn weight {name}")
            seen.add(name)
            if name == "freqs_cis":
                self._load_rope_table(tensor)
                continue
            if name == "lm_head.weight":
                head = tensor.to(self.model.embed_tokens.weight.dtype, copy=True)
                continue
            target = names[name]
            parameter = parameters[target]
            shape = tuple(parameter.shape)
            if target.endswith("qk_bias"):
                shape = (shape[0], 1, *shape[1:])  # stored as [2, 1, heads, head_dim]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name}: expected {shape}, got {tuple(tensor.shape)}")
            tensor = tensor.reshape(parameter.shape)
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, tensor)
            loaded.add(target)
        if missing := expected - seen:
            raise ValueError(f"missing Huginn weights: {sorted(missing)}")
        embedding = cast(torch.Tensor, self.model.embed_tokens.weight)
        if head is None or not torch.equal(head.to(embedding.device), embedding):
            raise ValueError("lm_head.weight differs from the tied embedding")
        return loaded

    def _load_rope_table(self, table: torch.Tensor) -> None:
        """Check the checkpoint's ``freqs_cis`` and use it as the RoPE table.

        vLLM builds its table on the load device, which need not match Raven's CPU
        values bit for bit, so the check compares with a CPU reference instead.
        """
        head_dim = self.config.head_dim
        if tuple(table.shape) != (1, MAX_POSITIONS, 1, head_dim // 2, 2):
            raise ValueError(f"unexpected freqs_cis shape {tuple(table.shape)}")
        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim
        inverse = 1.0 / (float(self.config.rope_base) ** exponent)
        positions = torch.arange(MAX_POSITIONS, dtype=torch.float32, device="cpu")
        angles = torch.outer(positions, inverse)
        reference = torch.cat((angles.cos(), angles.sin()), dim=-1)  # vLLM layout [4096, 96]
        stored = table.to("cpu", torch.float32)[0, :, 0]  # [4096, 48, (cos, sin)]
        stored = torch.cat((stored[..., 0], stored[..., 1]), dim=-1)
        error = (stored - reference).abs().max().item()
        if not error <= 1e-6:  # also rejects NaN
            raise ValueError(f"checkpoint freqs_cis differs from the CPU reference by {error}")
        for block in self._blocks():
            cache = block.self_attn.rotary_emb.cos_sin_cache
            if cache.dtype != torch.float32:
                raise ValueError(f"the RoPE table must be FP32, got {cache.dtype}")
            cache.copy_(stored)
