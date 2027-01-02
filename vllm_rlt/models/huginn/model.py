"""Huginn-0125 (``RavenForCausalLM``): 2 Prelude, 4 recurrent Core and 2 Coda blocks.

Token ``p`` has a fixed injection (the Prelude output) and a recurrent latent.
While a batch stays the same they are one ``[2, rows, hidden]`` stack:

* PRELUDE makes the stack ``(latent, injection)``. Raven's adapter reads
  ``cat([latent, injection])``; its injection half is applied here, once.
* CORE pass ``k`` runs ``adapter_latent(latent) + injection`` and the Core blocks
  against the KV history of pass ``k``, and writes the new latent into ``stack[0]``.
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
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.huginn.config import MAX_POSITIONS
from vllm_rlt.models.huginn.latent import initial_latent
from vllm_rlt.models.huginn.layers import HuginnBlock
from vllm_rlt.models.huginn.model_state import HuginnModelState
from vllm_rlt.worker.loop_execution import (
    LoopExecution,
    LoopStateStore,
    PreparedBatch,
    loop_execution,
    pack_hidden_states,
)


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

    The tensors may be views of a graph's buffer, so every span gets a copy. A
    finished span keeps its latent only.
    """
    offset = 0
    for span, last in zip(spans, finished, strict=True):
        end = offset + span.token_count
        states_by_request.setdefault(span.request_id, {})[span.token_start] = _HuginnState(
            latent[offset:end].clone(), None if last else injection[offset:end].clone()
        )
        offset = end


@dataclass(slots=True)
class _HuginnBatchState:
    """The packed state kept across forwards while a PreparedBatch stays live.

    ``stack`` can be the buffer that CORE graphs share, so ``unpack`` has to run
    before a forward for another batch.
    """

    stack: torch.Tensor  # [(latent, injection), rows, hidden]
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    finished: bool  # every span ran its last pass: only the latent is still needed

    def unpack(self) -> None:
        _store_states(
            self.states_by_request,
            self.spans,
            self.stack[0],
            self.stack[1],
            (self.finished,) * len(self.spans),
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
        # Raven's adapter, split along its input into the [latent, injection] halves.
        self.adapter_latent, self.adapter_injection = (
            ReplicatedLinear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
                return_bias=False,
                prefix=maybe_prefix(prefix, name),
            )
            for name in ("adapter_latent", "adapter_injection")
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
            return self._coda_step(step, positions)

        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if step is None:
            # vLLM profiling and warmup: one dense forward over every pass.
            injection = self._prelude(positions, inputs_embeds)
            latent = self._initial_latent(positions, latent_seeds)
            for depth in range(self.config.mean_recurrence):
                latent = self._core_pass(positions, latent, injection, depth)
            return self._coda(positions, latent)
        return self._prelude_step(step, positions, inputs_embeds, latent_seeds)

    def _prelude_step(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
        seeds: torch.Tensor | None,
    ) -> torch.Tensor:
        graphs = step.cudagraph_manager
        if seeds is None:
            if not (graphs is not None and graphs.warming_up):
                raise RuntimeError("Huginn PRELUDE needs latent_seeds from HuginnModelState")
            # The buffer that a replay later copies each batch's seeds into.
            seeds = torch.zeros_like(positions, dtype=torch.int64)
        prepared = self._live_prepared(step)
        if prepared is not None:
            prepared.unpack_state()

        def prelude(embeds, seeds, positions):
            latent = self._initial_latent(positions, seeds)
            return torch.stack((latent, self._prelude(positions, embeds[0])))

        stack = self._replayable(
            step, ("prelude",), prelude, inputs_embeds[None], seeds, positions
        )
        self._save_states(step, stack)
        return stack[1]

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
        """Return the projected injection that every CORE pass adds."""
        for block in self._blocks()[: self.config.n_layers_in_prelude]:
            hidden_states = block(positions, hidden_states)
        return self.model.adapter_injection(hidden_states)

    def _core_pass(self, positions, latent, injection, depth: int):
        hidden_states = self.model.adapter_latent(latent).add_(injection)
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
        depth = depths.pop()
        prepared = self._live_prepared(step)
        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _HuginnBatchState) and not pending.finished
            assert prepared is not None
            prepared.packed_state = None
            stack = pending.stack
        else:
            stack = torch.stack(self._pop_core_states(step, positions.shape[0]))

        def core(stack, positions):
            stack[0].copy_(self._core_pass(positions, stack[0], stack[1], depth))
            return stack[0]

        step.graph_stack = None
        self._replayable(step, ("core", depth), core, stack, positions, output_blocks=1)
        # A replay that keeps state leaves the result in the graph's own buffer.
        if step.graph_stack is not None:
            stack = step.graph_stack
        self._save_states(step, stack)
        return stack[0]

    def _coda_step(self, step: LoopExecution, positions: torch.Tensor) -> torch.Tensor:
        prepared = self._live_prepared(step)
        pending = prepared.packed_state if prepared is not None else None
        if pending is not None:
            assert isinstance(pending, _HuginnBatchState) and pending.finished
            assert prepared is not None
            prepared.packed_state = None
            latent = pending.stack[0]
        else:
            latent = self._pop_coda_latents(step, positions.shape[0])
        return self._replayable(
            step,
            ("coda",),
            lambda stack, positions: self._coda(positions, stack[0]),
            latent[None],
            positions,
        )

    @staticmethod
    def _replayable(
        step: LoopExecution,
        variant: tuple,
        function: Callable[..., torch.Tensor],
        stack: torch.Tensor,
        *inputs: torch.Tensor,
        output_blocks: int = 0,
    ) -> torch.Tensor:
        """Run ``function(stack, *inputs)``; ``stack`` is ``[blocks, rows, width]``.

        A FULL decode CUDA Graph replays it when this batch width was captured. With
        ``output_blocks`` the function writes its result into ``stack`` in place.
        ``positions`` is the last input.
        """
        graphs = step.cudagraph_manager
        if (
            graphs is None
            or graphs.mode_for(step) is not CUDAGraphMode.FULL
            or not (graphs.warming_up or stack.shape[1] in graphs.full_decode_sizes)
        ):
            return function(stack, *inputs)
        output, _ = graphs.run(
            variant,
            step,
            function,
            stack,
            *inputs,
            mode=CUDAGraphMode.FULL,
            stack_input_blocks=stack.shape[0],
            stack_output_blocks=output_blocks,
            positions_index=len(inputs),
        )
        # Otherwise the graph owns its output, and the next replay overwrites it.
        return output if output_blocks else output.clone()

    @staticmethod
    def _live_prepared(step: LoopExecution) -> PreparedBatch | None:
        prepared = step.prepared_batch
        return prepared if prepared is not None and prepared.keep_model_state else None

    def _save_states(self, step: LoopExecution, stack: torch.Tensor) -> None:
        """Keep the batch packed for the next forward, or cut it into per-span states."""
        spans = step.ordered_spans
        finished = tuple(step.op is LoopOp.CORE and span.last_core for span in spans)
        prepared = self._live_prepared(step)
        if prepared is not None and (all(finished) or not any(finished)):
            prepared.packed_state = _HuginnBatchState(
                stack, spans, step.states_by_request, all(finished)
            )
        else:
            _store_states(step.states_by_request, spans, stack[0], stack[1], finished)

    @staticmethod
    def _pop_states(step: LoopExecution) -> list[_HuginnState]:
        return [
            cast(_HuginnState, step.states_by_request[span.request_id].pop(span.token_start))
            for span in step.ordered_spans
        ]

    def _pop_core_states(
        self, step: LoopExecution, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        states = self._pop_states(step)
        return (
            pack_hidden_states([state.latent for state in states], rows),
            pack_hidden_states([cast(torch.Tensor, state.injection) for state in states], rows),
        )

    def _pop_coda_latents(self, step: LoopExecution, rows: int) -> torch.Tensor:
        return pack_hidden_states([state.latent for state in self._pop_states(step)], rows)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids) * math.sqrt(self.config.hidden_size)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def _weights_mapper(self) -> WeightsMapper:
        """Rename Raven's tensors; norm and MLP names pass through unchanged."""
        config = self.config
        prefixes = {
            "transformer.wte.": "model.embed_tokens.",
            "transformer.adapter_latent.": "model.adapter_latent.",
            "transformer.adapter_injection.": "model.adapter_injection.",
            "transformer.ln_f.": "model.norm.",
        }
        index = 0
        for group, count in (
            ("prelude", config.n_layers_in_prelude),
            ("core_block", config.n_layers_in_recurrent_block),
            ("coda", config.n_layers_in_coda),
        ):
            for local in range(count):
                prefixes[f"transformer.{group}.{local}."] = f"model.layers.{index}."
                index += 1
        return WeightsMapper(
            orig_to_new_substr={
                ".attn.Wqkv.": ".self_attn.qkv.",
                ".attn.qk_bias": ".self_attn.qk_bias",
                ".attn.proj.": ".self_attn.proj.",
            },
            orig_to_new_prefix=prefixes,
        )

    def _checkpoint_names(self) -> set[str]:
        """Every tensor a Raven checkpoint must hold; ``lm_head.weight`` is optional."""
        names = {
            "freqs_cis",
            "transformer.wte.weight",
            "transformer.adapter.weight",
            "transformer.ln_f.weight",
        }
        block = (
            *(f"norm_{i}.weight" for i in range(1, 5)),
            "attn.Wqkv.weight",
            "attn.qk_bias",
            "attn.proj.weight",
            "mlp.fc.weight",
            "mlp.proj.weight",
        )
        for group, count in (
            ("prelude", self.config.n_layers_in_prelude),
            ("core_block", self.config.n_layers_in_recurrent_block),
            ("coda", self.config.n_layers_in_coda),
        ):
            names |= {f"transformer.{group}.{i}.{name}" for i in range(count) for name in block}
        return names

    def load_weights(self, weights):
        """Load a Raven checkpoint; every required tensor must appear exactly once."""
        required = self._checkpoint_names()
        seen: set[str] = set()

        def checked():
            # On the original names: two of them could be renamed to the same parameter.
            for name, tensor in weights:
                if name not in required | {"lm_head.weight"} or name in seen:
                    raise ValueError(f"unexpected or duplicate Huginn weight {name}")
                seen.add(name)
                if name == "freqs_cis":
                    self._load_rope_table(tensor)
                    continue
                if name == "transformer.adapter.weight":
                    width = self.config.hidden_size
                    if tuple(tensor.shape) != (width, 2 * width):
                        raise ValueError(f"{name}: expected {(width, 2 * width)}")
                    yield "transformer.adapter_latent.weight", tensor[:, :width]
                    yield "transformer.adapter_injection.weight", tensor[:, width:]
                    continue
                if name.endswith(".attn.qk_bias"):
                    heads, head_dim = self.config.num_attention_heads, self.config.head_dim
                    if tuple(tensor.shape) != (2, 1, heads, head_dim):
                        raise ValueError(f"{name}: expected [2, 1, heads, head_dim]")
                    tensor = tensor.squeeze(1)
                yield name, tensor

        # The loader skips lm_head.weight: it is the tied embedding parameter.
        loaded = AutoWeightsLoader(self).load_weights(checked(), mapper=self._weights_mapper())
        if missing := required - seen:
            raise ValueError(f"missing Huginn weights: {sorted(missing)}")
        return loaded

    def _load_rope_table(self, table: torch.Tensor) -> None:
        """Use the checkpoint's FP32 ``freqs_cis`` as the RoPE table.

        vLLM builds its table on the load device, which need not match Raven's CPU
        values bit for bit. Every layer shares one table, so one copy is enough.
        """
        head_dim = self.config.head_dim
        if tuple(table.shape) != (1, MAX_POSITIONS, 1, head_dim // 2, 2):
            raise ValueError(f"unexpected freqs_cis shape {tuple(table.shape)}")
        cache = self._blocks()[0].self_attn.rotary_emb.cos_sin_cache
        if cache.dtype != torch.float32:
            raise ValueError(f"the RoPE table must be FP32, got {cache.dtype}")
        stored = table[0, :, 0]  # [4096, head_dim // 2, (cos, sin)]
        cache.copy_(torch.cat((stored[..., 0], stored[..., 1]), dim=-1))  # vLLM's layout
