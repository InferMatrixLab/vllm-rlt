# SPDX-License-Identifier: Apache-2.0
"""Nanbeige fixed-loop recurrent execution on vLLM's dense model components.

Nanbeige runs a fixed number of recurrent passes over one physical stack of
decoder layers. The checkpoint keeps one set of projections per layer that
every pass shares, while each pass maintains its own KV history: pass 0 uses
the layer's primary attention and deeper passes use the per-depth
``pass_caches`` attention modules, so vLLM's name-keyed KV binding gives each
depth a distinct cache group. The final norm runs at the end of every pass
unless the checkpoint sets ``skip_loop_final_norm``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.models.nanbeige.model_state import (
    LoopNanbeigeModelState,
    _NanbeigeState,
    store_nanbeige_states,
)
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors

logger = init_logger("vllm.rlt.nanbeige")
_IR_NATIVE_OP_NAMES = (
    "rms_norm",
    "fused_add_rms_norm",
    "rotary_embedding",
    "rotary_embedding_query_only",
)
__all__ = ["LoopNanbeigeForCausalLM", "LoopNanbeigeModelState"]


class _NanbeigeDecoderLayer(LlamaDecoderLayer):
    """One physical Nanbeige layer; weights are shared across loop passes."""

    def __init__(self, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        attention = cast(Any, self.self_attn)
        owner = cast(Attention, attention.attn)
        self.pass_caches = nn.ModuleList(
            [
                Attention(
                    owner.num_heads,
                    owner.head_size,
                    attention.scaling,
                    num_kv_heads=owner.num_kv_heads,
                    cache_config=vllm_config.cache_config,
                    per_layer_sliding_window=owner.sliding_window,
                    attn_backend=owner.get_attn_backend(),
                    prefix=f"{owner.layer_name}.pass{depth}",
                )
                for depth in range(1, max(getattr(config, "num_loops", 1), 1))
            ]
        )

    def _get_attention_for_depth(self, depth: int) -> Attention:
        if depth:
            return cast(Attention, self.pass_caches[depth - 1])
        return cast(Attention, self.self_attn.attn)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        depth: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        attention = cast(Any, self.self_attn)
        qkv, _ = attention.qkv_proj(hidden_states)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        attention_output = self._get_attention_for_depth(depth)(query, key, value)
        projected, _ = attention.o_proj(attention_output)
        hidden_states, residual = self.post_attention_layernorm(projected, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class LoopNanbeigeForCausalLM(LlamaForCausalLM):
    """Fixed-loop Nanbeige matching the vllm-rlt execution contract."""

    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_core_fast_path = True

    @staticmethod
    def get_model_state_cls() -> type[LoopNanbeigeModelState]:
        return LoopNanbeigeModelState

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_NanbeigeDecoderLayer)
        config = vllm_config.model_config.hf_config
        self.num_loops = max(getattr(config, "num_loops", 1), 1)
        self.skip_loop_final_norm = bool(getattr(config, "skip_loop_final_norm", False))
        self._pass_fns: dict[int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None] = {}
        compilation = getattr(vllm_config, "compilation_config", None)
        compilation_mode = (
            getattr(compilation, "mode", CompilationMode.NONE)
            if compilation is not None
            else CompilationMode.NONE
        )
        self._compile_passes = compilation_mode not in (None, CompilationMode.NONE)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is None:
            hidden_states = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.num_loops):
                hidden_states = self._run_pass(positions, hidden_states, depth)
            return hidden_states
        if step.op is not LoopOp.CORE:
            raise RuntimeError(f"Nanbeige does not implement {step.op.value} loop operations")
        return self._forward_core(step, input_ids, positions, inputs_embeds)

    def _forward_core(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        spans = step.ordered_spans
        if not spans:
            raise ValueError("Nanbeige CORE dispatch requires at least one span")
        depth = spans[0].depth
        if any(span.depth != depth for span in spans):
            raise ValueError("Nanbeige CORE dispatch requires a single loop depth")
        if not 0 <= depth < self.num_loops:
            raise ValueError(f"Nanbeige loop depth {depth} is outside 0..{self.num_loops - 1}")

        total_rows = positions.numel()
        if depth == 0:
            hidden_states = self._embed_inputs(input_ids, inputs_embeds, spans, total_rows)
        else:
            hidden_states = self._load_states(step, spans, total_rows)

        hidden_states, used_graph = self._execute_pass(step, positions, hidden_states, depth)
        store_nanbeige_states(
            step.states_by_request,
            spans,
            hidden_states,
            clone=used_graph,
        )
        return hidden_states

    def _embed_inputs(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        spans: tuple,
        total_rows: int,
    ) -> torch.Tensor:
        embedded = self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        live_rows = sum(span.token_count for span in spans)
        if embedded.shape[0] == total_rows and live_rows == total_rows:
            return embedded
        hidden_states = embedded.new_zeros((total_rows, *embedded.shape[1:]))
        hidden_states[:live_rows].copy_(embedded[:live_rows])
        return hidden_states

    @staticmethod
    def _load_states(
        step: LoopExecution,
        spans: tuple,
        total_rows: int,
    ) -> torch.Tensor:
        states = []
        for span in spans:
            saved = step.states_by_request[span.request_id].pop(span.token_start)
            assert isinstance(saved, _NanbeigeState)
            states.append(saved.hidden_states)
        first = states[0]
        if len(states) == 1 and first.shape[0] == total_rows:
            return first
        hidden_states = first.new_empty((total_rows, *first.shape[1:]))
        live_rows = sum(state.shape[0] for state in states)
        if len(states) == 1:
            hidden_states[:live_rows].copy_(first)
        else:
            torch.cat(states, dim=0, out=hidden_states[:live_rows])
        if live_rows < total_rows:
            hidden_states[live_rows:].zero_()
        return hidden_states

    def _execute_pass(
        self,
        step: LoopExecution,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, bool]:
        graphs = step.cudagraph_manager
        if graphs is None:
            return self._run_pass(positions, hidden_states, depth), False
        mode = graphs.mode_for(step)
        if mode is CUDAGraphMode.NONE:
            return self._run_pass(positions, hidden_states, depth), False

        def compute(hidden, _unused_a, _unused_b, positions):
            return self._run_pass(positions, hidden, depth)

        return graphs.run(
            (LoopOp.CORE, depth),
            step,
            compute,
            hidden_states,
            None,
            None,
            positions,
            mode=mode,
            stack_input_blocks=hidden_states.shape[0],
            stack_output_blocks=0,
            positions_index=3,
        )

    def _run_pass(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        depth: int,
    ) -> torch.Tensor:
        fn = self._get_pass_fn(depth)
        if fn is None:
            return self._run_pass_eager(positions, hidden_states, depth)
        try:
            return fn(positions, hidden_states)
        except Exception as exc:
            logger.warning("Nanbeige compiled pass %d failed: %r", depth, exc)
            self._pass_fns[depth] = None
            return self._run_pass_eager(positions, hidden_states, depth)

    def _run_pass_eager(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        depth: int,
    ) -> torch.Tensor:
        hidden = hidden_states
        residual = None
        for layer in self.model.layers:
            hidden, residual = layer(positions, hidden, residual, depth)
        if self.skip_loop_final_norm:
            return hidden + cast(torch.Tensor, residual)
        output, _ = self.model.norm(hidden, residual)
        return output

    def _get_pass_fn(self, depth: int):
        if not self._compile_passes:
            return None
        if depth not in self._pass_fns:
            compiled = torch.compile(partial(self._run_pass_eager, depth=depth), dynamic=True)
            from vllm.ir import enable_torch_wrap
            from vllm.ir.op import IrOp

            native_ops = tuple(
                op for name in _IR_NATIVE_OP_NAMES if (op := IrOp.registry.get(name)) is not None
            )

            def lower_and_run(positions, hidden_states):
                with ExitStack() as stack:
                    stack.enter_context(enable_torch_wrap(False))
                    for op in native_ops:
                        stack.enter_context(op.set_priority(["native"]))
                    return compiled(positions, hidden_states)

            self._pass_fns[depth] = lower_and_run
        return self._pass_fns[depth]
