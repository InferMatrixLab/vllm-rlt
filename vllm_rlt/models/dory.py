"""Dory's Prelude/Core/Coda loop execution on vLLM's DoryForCausalLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.model_executor.models.dory import DoryForCausalLM, justnorm

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors


@dataclass(slots=True)
class _DoryState:
    hidden_states: torch.Tensor
    injection: torch.Tensor | None


class LoopDoryForCausalLM(DoryForCausalLM):
    rlt_loop_ops = True

    @property
    def rlt_core_samples(self) -> bool:
        return self.config.n_output_layers == 0

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        step = loop_execution.get()
        if step is None:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        n_in = self.config.n_input_layers
        n_rec = self.config.n_recurrent_layers
        layers = self.backbone.layers

        if step.op is LoopOp.PRELUDE:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            )
            for layer in layers[:n_in]:
                hidden_states = layer(positions, hidden_states)
            self._save_states(step, hidden_states)
            return hidden_states

        if step.op is LoopOp.CORE:
            state, injection, next_injections = self._pop_core_states(
                step, input_ids, inputs_embeds
            )
            depth = step.ordered_spans[0].depth
            hidden_states = justnorm(state + injection)
            for layer in layers[n_in : n_in + n_rec]:
                hidden_states = layer(positions, hidden_states, loop_idx=depth)
            hidden_states = justnorm(hidden_states)
            if not (self.rlt_core_samples and all(span.last_core for span in step.ordered_spans)):
                self._save_states(step, hidden_states, next_injections)
            return hidden_states

        hidden_states = self._pop_coda_states(step)
        for layer in layers[n_in + n_rec :]:
            hidden_states = layer(positions, hidden_states)
        return hidden_states

    @staticmethod
    def _save_states(
        step: LoopExecution,
        hidden_states: torch.Tensor,
        injections: list[torch.Tensor | None] | None = None,
    ) -> None:
        spans = step.ordered_spans
        single = len(spans) == 1 and hidden_states.shape[0] == spans[0].token_count
        offset = 0
        for index, span in enumerate(spans):
            end = offset + span.token_count
            part = hidden_states if single else hidden_states[offset:end].clone()
            injection = part if injections is None else injections[index]
            step.states_by_request.setdefault(span.request_id, {})[span.token_start] = _DoryState(
                part, injection
            )
            offset = end

    def _pop_core_states(
        self,
        step: LoopExecution,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None]]:
        spans = step.ordered_spans
        embedded: torch.Tensor | None = None
        states: list[_DoryState] = []
        offset = 0
        for span in spans:
            end = offset + span.token_count
            if self.config.n_input_layers == 0 and span.depth == 0:
                if embedded is None:
                    if inputs_embeds is not None:
                        embedded = inputs_embeds
                    else:
                        assert input_ids is not None
                        embedded = self.embed_input_ids(input_ids)
                part = (
                    embedded
                    if len(spans) == 1 and embedded.shape[0] == span.token_count
                    else embedded[offset:end].clone()
                )
                state = _DoryState(part, part)
            else:
                saved = step.states_by_request[span.request_id].pop(span.token_start)
                assert isinstance(saved, _DoryState)
                state = saved
            states.append(state)
            offset = end
        injections: list[torch.Tensor] = []
        for s in states:
            assert s.injection is not None
            injections.append(s.injection)
        if len(states) == 1:
            hidden_states = states[0].hidden_states
            injection = injections[0]
        else:
            hidden_states = torch.cat([s.hidden_states for s in states], dim=0)
            # First-pass CORE states alias hidden_states and injection, so skip the duplicate cat.
            injection = (
                hidden_states
                if all(s.hidden_states is s.injection for s in states)
                else torch.cat(injections, dim=0)
            )
        next_injections = [
            None if span.last_core else state.injection
            for span, state in zip(spans, states, strict=True)
        ]
        return hidden_states, injection, next_injections

    @staticmethod
    def _pop_coda_states(step: LoopExecution) -> torch.Tensor:
        states = []
        for span in step.ordered_spans:
            state = step.states_by_request[span.request_id].pop(span.token_start)
            assert isinstance(state, _DoryState)
            states.append(state.hidden_states)
        return states[0] if len(states) == 1 else torch.cat(states, dim=0)
