"""Per-span and batch-resident cross-stage state for GLM-5.4 in vLLM-RLT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.worker.loop_execution import LoopStateStore


@dataclass(slots=True)
class GlmLoopSpanState:
    """State carried across a stage boundary for one `(request_id, token_start)` span.

    - `PRELUDE -> CORE[0]`: `hidden = x_0`, `beta = beta_0`, `topk` (empty on GLM-5.4).
    - `CORE[k] -> CORE[k+1]`: `hidden = x_{k+1}`, `beta = beta_{k+1}`, `topk = cycle-0 anchors`.
    - `CORE[K-1] -> CODA`: `hidden = x_K`, `beta = None`, `topk = coda anchors` (empty on GLM-5.4).
    """

    hidden: torch.Tensor
    beta: torch.Tensor | None = None
    topk: dict[int, torch.Tensor] | None = None


def fill_empty_topk(buf: torch.Tensor, start_row: int, end_row: int) -> None:
    """Fill padded Top-K rows with token 0 alone, matching upstream `empty_topk`.

    Keeping column 0 at 0 and columns 1..K-1 at -1 guarantees packed-union
    kernels always see one valid index per row while never reading stale data.
    """
    if start_row >= end_row:
        return
    tail = buf[start_row:end_row]
    tail.fill_(-1)
    tail[:, 0] = 0


def store_stage_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    hidden: torch.Tensor,
    beta: torch.Tensor | None,
    anchor_buffers: Mapping[int, torch.Tensor],
    anchor_ids: Sequence[int],
    *,
    clone: bool,
) -> None:
    """Slice and persist per-span stage states into `states_by_request`."""
    single_exact = not clone and len(spans) == 1 and hidden.shape[0] == spans[0].token_count
    offset = 0
    for span in spans:
        end = offset + span.token_count
        part_hidden = hidden if single_exact else hidden[offset:end].clone()
        part_beta: torch.Tensor | None = None
        if beta is not None:
            part_beta = beta if single_exact else beta[offset:end].clone()
        part_topk: dict[int, torch.Tensor] | None = None
        if anchor_ids:
            # Anchor Top-K buffers belong to the model and are overwritten by the
            # next CORE[0] step, so always clone when persisting into the store.
            part_topk = {
                anchor: anchor_buffers[anchor][offset:end].clone() for anchor in anchor_ids
            }
        states_by_request.setdefault(span.request_id, {})[span.token_start] = GlmLoopSpanState(
            hidden=part_hidden,
            beta=part_beta,
            topk=part_topk,
        )
        offset = end


def pop_and_pack_stage_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    total_rows: int,
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: Sequence[int],
    *,
    expect_beta: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pop per-span states in `spans` order, pack hidden/beta, and restore Top-K buffers."""
    saved_states: list[GlmLoopSpanState] = []
    for span in spans:
        req_states = states_by_request.get(span.request_id)
        if req_states is None or span.token_start not in req_states:
            raise KeyError(
                f"Missing GLM-5.4 stage state for request={span.request_id!r} "
                f"token_start={span.token_start}"
            )
        state = req_states.pop(span.token_start)
        if not req_states:
            states_by_request.pop(span.request_id, None)
        if not isinstance(state, GlmLoopSpanState):
            raise TypeError(f"Expected GlmLoopSpanState, got {type(state).__name__}")
        if state.hidden.shape[0] != span.token_count:
            raise ValueError(
                f"GLM-5.4 stage state row mismatch for request={span.request_id!r} "
                f"token_start={span.token_start}: expected {span.token_count}, "
                f"got {state.hidden.shape[0]}"
            )
        saved_states.append(state)

    live_rows = sum(span.token_count for span in spans)
    if live_rows > total_rows:
        raise ValueError(
            f"GLM-5.4 live token rows ({live_rows}) exceed target batch rows ({total_rows})"
        )

    first = saved_states[0]
    if len(saved_states) == 1 and live_rows == total_rows:
        hidden = first.hidden
        beta = first.beta if expect_beta else None
    else:
        hidden = first.hidden.new_empty((total_rows, first.hidden.shape[-1]))
        if len(saved_states) == 1:
            hidden[:live_rows].copy_(first.hidden)
        else:
            torch.cat([s.hidden for s in saved_states], dim=0, out=hidden[:live_rows])
        if live_rows < total_rows:
            hidden[live_rows:].zero_()

        beta = None
        if expect_beta:
            if first.beta is None:
                raise ValueError(
                    f"Missing GLM-5.4 beta damp gate state for request={spans[0].request_id!r} "
                    f"token_start={spans[0].token_start}"
                )
            beta = first.beta.new_empty((total_rows, first.beta.shape[-1]))
            if len(saved_states) == 1:
                if first.beta.shape[0] != spans[0].token_count:
                    raise ValueError(
                        f"GLM-5.4 beta row mismatch for request={spans[0].request_id!r}: "
                        f"expected {spans[0].token_count}, got {first.beta.shape[0]}"
                    )
                beta[:live_rows].copy_(first.beta)
            else:
                parts_beta: list[torch.Tensor] = []
                for span, s in zip(spans, saved_states, strict=True):
                    if s.beta is None:
                        raise ValueError(
                            f"Missing GLM-5.4 beta damp gate state for request={span.request_id!r} "
                            f"token_start={span.token_start}"
                        )
                    if s.beta.shape[0] != span.token_count:
                        raise ValueError(
                            f"GLM-5.4 beta row mismatch for request={span.request_id!r}: "
                            f"expected {span.token_count}, got {s.beta.shape[0]}"
                        )
                    parts_beta.append(s.beta)
                torch.cat(parts_beta, dim=0, out=beta[:live_rows])
            if live_rows < total_rows:
                beta[live_rows:].zero_()

    if expect_beta and beta is None:
        raise ValueError("GLM-5.4 CORE stage requires saved beta damp gate state")
    if expect_beta and beta is not None and beta.shape[0] != total_rows:
        raise ValueError(
            f"GLM-5.4 packed beta row count ({beta.shape[0]}) != total_rows ({total_rows})"
        )

    for anchor in restore_anchor_ids:
        buf = anchor_buffers[anchor]
        if buf.shape[0] < total_rows:
            raise ValueError(
                f"GLM-5.4 Top-K buffer for anchor {anchor} has {buf.shape[0]} rows, "
                f"need at least {total_rows}"
            )
        offset = 0
        for span, s in zip(spans, saved_states, strict=True):
            if s.topk is None or anchor not in s.topk:
                raise KeyError(
                    f"Missing saved Top-K for anchor {anchor} on request={span.request_id!r} "
                    f"token_start={span.token_start}"
                )
            topk_part = s.topk[anchor]
            if topk_part.shape[0] != span.token_count or topk_part.shape[1:] != buf.shape[1:]:
                raise ValueError(
                    f"GLM-5.4 Top-K shape mismatch for anchor {anchor} on "
                    f"request={span.request_id!r}: expected {(span.token_count, *buf.shape[1:])}, "
                    f"got {tuple(topk_part.shape)}"
                )
            end = offset + span.token_count
            buf[offset:end].copy_(topk_part)
            offset = end
        if live_rows < total_rows:
            fill_empty_topk(buf, live_rows, total_rows)

    return hidden, beta


@dataclass(slots=True)
class GlmLoopBatchState:
    """Zero-copy batch-resident state kept across stages while `PreparedBatch` stays live.

    Stores `stack` with shape `(1, total_rows, hidden)` directly so graph replays
    can pass `step.graph_stack` (`entry.inputs[0]`) verbatim across stages with
    zero hidden copy. When `LoopInputBuilder.clear_prepared_batch()` triggers
    `unpack()` before any other batch executes, hidden, beta, and any live anchor
    Top-K slices are cloned into `states_by_request` before subsequent forwards
    can overwrite shared graph or anchor buffers.
    """

    stack: torch.Tensor
    beta: torch.Tensor | None
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    anchor_buffers: Mapping[int, torch.Tensor]
    anchor_ids: tuple[int, ...]
    source_stage: tuple[str, int] = ("", -1)
    from_graph: bool = False

    @property
    def hidden(self) -> torch.Tensor:
        return self.stack[0]

    def matches_spans(self, spans: tuple[LoopSpan, ...]) -> bool:
        return len(self.spans) == len(spans) and all(
            (a.request_id, a.token_start, a.token_count)
            == (b.request_id, b.token_start, b.token_count)
            for a, b in zip(self.spans, spans, strict=True)
        )

    def unpack(self) -> None:
        store_stage_states(
            self.states_by_request,
            self.spans,
            self.stack[0],
            self.beta,
            self.anchor_buffers,
            self.anchor_ids,
            clone=self.from_graph or bool(self.anchor_ids),
        )
