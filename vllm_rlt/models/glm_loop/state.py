"""Per-span and batch-resident cross-stage state for GLM-5.4 in vLLM-RLT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore, PreparedBatch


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
    # Ascend computes beta in the gate. Hidden-only boundaries need an explicit
    # producer to distinguish Prelude from the last Core after rebatching.
    source_stage: tuple[str, int] | None = None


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
    source_stage: tuple[str, int] | None = None,
) -> None:
    """Slice and persist per-span stage states into `states_by_request`."""
    if not spans:
        return

    if len(spans) == 1:
        span = spans[0]
        live_rows = span.token_count
        single_exact = not clone and hidden.shape[0] == live_rows
        part_hidden = hidden if single_exact else hidden[:live_rows].clone()
        part_beta: torch.Tensor | None = None
        if beta is not None:
            part_beta = (
                beta if (single_exact and beta.shape[0] == live_rows) else beta[:live_rows].clone()
            )
        part_topk: dict[int, torch.Tensor] | None = (
            {anchor: anchor_buffers[anchor][:live_rows].clone() for anchor in anchor_ids}
            if anchor_ids
            else None
        )
        states_by_request.setdefault(span.request_id, {})[span.token_start] = GlmLoopSpanState(
            hidden=part_hidden,
            source_stage=source_stage,
            beta=part_beta,
            topk=part_topk,
        )
        return

    lengths = [span.token_count for span in spans]
    live_rows = sum(lengths)
    # Clone each live slice once into an owned snapshot so multi-span unpacking
    # issues O(1 + len(anchor_ids)) copies instead of O(len(spans) * anchors),
    # and no stored view points into a reusable graph or anchor buffer.
    hidden_parts = hidden[:live_rows].clone().split(lengths, dim=0)
    beta_parts = beta[:live_rows].clone().split(lengths, dim=0) if beta is not None else None
    topk_by_anchor = {
        anchor: anchor_buffers[anchor][:live_rows].clone().split(lengths, dim=0)
        for anchor in anchor_ids
    }
    for idx, span in enumerate(spans):
        part_topk = (
            {anchor: parts[idx] for anchor, parts in topk_by_anchor.items()}
            if topk_by_anchor
            else None
        )
        states_by_request.setdefault(span.request_id, {})[span.token_start] = GlmLoopSpanState(
            hidden=hidden_parts[idx],
            source_stage=source_stage,
            beta=None if beta_parts is None else beta_parts[idx],
            topk=part_topk,
        )


def pop_and_pack_stage_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    total_rows: int,
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: Sequence[int],
    *,
    expect_beta: bool,
    expected_source_stage: tuple[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pop per-span states in `spans` order, pack hidden/beta, and restore Top-K buffers."""
    if not spans:
        raise ValueError("GLM-5.4 stage restore requires at least one span")

    saved_states: list[GlmLoopSpanState] = []
    for span in spans:
        req_states = states_by_request.get(span.request_id)
        if req_states is None or span.token_start not in req_states:
            raise KeyError(
                f"Missing GLM-5.4 stage state for request={span.request_id!r} "
                f"token_start={span.token_start}"
            )
        state = req_states[span.token_start]
        if not isinstance(state, GlmLoopSpanState):
            raise TypeError(f"Expected GlmLoopSpanState, got {type(state).__name__}")
        if expected_source_stage is not None and state.source_stage != expected_source_stage:
            raise ValueError(
                f"GLM-5.4 expected state from {expected_source_stage}, got {state.source_stage}"
            )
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
    else:
        hidden = first.hidden.new_empty((total_rows, *first.hidden.shape[1:]))
        if len(saved_states) == 1:
            hidden[:live_rows].copy_(first.hidden)
        else:
            torch.cat([s.hidden for s in saved_states], dim=0, out=hidden[:live_rows])
        if live_rows < total_rows:
            hidden[live_rows:].zero_()

    beta: torch.Tensor | None = None
    if expect_beta:
        beta_parts: list[torch.Tensor] = []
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
            beta_parts.append(s.beta)
        if len(beta_parts) == 1 and live_rows == total_rows:
            beta = beta_parts[0]
        else:
            beta = beta_parts[0].new_empty((total_rows, *beta_parts[0].shape[1:]))
            if len(beta_parts) == 1:
                beta[:live_rows].copy_(beta_parts[0])
            else:
                torch.cat(beta_parts, dim=0, out=beta[:live_rows])
            if live_rows < total_rows:
                beta[live_rows:].zero_()

    # A malformed later anchor must not overwrite earlier live or padded rows.
    # Retain only references to the saved slices until all anchors validate.
    topk_writes: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    for anchor in restore_anchor_ids:
        buf = anchor_buffers[anchor]
        if buf.shape[0] < total_rows:
            raise ValueError(
                f"GLM-5.4 Top-K buffer for anchor {anchor} has {buf.shape[0]} rows, "
                f"need at least {total_rows}"
            )
        row_shape = buf.shape[1:]
        dtype, device = buf.dtype, buf.device
        topk_parts: list[torch.Tensor] = []
        for span, s in zip(spans, saved_states, strict=True):
            if s.topk is None or anchor not in s.topk:
                raise KeyError(
                    f"Missing saved Top-K for anchor {anchor} on request={span.request_id!r} "
                    f"token_start={span.token_start}"
                )
            topk_part = s.topk[anchor]
            if topk_part.shape != (span.token_count, *row_shape):
                raise ValueError(
                    f"GLM-5.4 Top-K shape mismatch for anchor {anchor} on "
                    f"request={span.request_id!r}: expected {(span.token_count, *row_shape)}, "
                    f"got {tuple(topk_part.shape)}"
                )
            if topk_part.dtype != dtype or topk_part.device != device:
                raise ValueError(
                    f"GLM-5.4 Top-K type or device mismatch for anchor {anchor} on "
                    f"request={span.request_id!r}: expected {dtype} on {device}, "
                    f"got {topk_part.dtype} on {topk_part.device}"
                )
            topk_parts.append(topk_part)
        topk_writes.append((buf, topk_parts))

    for buf, topk_parts in topk_writes:
        if len(topk_parts) == 1:
            buf[:live_rows].copy_(topk_parts[0])
        else:
            torch.cat(topk_parts, dim=0, out=buf[:live_rows])
        if live_rows < total_rows:
            fill_empty_topk(buf, live_rows, total_rows)

    # Consume only after validating and packing the entire batch.
    for span in spans:
        req_states = states_by_request[span.request_id]
        del req_states[span.token_start]
        if not req_states:
            del states_by_request[span.request_id]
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
            source_stage=self.source_stage,
        )


def prepared_for_stage(step: LoopExecution) -> PreparedBatch | None:
    """Evacuate retained state before reusing its buffers or changing retention."""
    prepared = step.prepared_batch
    if prepared is None:
        return None
    if step.op is LoopOp.PRELUDE or not prepared.keep_model_state:
        prepared.unpack_state()
    return prepared if prepared.keep_model_state else None


def save_stage(
    step: LoopExecution,
    prepared: PreparedBatch | None,
    stack: torch.Tensor,
    beta: torch.Tensor | None,
    anchor_buffers: Mapping[int, torch.Tensor],
    anchor_ids: tuple[int, ...],
    *,
    source_stage: tuple[str, int],
    from_graph: bool = False,
) -> None:
    if prepared is not None:
        prepared.packed_state = GlmLoopBatchState(
            stack=stack,
            beta=beta,
            spans=step.ordered_spans,
            states_by_request=step.states_by_request,
            anchor_buffers=anchor_buffers,
            anchor_ids=anchor_ids,
            source_stage=source_stage,
            from_graph=from_graph,
        )
    else:
        store_stage_states(
            step.states_by_request,
            step.ordered_spans,
            stack[0],
            beta,
            anchor_buffers,
            anchor_ids,
            clone=from_graph or bool(anchor_ids),
            source_stage=source_stage,
        )


def restore_stage(
    step: LoopExecution,
    prepared: PreparedBatch | None,
    total_rows: int,
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: tuple[int, ...],
    *,
    expected_source_stage: tuple[str, int],
    expect_beta: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(stack, beta)` with `stack` shaped `(1, total_rows, hidden)`."""
    live_rows = sum(span.token_count for span in step.ordered_spans)
    pending = prepared.packed_state if prepared is not None else None
    if pending is not None:
        if not isinstance(pending, GlmLoopBatchState):
            raise TypeError(f"Expected GlmLoopBatchState, got {type(pending).__name__}")
        assert prepared is not None
        if (
            pending.matches_spans(step.ordered_spans)
            and pending.source_stage == expected_source_stage
            and pending.stack.shape[1] == total_rows
            and (
                not expect_beta
                or (pending.beta is not None and pending.beta.shape[0] == total_rows)
            )
            and all(anchor in pending.anchor_ids for anchor in restore_anchor_ids)
        ):
            prepared.packed_state = None
            if live_rows < total_rows:
                for anchor in restore_anchor_ids:
                    fill_empty_topk(anchor_buffers[anchor], live_rows, total_rows)
            return pending.stack, pending.beta
        prepared.unpack_state()

    hidden, beta = pop_and_pack_stage_states(
        step.states_by_request,
        step.ordered_spans,
        total_rows,
        anchor_buffers,
        restore_anchor_ids,
        expect_beta=expect_beta,
        expected_source_stage=expected_source_stage,
    )
    return hidden.unsqueeze(0), beta
