"""Execute Inkling CORE with compact variants or a packed KV layout."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.models.inkling2.metadata import use_attention_metadata
from vllm_rlt.models.inkling2.state import pack_core_inputs

if TYPE_CHECKING:
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel

    from vllm_rlt.core.loop_types import LoopSpan
    from vllm_rlt.models.inkling2.model import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling2.state import _InklingState
    from vllm_rlt.worker.loop_execution import LoopExecution


@dataclass(slots=True)
class CompactCoreGroup:
    depth: int
    final: bool
    spans: tuple[LoopSpan, ...]
    rows: slice
    metadata: dict[str, Any]
    # The model takes ownership of the span activations when this group executes.
    state: _InklingState = field(init=False, repr=False)


@dataclass
class _CompactCoreExecution:
    groups: tuple[CompactCoreGroup, ...]
    positions: torch.Tensor
    tau: torch.Tensor | None
    stack: torch.Tensor
    num_blocks: int
    messages: list[torch.Tensor | None] | None = None
    attention: torch.Tensor | None = None


@dataclass
class _PackedCoreExecution:
    metadata: tuple
    positions: torch.Tensor
    tau: torch.Tensor | None
    stack: torch.Tensor
    num_blocks: int
    later_rows: torch.Tensor | None
    first_inputs: torch.Tensor | None
    later_inputs: torch.Tensor | None
    bank: torch.Tensor | None
    row_routes: torch.Tensor
    messages: torch.Tensor | None = None
    attention: torch.Tensor | None = None
    coda_inputs: torch.Tensor | None = None


_compact_core_execution = ContextVar("compact_core_execution", default=None)


def _select_later_rows(tensor, rows, width):
    if rows is None or rows.shape[0] == width:
        return tensor
    return tensor.index_select(-2, rows)


def prepare_packed_qkv(
    model,
    i,
    qkv,
    first,
    later,
    bank,
    routes,
    width,
    *,
    normalize_first,
    first_is_full,
    later_rows=None,
):
    layer = model.layers[i]
    norm = layer.attn_norm
    messages = mixed = None
    if bank is not None:
        messages = attn_res(
            bank[:1],
            bank[1],
            None,
            model.message_queries[i - model.loop_core.start],
            None,
            0.0,
            True,
        )
        later = _select_later_rows(later, later_rows, width)
        weights = norm.weight.expand(3, -1) if layer.is_local else norm.weight
        mixed = layer.blend(slice(0, 3), later.expand(3, -1, -1), messages[:3], weights, norm.eps)
    pack_core_inputs(
        qkv,
        first,
        mixed,
        routes,
        width,
        norm,
        normalize_first=normalize_first,
        first_is_full=first_is_full,
    )
    return messages


def _prepare_execution_qkv(model, i, execution, qkv, inputs=None):
    execution.messages = prepare_packed_qkv(
        model,
        i,
        qkv,
        execution.first_inputs if inputs is None else inputs,
        execution.later_inputs if inputs is None else inputs,
        execution.bank,
        execution.row_routes,
        execution.positions.numel(),
        normalize_first=inputs is not None,
        first_is_full=inputs is not None,
        later_rows=execution.later_rows if inputs is not None else None,
    )


def _prepare_qkv(model, i, qkv):
    execution = _compact_core_execution.get()
    if execution is None:
        qkv.zero_()
        return
    if isinstance(execution, _PackedCoreExecution):
        _prepare_execution_qkv(model, i, execution, qkv)
        return
    layer = model.layers[i]
    execution.messages = []
    norm = layer.attn_norm
    weights = norm.weight.expand(3, -1) if layer.is_local else norm.weight
    for group in execution.groups:
        inputs = group.state.inputs.expand(3, -1, -1)
        bank = group.state.bank
        message = None
        if bank is not None:
            message = attn_res(
                bank[:1],
                bank[1],
                None,
                model.message_queries[i - model.loop_core.start],
                None,
                0.0,
                True,
            )
            inputs = layer.blend(slice(0, 3), inputs, message[:3], weights, norm.eps)
        qkv[:, group.rows].copy_(inputs)
        execution.messages.append(message)
    qkv[:, execution.stack.shape[1] :].zero_()


@eager_break_during_capture
def _start_compact_layers(model, qkv):
    _prepare_qkv(model, model.loop_core.start, qkv)


@eager_break_during_capture
def _run_core_attention(model, i, out, q, r, gate, sinks, k, v, k_dynamic, v_dynamic):
    execution = _compact_core_execution.get()
    if execution is None:
        out.zero_()
        return
    layer = model.layers[i]
    tau = execution.tau
    if isinstance(execution, _PackedCoreExecution):
        live = execution.positions.numel()
        attn, metadata = execution.metadata[i - model.loop_core.start]
        with use_attention_metadata(metadata):
            attn._attention(
                execution.positions,
                q[:live],
                r[:live],
                gate[:live],
                sinks[:live],
                k[:live],
                v[:live],
                None if k_dynamic is None else k_dynamic[:live],
                None if v_dynamic is None else v_dynamic[:live],
                None if layer.is_local else tau,
                out[:live],
            )
        out[live:].zero_()
        return
    for group in execution.groups:
        rows = group.rows
        with use_attention_metadata(group.metadata):
            layer.attn._attention(
                execution.positions[rows],
                q[rows],
                r[rows],
                gate[rows],
                sinks[rows],
                k[rows],
                v[rows],
                None if k_dynamic is None else k_dynamic[rows],
                None if v_dynamic is None else v_dynamic[rows],
                None if layer.is_local or tau is None else tau[rows],
                out[rows],
                group.depth,
            )
    out[execution.stack.shape[1] :].zero_()


def project_core_attention(model, i, qkv_inputs, *, memory_format=torch.contiguous_format):
    attn = model.layers[i].attn
    xq, xk, xv = qkv_inputs.unbind()
    q, r, gate, sinks, k, v = attn._project(xq, xk, xv)
    k_dynamic = attn.k_sconv.dynamic_taps(xk)
    v_dynamic = attn.v_sconv.dynamic_taps(xv)
    out = torch.empty_like(gate, dtype=q.dtype, memory_format=memory_format)
    _run_core_attention(model, i, out, q, r, gate, sinks, k, v, k_dynamic, v_dynamic)
    return linear(out, attn.wo_ud.weight)


def prepare_packed_mlp(
    model,
    i,
    projected,
    mlp_inputs,
    positions,
    residual_stack,
    residual,
    attention,
    conv_owner,
    messages,
    routes,
    later_rows=None,
):
    layer = model.layers[i]
    norm = layer.mlp_norm
    mixed = layer.attn_sconv.conv_mix(
        projected,
        positions,
        attention,
        residual_stack,
        residual,
        model.attn_res.mlp_queries[i],
        norm if messages is None else None,
        owner=conv_owner,
    )
    width = positions.numel()
    later = (
        layer.blend(
            slice(3, 4),
            _select_later_rows(mixed, later_rows, width),
            messages[3:],
            norm.weight,
            norm.eps,
        )
        if messages is not None
        else None
    )
    pack_core_inputs(
        mlp_inputs,
        mixed,
        later,
        routes,
        width,
        norm,
        normalize_first=later is not None,
        first_is_full=True,
    )


@eager_break_during_capture
def _prepare_mlp(model, i, projected, mlp_inputs):
    execution = _compact_core_execution.get()
    if execution is None:
        mlp_inputs.zero_()
        return
    layer = model.layers[i]
    first = i % model.block_size == 0
    stack, blocks = execution.stack, execution.num_blocks
    partial = stack[blocks]
    execution.attention = torch.empty_like(partial)
    if isinstance(execution, _PackedCoreExecution):
        live = execution.positions.numel()
        attn, metadata = execution.metadata[i - model.loop_core.start]
        with use_attention_metadata(metadata):
            prepare_packed_mlp(
                model,
                i,
                projected[:live],
                mlp_inputs.unsqueeze(0),
                execution.positions,
                stack[: blocks + first],
                None if first else partial,
                execution.attention,
                attn.conv_states[0],
                execution.messages,
                execution.row_routes,
                execution.later_rows,
            )
        return
    assert execution.messages is not None
    for group, message in zip(execution.groups, execution.messages, strict=True):
        rows = group.rows
        with use_attention_metadata(group.metadata):
            mixed = layer.attn_sconv.conv_mix(
                projected[rows],
                execution.positions[rows],
                execution.attention[rows],
                stack[: blocks + first, rows],
                None if first else partial[rows],
                model.attn_res.mlp_queries[i],
                layer.mlp_norm if message is None else None,
                owner=layer.conv_states[group.depth],
            )
        if message is not None:
            norm = layer.mlp_norm
            mixed = layer.blend(slice(3, 4), mixed, message[3:], norm.weight, norm.eps)
        mlp_inputs[rows].copy_(mixed[0])
    mlp_inputs[stack.shape[1] :].zero_()


def finish_packed_layer(
    model, i, mlp_out, positions, stack, next_blocks, attention, residual, conv_owner
):
    following = i + 1
    return model.layers[i].mlp_sconv.conv_mix(
        mlp_out,
        positions,
        stack[next_blocks],
        stack[:next_blocks],
        None,
        model.attn_res.attn_queries[i],
        model.layers[following].attn_norm if following == model.loop_core.stop else None,
        addend=attention,
        residual=residual,
        owner=conv_owner,
    )


@eager_break_during_capture
def _finish_compact_layer(model, i, mlp_out, qkv):
    execution = _compact_core_execution.get()
    if execution is None:
        return
    layer = model.layers[i]
    first = i % model.block_size == 0
    stack, blocks = execution.stack, execution.num_blocks
    partial = stack[blocks]
    next_blocks = blocks + first
    assert execution.attention is not None
    if isinstance(execution, _PackedCoreExecution):
        following = i + 1
        last_layer = following == model.loop_core.stop
        attn, metadata = execution.metadata[i - model.loop_core.start]
        with use_attention_metadata(metadata):
            inputs = finish_packed_layer(
                model,
                i,
                mlp_out[: execution.positions.numel()],
                execution.positions,
                stack,
                next_blocks,
                execution.attention,
                None if first else partial,
                attn.conv_states[0],
            )
        execution.num_blocks = next_blocks
        if last_layer:
            execution.coda_inputs = inputs
        else:
            _prepare_execution_qkv(model, following, execution, qkv, inputs)
        return
    for group in execution.groups:
        rows = group.rows
        following = i + 1
        following_depth = group.depth
        if following == model.loop_core.stop:
            following_depth = 0 if group.final else group.depth + 1
            if not group.final:
                following = model.loop_core.start
        query = model.attn_res.attn_queries[following - 1]
        next_norm = None if following_depth else model.layers[following].attn_norm
        with use_attention_metadata(group.metadata):
            group.state.inputs = layer.mlp_sconv.conv_mix(
                mlp_out[rows],
                execution.positions[rows],
                stack[next_blocks, rows],
                stack[:next_blocks, rows],
                None,
                query,
                next_norm,
                addend=execution.attention[rows],
                residual=None if first else partial[rows],
                owner=layer.conv_states[group.depth],
            )
    execution.num_blocks = next_blocks
    if i + 1 < model.loop_core.stop:
        _prepare_qkv(model, i + 1, qkv)


def run_compact_layers(
    model: Inkling2LoopModel, qkv_inputs: torch.Tensor, mlp_inputs: torch.Tensor
) -> torch.Tensor:
    # The graph is keyed only by row width. Depth-specific KV and continuation
    # routing read the current execution inside the breakable graph callbacks.
    _start_compact_layers(model, qkv_inputs)
    for i in model.loop_core:
        layer = model.layers[i]
        projected = project_core_attention(model, i, qkv_inputs)
        _prepare_mlp(model, i, projected, mlp_inputs)
        _finish_compact_layer(model, i, layer.mlp(mlp_inputs), qkv_inputs)
    return qkv_inputs


def _run_compact_core_layers(model, step, positions, execution):
    token = _compact_core_execution.set(execution)
    try:
        if step.packed_core and step.cudagraph_manager is not None:
            if step.cudagraph_manager.replay_packed_core(positions, execution):
                return
        graph = step.cudagraph_manager is not None and step.cudagraph_manager.replay_compact_core(
            positions.numel()
        )
        if not graph:
            width, hidden = positions.numel(), execution.stack.shape[-1]
            run_compact_layers(
                model,
                execution.stack.new_empty((3, width, hidden)),
                execution.stack.new_empty((width, hidden)),
            )
    finally:
        _compact_core_execution.reset(token)


def _execute_packed_core(
    adapter: LoopInklingForConditionalGeneration,
    step: LoopExecution,
    positions: torch.Tensor,
    tau: torch.Tensor | None,
) -> torch.Tensor:
    pool = adapter._get_decode_state_pool(step)
    # The packed inputs are copied before any of the request slots are written.
    states = adapter._pop_core_states(step, step.ordered_spans, copy_slots=pool is None)
    first = states[0]
    live = sum(span.token_count for span in step.ordered_spans)
    stack = first.stack.new_empty((first.stack.shape[0], live, first.stack.shape[2]))
    blocks = first.num_blocks + 1
    torch.cat([state.stack[:blocks] for state in states], dim=1, out=stack[:blocks])
    later_rows, row_routes = [], []
    first_inputs, later_inputs, banks = [], [], []
    offset = first_count = 0
    for span, state in zip(step.ordered_spans, states, strict=True):
        end = offset + span.token_count
        if state.bank is None:
            row_routes.extend(range(-first_count - 1, -first_count - span.token_count - 1, -1))
            first_count += span.token_count
            first_inputs.append(state.inputs)
        else:
            row_routes.extend(range(len(later_rows), len(later_rows) + span.token_count))
            later_rows.extend(range(offset, end))
            later_inputs.append(state.inputs)
            banks.append(state.bank)
        offset = end
    assert offset == live
    rows = async_tensor_h2d(later_rows + row_routes, dtype=torch.long, device=positions.device)
    execution = _PackedCoreExecution(
        step.packed_core_metadata,
        positions[:live],
        None if tau is None else tau[:live],
        stack,
        first.num_blocks,
        rows[: len(later_rows)] if later_rows else None,
        torch.cat(first_inputs, dim=1) if first_inputs else None,
        torch.cat(later_inputs, dim=1) if later_inputs else None,
        torch.cat(banks, dim=1) if banks else None,
        rows[len(later_rows) :],
    )
    _run_compact_core_layers(adapter.model, step, positions, execution)
    if any(span.propose_draft for span in step.ordered_spans):
        assert execution.coda_inputs is not None
        adapter._store_propose_drafts(
            step,
            execution.stack,
            torch.cat([state.prelude for state in states], dim=0),
            execution.coda_inputs,
            first.prelude_blocks,
            execution.num_blocks,
        )
    if pool is not None:
        adapter._store_packed_decode(step, pool, states, execution)
        return stack[execution.num_blocks]

    offset = 0
    for span, state in zip(step.ordered_spans, states, strict=True):
        end = offset + span.token_count
        state.stack = stack[:, offset:end]
        state.num_blocks = execution.num_blocks
        # This row no longer belongs to the shared state from the previous pass.
        state.frame = None
        state.frame_start = 0
        state.live_tokens = None
        if span.last_core:
            state.bank = None
            state.inputs = execution.coda_inputs[:, offset:end]
        else:
            previous_inputs = state.inputs if state.bank is not None else None
            adapter._prepare_next_core_state(state, previous_inputs)
        step.states_by_request[span.request_id][span.token_start] = state
        offset = end
    return stack[execution.num_blocks]


def execute_compact_core(
    adapter: LoopInklingForConditionalGeneration,
    step: LoopExecution,
    positions: torch.Tensor,
    tau: torch.Tensor | None,
) -> torch.Tensor:
    """Run shared CORE weights, using one packed attention and convolution when supported."""
    if step.packed_core:
        return _execute_packed_core(adapter, step, positions, tau)
    groups = step.core_groups
    for group in groups:
        states = adapter._pop_core_states(step, group.spans)
        group.state = type(states[0]).concatenate(states)
    stack = torch.cat([group.state.stack for group in groups], dim=1)
    execution = _CompactCoreExecution(groups, positions, tau, stack, groups[0].state.num_blocks)
    _run_compact_core_layers(adapter.model, step, positions, execution)
    blocks = execution.num_blocks

    for group in groups:
        state = group.state
        state.stack = stack[:, group.rows]
        state.num_blocks = blocks
        state.bank = None
        if not group.final:
            adapter._prepare_next_core_state(state)
        state.store_rows(group.spans, step.states_by_request, copy=False)
    return stack[blocks]
