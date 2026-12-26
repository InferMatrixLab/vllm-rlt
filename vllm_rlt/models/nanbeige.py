# SPDX-License-Identifier: Apache-2.0
"""Nanbeige fixed-loop recurrent execution on vLLM's dense model components.

Nanbeige runs a fixed number of recurrent passes over one physical stack of
decoder layers. The checkpoint keeps a single set of projections per layer
that every pass shares, while each pass maintains its own KV history: pass 0
uses the layer's primary attention and deeper passes use the per-depth
``pass_caches`` attention modules, so vLLM's name-keyed KV binding gives each
depth a distinct cache group. The final norm runs at the end of every pass
unless the checkpoint sets ``skip_loop_final_norm``.

Uniform decode CORE passes replay through the loop CUDA graph manager: the
model registers one capture per (op, depth) for every decode shape, stages
the pass's hidden states into the graph inputs, and clones the carry rows out
of the graph-owned output buffer. Mixed prefill/decode and mixed-depth steps
keep the eager path, as does prefill (piecewise staging declines).
"""

import atexit
import os
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.loop_execution import loop_execution


def _install_vllm_c_ir_ops() -> None:
    """Prefer vLLM's single-kernel CUDA impls for RMSNorm / RoPE IR ops.

    The IR op registry dispatches these ops by a priority list whose platform
    default is ``['native']``: eager PyTorch, which lowers every norm to a
    reduce + elementwise chain and every rope to an elementwise + cat storm
    (measured ~1.9 ms/token at batch 1 on W1a). Re-pointing the priority at
    the ``vllm_c`` providers swaps in the classic fused C++ kernels with no
    change to the layer code. Runs at model import time, i.e. after the
    worker has installed the platform defaults, so it wins.
    """
    if os.environ.get("VLLM_RLT_VLLM_C_OPS", "1") != "1":
        return
    try:
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()
        from vllm.ir.op import IrOp

        for name in (
            "rms_norm",
            "fused_add_rms_norm",
            "rotary_embedding",
            "rotary_embedding_query_only",
        ):
            try:
                IrOp.registry[name].set_default(["vllm_c", "native"])
            except KeyError:
                pass
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"[nanbeige] vllm_c IR op install failed: {exc!r}", file=sys.stderr)


_install_vllm_c_ir_ops()

if TYPE_CHECKING:
    from vllm_rlt.worker.cuda_graph import CoreGraphCapture


def _mask_slot_mapping(slot_mapping, active):
    """Share masked tensors across layer names attached to the same KV group."""
    by_tensor = {}
    result = {}
    for name, slots in slot_mapping.items():
        if id(slots) not in by_tensor:
            by_tensor[id(slots)] = slots.masked_fill(~active, -1)
        result[name] = by_tensor[id(slots)]
    return result


# Path counters for the loop execution experiment (env-gated, off by default):
# single  = one span per step (per-request fallback of _build_execution_groups)
# uniform = one batched forward, all spans at the same depth
# mixed   = one batched forward, spans at several depths (masked attention)
_STEP_STATS = {
    "single": 0,
    "uniform": 0,
    "mixed": 0,
    "fused": 0,
    "fused_mixed": 0,
    "spans_single": 0,
    "spans_uniform": 0,
    "spans_mixed": 0,
    "spans_fused": 0,
    "spans_fused_mixed": 0,
    "mixed_depth_runs": 0,
    "tokens": 0,
}


# CUDA-event level tracing (env-gated): one line per engine step with the
# host wall clock at entry, host time spent in forward (launch), and the GPU
# time the step's kernels occupied on the stream.
_GPUTRACE = os.environ.get("VLLM_RLT_GPUTRACE", "") == "1"
# torch.profiler capture of the engine warmup/graph-capture phase: the eager
# warmup executions run exactly the kernels the loop graphs later replay, so
# one chrome trace of the first N forward calls gives the per-kernel
# breakdown of decode GPU time.
_PROF_PATH = os.environ.get("VLLM_RLT_NANPROF", "")
_PROF_SKIP = int(os.environ.get("VLLM_RLT_NANPROF_SKIP", "4"))
_PROF_LIMIT = int(os.environ.get("VLLM_RLT_NANPROF_LIMIT", "70"))
_PROF_STATE = {"count": 0, "ctx": None}


def _prof_stop() -> None:
    ctx = _PROF_STATE["ctx"]
    _PROF_STATE["ctx"] = None
    if ctx is None:
        return
    try:
        ctx.stop()
        ctx.export_chrome_trace(_PROF_PATH)
        print(f"[nanbeige-prof] trace -> {_PROF_PATH}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[nanbeige-prof] stop failed: {exc!r}", file=sys.stderr, flush=True)


# Inductor-compile each CORE pass so replayed graphs run fused kernels
# (the same fusion the stock vLLM compiled path gets) instead of the
# eager kernel floor.
_ENABLE_COMPILE = os.environ.get("VLLM_RLT_NANBEIGE_COMPILE", "1") == "1"
# Lower vLLM IR ops through their native torch implementation before tracing
# the standalone pass compile. vLLM's own compile path runs VllmIRLoweringPass
# to inline RMSNorm/RoPE before Inductor; a bare torch.compile here would leave
# them as opaque vllm_ir custom ops, forfeiting residual-add+RMSNorm and RoPE
# fusion (and adding a Python custom-op call per norm/rope).
_COMPILE_LOWER_IR = os.environ.get("VLLM_RLT_NANBEIGE_COMPILE_LOWER", "1") == "1"
_IR_NATIVE_OP_NAMES = (
    "rms_norm",
    "fused_add_rms_norm",
    "rotary_embedding",
    "rotary_embedding_query_only",
)
_PREFILL_GRAPHS = os.environ.get("VLLM_RLT_NANBEIGE_PREFILL_GRAPHS", "") == "1"
_LAYERTRACE_ON = os.environ.get("VLLM_RLT_LAYERTRACE") == "1"
_TRACE_BUF = []
_LAYERTRACE = []


def _dump_layertrace():
    if not _LAYERTRACE:
        return

    torch.cuda.synchronize()

    with open("/tmp/nb_layertrace.log", "a") as f:
        for li, depth, rows, e0, e1, e2, e3 in _LAYERTRACE:
            f.write(
                f"layer={li} depth={depth} rows={rows}"
                f" qkv_ms={e0.elapsed_time(e1):.3f} attn_ms={e1.elapsed_time(e2):.3f}"
                f" mlp_ms={e2.elapsed_time(e3):.3f}\n"
            )

    _LAYERTRACE.clear()


def _dump_trace():
    if not _TRACE_BUF:
        return
    torch.cuda.synchronize()
    with open("/tmp/nb_gputrace.log", "a") as f:
        for t0, tag, rows, host_ms, e0, e1 in _TRACE_BUF:
            gpu_ms = e0.elapsed_time(e1)
            f.write(f"{t0:.6f} {tag} rows={rows} host_ms={host_ms:.3f} gpu_ms={gpu_ms:.3f}\n")
    _TRACE_BUF.clear()


def _record_step(path, spans, num_tokens, depth_runs=0):
    if os.environ.get("VLLM_RLT_NANBEIGE_STATS") != "1":
        return
    _STEP_STATS[path] += 1
    _STEP_STATS[f"spans_{path}"] += len(spans)
    _STEP_STATS["mixed_depth_runs"] += depth_runs
    _STEP_STATS["tokens"] += num_tokens

    if os.environ.get("VLLM_RLT_STEPTRACE") == "1":
        prefill_tok = sum(s.token_count for s in spans if s.prefill)
        depths = defaultdict(int)
        for s in spans:
            depths[s.depth] += s.token_count
        print(
            f"[steptrace] t={time.monotonic():.3f} {path} spans={len(spans)} tok={num_tokens}"
            f" prefill_tok={prefill_tok} depths={dict(depths)}",
            file=sys.stderr,
            flush=True,
        )
    total = sum(
        value
        for key, value in _STEP_STATS.items()
        if not key.startswith(("spans_", "tokens", "mixed_depth_runs"))
    )
    if total and total % 500 == 0:
        print(f"[nanbeige-stats] {dict(_STEP_STATS)}", file=sys.stderr, flush=True)


def _dump_step_stats():
    if os.environ.get("VLLM_RLT_NANBEIGE_STATS") != "1" or not _STEP_STATS:
        return
    print(f"[nanbeige-stats-final] {dict(_STEP_STATS)}", file=sys.stderr, flush=True)


class _NanbeigeDecoderLayer(LlamaDecoderLayer):
    """One physical Nanbeige layer; weights are shared across loop passes."""

    def __init__(self, vllm_config, prefix):
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        owner = self.self_attn.attn
        self.pass_caches = nn.ModuleList(
            Attention(
                owner.num_heads,
                owner.head_size,
                self.self_attn.scaling,
                num_kv_heads=owner.num_kv_heads,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=owner.sliding_window,
                attn_backend=owner.get_attn_backend(),
                prefix=f"{owner.layer_name}.pass{depth}",
            )
            for depth in range(1, max(config.num_loops, 1))
        )

    def _project_qkv(self, positions, hidden_states):
        attention = self.self_attn
        normalized = self.input_layernorm(hidden_states)
        qkv, _ = attention.qkv_proj(normalized)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        return query, key, value

    def _apply_attention_output_and_mlp(self, hidden_states, attention_output):
        projected, _ = self.self_attn.o_proj(attention_output)
        hidden_states = hidden_states + projected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)

    def _get_attention_for_depth(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden_states, depth):
        if _LAYERTRACE_ON:
            _lt = _LAYERTRACE
            _e0 = torch.cuda.Event(enable_timing=True)
            _e0.record()
            query, key, value = self._project_qkv(positions, hidden_states)
            _e1 = torch.cuda.Event(enable_timing=True)
            _e1.record()
            attention_output = self._get_attention_for_depth(depth)(query, key, value)
            _e2 = torch.cuda.Event(enable_timing=True)
            _e2.record()
            out = self._apply_attention_output_and_mlp(hidden_states, attention_output)
            _e3 = torch.cuda.Event(enable_timing=True)
            _e3.record()
            _lt.append((self.layer_idx_fallback(), depth, positions.numel(), _e0, _e1, _e2, _e3))
            return out
        query, key, value = self._project_qkv(positions, hidden_states)
        attention_output = self._get_attention_for_depth(depth)(query, key, value)
        return self._apply_attention_output_and_mlp(hidden_states, attention_output)

    def forward_residual(self, positions, hidden_states, depth, residual=None):
        """Residual-carrying layer call matching vLLM's fused-add RMSNorm path.

        Keeping the unadded residual separate lets RMSNorm fold the residual
        add into its norm kernel (``fused_add_rms_norm`` lowered by Inductor)
        and leaves pure ``mm`` projections instead of ``addmm`` with beta=1,
        matching the stock compiled transformer backend's kernel schedule.
        """
        if residual is None:
            residual = hidden_states
            normalized = self.input_layernorm(hidden_states)
        else:
            normalized, residual = self.input_layernorm(hidden_states, residual)
        attention = self.self_attn
        qkv, _ = attention.qkv_proj(normalized)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        attention_output = self._get_attention_for_depth(depth)(query, key, value)
        projected, _ = attention.o_proj(attention_output)
        hidden_states, residual = self.post_attention_layernorm(projected, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def layer_idx_fallback(self):
        try:
            return self.self_attn.attn.layer_idx
        except Exception:
            return -1

    def forward_mixed(self, positions, hidden_states, groups):
        query, key, value = self._project_qkv(positions, hidden_states)
        attention = torch.empty_like(query)
        context = get_forward_context()
        original = context.slot_mapping
        try:
            for depth, rows, slots in groups:
                context.slot_mapping = slots
                output = self._get_attention_for_depth(depth)(query, key, value)
                attention.index_copy_(0, rows, output.index_select(0, rows))
        finally:
            context.slot_mapping = original
        return self._apply_attention_output_and_mlp(hidden_states, attention)


@dataclass(slots=True)
class _NanbeigeState:
    hidden_states: torch.Tensor


class _EagerGraphMetadata:
    """Decline piecewise staging so loop-graph runs keep the eager path."""

    def stage(self, metadata):
        return None


class _LiveGraphMetadata:
    """Piecewise staging that keeps every attention read live.

    Nanbeige's CORE passes route attention through the stock backend's
    break point (unified_attention_with_output), so captured segments only
    hold row-wise projection/MLP kernels reading staged model inputs. The
    eager breaks read the live forward-context metadata, so replay swaps
    in the live dictionary unchanged.
    """

    def stage(self, metadata):
        return metadata


class _NanbeigeGraphCapture:
    """Model-owned inputs and capabilities for one loop graph capture.

    Nanbeige's CORE passes read only the runner's persistent input buffers
    (query starts, sequence lengths, block tables, slot mappings) through the
    stock attention backends, so the manager's default FULL-metadata staging
    covers every buffer a captured kernel reads. Prefill stays eager: the
    piecewise stager declines and no packed prefill core graph exists.
    """

    supports_piecewise = True
    full_packed_decode = None

    def __init__(self, runner, model):
        self.runner = runner
        self.model = model

    def persistent_metadata_storage(self) -> set:
        return set()

    @staticmethod
    def piecewise_metadata(metadata, max_reqs, persistent_storage) -> _EagerGraphMetadata:
        if _PREFILL_GRAPHS:
            return _LiveGraphMetadata()
        return _EagerGraphMetadata()

    def core_graph(self, tokens: int) -> "CoreGraphCapture | None":
        return None

    def supports_verify(self, requests: int, query_len: int) -> bool:
        return False


class LoopNanbeigeModelState(DefaultModelState):
    """Prepare Nanbeige loop inputs and supply the loop graph capture."""

    def create_loop_graph_capture(self, runner, *, has_prefill_shapes: bool):
        return _NanbeigeGraphCapture(runner, self.model.model)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        step = loop_execution.get()
        if step is not None and step.cudagraph_mode_override is not None:
            # The loop graph replay chose the padding for this op; the
            # metadata must follow it even when the descriptor says otherwise.
            cudagraph_mode = step.cudagraph_mode_override
        return super().prepare_attn(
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


class LoopNanbeigeForCausalLM(LlamaForCausalLM):
    """Fixed-loop Nanbeige matching the vllm-rlt execution contract."""

    rlt_loop_ops = True
    rlt_core_samples = True
    # The runner may keep mixed-depth core-sample spans in one execution
    # group; the model slices rows per depth inside a single forward.
    rlt_mixed_core_samples = False
    # Inkling-style core variant partitioning: lets the runner merge spans of
    # different depths into one dispatch (compact_core / merge_core) so the
    # mixed-depth row-slicing forward handles pipelined prefill chunks and
    # desynchronized decode rows without paying one dispatch per depth.
    rlt_partition_core_variants = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_NanbeigeDecoderLayer)
        self.num_loops = max(getattr(vllm_config.model_config.hf_config, "num_loops", 1), 1)
        self._pass_fns: dict[int, object] = {}
        self.skip_loop_final_norm = bool(
            getattr(vllm_config.model_config.hf_config, "skip_loop_final_norm", False)
        )
        # CODA layout (Inkling-style): the last CORE pass stashes its hidden
        # rows and a dedicated CODA span feeds them to the logits processor.
        # Sampling then leaves the CORE passes (rlt_core_samples=False), which
        # is what lets LoopAsyncScheduler look ahead and pipeline the next
        # CORE while the current token's CODA is still in flight.
        self._coda_enabled = os.environ.get("VLLM_RLT_NANBEIGE_CODA", "0") == "1"
        if self._coda_enabled:
            self.rlt_core_samples = False

    @staticmethod
    def get_model_state_cls() -> type[LoopNanbeigeModelState]:
        return LoopNanbeigeModelState

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if _PROF_PATH:
            n = _PROF_STATE["count"] + 1
            _PROF_STATE["count"] = n
            if (n % 10 == 0) and _PROF_STATE["ctx"] is None and os.path.exists("/tmp/nbprof_start"):
                try:
                    from torch.profiler import ProfilerActivity, profile

                    _PROF_STATE["ctx"] = profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                    )
                    _PROF_STATE["start_n"] = n
                    _PROF_STATE["ctx"].start()
                    print(f"[nanbeige-prof] started at forward #{n}", file=sys.stderr, flush=True)
                except Exception as exc:
                    print(f"[nanbeige-prof] start failed: {exc!r}", file=sys.stderr, flush=True)
                    _PROF_STATE["ctx"] = None
            try:
                return self._forward_gate(input_ids, positions, intermediate_tensors, inputs_embeds)
            finally:
                if (
                    _PROF_STATE["ctx"] is not None
                    and (n - _PROF_STATE.get("start_n", n)) >= _PROF_LIMIT
                ):
                    _prof_stop()
        return self._forward_gate(input_ids, positions, intermediate_tensors, inputs_embeds)

    def _forward_gate(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if os.environ.get("VLLM_RLT_STEPTIME") == "1" and step is not None:
            t0 = time.monotonic()
            try:
                return self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds)
            finally:
                print(
                    f"[steptime] t_in={t0:.6f} fwd_ms={(time.monotonic() - t0) * 1e3:.3f}"
                    f" tok={positions.numel()}",
                    file=sys.stderr,
                    flush=True,
                )
        if step is None or not _GPUTRACE:
            return self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds)
        depths = sorted({s.depth for s in step.ordered_spans})
        prefill = any(s.prefill for s in step.ordered_spans)
        tag = f"{step.op.value}:d{'/'.join(map(str, depths))}{'P' if prefill else ''}"
        rows = positions.numel()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        out = self._forward_impl(input_ids, positions, intermediate_tensors, inputs_embeds)
        e1.record()
        _TRACE_BUF.append((t0, tag, rows, (time.perf_counter() - t0) * 1e3, e0, e1))
        if len(_TRACE_BUF) >= 200:
            _dump_trace()
        return out

    def _forward_impl(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            # Plain engine path (warmup, profiling, or a stock scheduler): run
            # every pass for the whole batch, exactly like the checkpoint.
            hidden_states = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.num_loops):
                hidden_states = self._run_pass(positions, hidden_states, depth)
            return hidden_states

        if step.op is LoopOp.CODA:
            return self._forward_coda(step, input_ids, positions)

        if step.op is not LoopOp.CORE and step.cudagraph_manager is not None:
            # Nanbeige keeps every layer inside the CORE passes, so the layout
            # has no prelude; a CODA stage is optional (VLLM_RLT_NANBEIGE_CODA)
            # and handled above. Only the graph warmup drives PRELUDE ops:
            # register a trivial capture per op so the manager accepts the
            # whole decode shape (it counts num_loops + 2 graphs per size).
            return self._warmup_noop(step, positions)

        if len(step.ordered_spans) > 1:
            return self._forward_batch(step, input_ids, positions)

        (span,) = step.ordered_spans
        if self._is_fused_span(span):
            # One terminal dispatch chains every loop pass for these rows.
            _record_step("fused", step.ordered_spans, positions.numel())
            states = step.states_by_request.setdefault(span.request_id, {})
            state = states.pop(span.token_start, None)
            if state is None:
                embedded = self.model.embed_input_ids(input_ids)
                hidden_states = embedded[: span.token_count]
            else:
                hidden_states = state.hidden_states
            hidden_states = self._pad_hidden(hidden_states, positions.numel())
            for depth in range(self.num_loops):
                hidden_states = self._run_core(step, positions, hidden_states, depth)
            if self._coda_enabled and not span.sample:
                states[span.token_start] = _NanbeigeState(hidden_states[: span.token_count].clone())
            return hidden_states
        _record_step("single", step.ordered_spans, positions.numel())
        states = step.states_by_request.setdefault(span.request_id, {})
        state = states.pop(span.token_start, None)
        if state is None:
            embedded = self.model.embed_input_ids(input_ids)
            hidden_states = embedded[: span.token_count]
        else:
            hidden_states = state.hidden_states
        hidden_states = self._pad_hidden(hidden_states, positions.numel())
        hidden_states = self._run_core(step, positions, hidden_states, span.depth)
        if not span.last_core or self._coda_enabled:
            # Hand the pass output to the next depth of the same request, or
            # (CODA layout) to the terminal CODA span. The clone is required
            # under graph replay: the output lives in a graph-owned buffer
            # that the next replay of this shape rewrites.
            states[span.token_start] = _NanbeigeState(hidden_states[: span.token_count].clone())
        return hidden_states

    def _forward_coda(self, step, input_ids, positions):
        """Terminal CODA span: hand the stashed last-core hidden rows on.

        CODA runs no layers — the final norm already ended each CORE pass —
        so the span is a pure data handoff to the logits processor, which
        vLLM core follows with lm_head and sampling. The graph is a
        passthrough copy; during capture warmup the stash is empty and the
        rows fall back to the (dummy) embeddings, exactly like CORE warmup.
        """
        spans = step.ordered_spans
        embedded = None
        missed = False
        if (
            _PREFILL_GRAPHS
            and step.cudagraph_manager is not None
            and step.cudagraph_manager.warming_up
        ):
            # Warmup must capture the passthrough graph so the manager
            # counts the shape as fully captured (runtime stash hits skip
            # the graph entirely).
            missed = True
        if len(spans) > 1:
            rows = []
            start = 0
            for span in spans:
                stash = step.states_by_request.setdefault(span.request_id, {})
                state = stash.pop(span.token_start, None)
                if state is None:
                    missed = True
                    if embedded is None:
                        embedded = self.model.embed_input_ids(input_ids)
                    rows.append(embedded[start : start + span.token_count])
                else:
                    rows.append(state.hidden_states)
                start += span.token_count
            hidden_states = rows[0] if len(rows) == 1 else torch.cat(rows)
        else:
            (span,) = spans
            stash = step.states_by_request.setdefault(span.request_id, {})
            state = stash.pop(span.token_start, None)
            if state is None:
                missed = True
                embedded = self.model.embed_input_ids(input_ids)
                hidden_states = embedded[: span.token_count]
            else:
                hidden_states = state.hidden_states
        hidden_states = self._pad_hidden(hidden_states, positions.numel())
        graphs = step.cudagraph_manager
        if graphs is None or not missed:
            # Runtime: the stash hit, so the rows are the last CORE output.
            # CODA adds no math — return the stashed tensor itself and let
            # vLLM core's logits processor read it directly.
            return hidden_states
        mode = graphs.mode_for(step)

        def passthrough(hidden, _unused_a, _unused_b, _unused_positions):
            return hidden

        output, _ = graphs.run(
            (LoopOp.CODA,),
            step,
            passthrough,
            hidden_states,
            None,
            None,
            positions,
            mode=mode,
            stack_input_blocks=hidden_states.shape[0],
            stack_output_blocks=0,
            positions_index=3,
        )
        return output

    def _is_fused_span(self, span) -> bool:
        """A terminal depth-0 span: the scheduler fused the whole fixed loop."""
        return (
            self.num_loops > 1
            and span.last_core
            and span.depth == 0
            and (not span.prefill or os.environ.get("VLLM_RLT_FUSED_PREFILL", "") == "1")
        )

    def _warmup_noop(self, step, positions):
        graphs = step.cudagraph_manager
        mode = graphs.mode_for(step)

        def noop(hidden, _unused_a, _unused_b, positions):
            return hidden

        # The graph needs at least one tensor input; the dummy hidden state
        # is never read, so its dtype does not matter.
        output, _ = graphs.run(
            (step.op,),
            step,
            noop,
            positions.new_zeros((positions.numel(), 1)),
            None,
            None,
            positions,
            mode=mode,
            stack_input_blocks=positions.numel(),
            stack_output_blocks=0,
            positions_index=3,
        )
        return output

    def _pad_hidden(self, hidden_states, width):
        """Extend the gathered rows to the padded width graph replay uses."""
        if hidden_states.shape[0] == width:
            return hidden_states
        padded = hidden_states.new_zeros((width, *hidden_states.shape[1:]))
        padded[: hidden_states.shape[0]] = hidden_states
        return padded

    def _run_core(self, step, positions, hidden_states, depth):
        """Route one uniform CORE pass through capture or replay when able."""
        graphs = step.cudagraph_manager
        if graphs is None:
            return self._run_pass(positions, hidden_states, depth)
        mode = graphs.mode_for(step)
        uniform_decode = step.is_uniform_decode
        if uniform_decode is None:
            uniform_decode = all(
                not span.prefill and span.token_count == 1 for span in step.ordered_spans
            )
        if mode is not CUDAGraphMode.FULL or not uniform_decode:
            if not (_PREFILL_GRAPHS and mode is CUDAGraphMode.PIECEWISE):
                # Only one-token decode rows replay: a plain FULL mode also
                # reports mixed_mode() == FULL, so prefill chunks must be gated
                # by the spans themselves or they would replay decode graphs.
                # FULL_AND_PIECEWISE keeps decode graphs FULL, so PIECEWISE
                # steps can only dispatch to prefill capture sizes.
                return self._run_pass(positions, hidden_states, depth)

        def compute(hidden, _unused_a, _unused_b, positions):
            return self._run_pass(positions, hidden, depth)

        output, _ = graphs.run(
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
        return output

    def _forward_batch(self, step, input_ids, positions):
        embedded = None
        states, ranges, by_depth = [], [], defaultdict(list)
        start = 0
        for span in step.ordered_spans:
            end = start + span.token_count
            stash = step.states_by_request.setdefault(span.request_id, {})
            state = stash.pop(span.token_start, None)
            if state is None:
                if embedded is None:
                    embedded = self.model.embed_input_ids(input_ids)
                state = _NanbeigeState(embedded[start:end])
            states.append(state)
            ranges.append((start, end))
            by_depth[span.depth].append((start, end))
            start = end

        hidden_states = torch.cat([state.hidden_states for state in states])
        hidden_states = self._pad_hidden(hidden_states, positions.numel())
        any_fused = any(self._is_fused_span(span) for span in step.ordered_spans)
        if any_fused:
            if all(self._is_fused_span(span) for span in step.ordered_spans):
                _record_step("fused", step.ordered_spans, positions.numel())
                for depth in range(self.num_loops):
                    hidden_states = self._run_core(step, positions, hidden_states, depth)
            else:
                # Fused decode rows share the dispatch with prefill spans.
                return self._forward_mixed_fused(step, positions, hidden_states, states, ranges)
        elif len(by_depth) == 1 and start == positions.numel():
            # The original slot mapping already covers every row of a uniform
            # batch (padding rows included). Avoid the per-layer attention
            # gather/scatter that mixed depths need. An incomplete batch —
            # covered rows below the padded row count — still needs the masked
            # path so padding rows stay out of the KV slots.
            _record_step("uniform", step.ordered_spans, positions.numel())
            hidden_states = self._run_core(step, positions, hidden_states, next(iter(by_depth)))
        else:
            _record_step("mixed", step.ordered_spans, positions.numel(), len(by_depth))
            hidden_states = self._run_mixed_pass(positions, hidden_states, by_depth)

        # One clone backs every continuing span: replay outputs live in
        # graph-owned buffers that the next replay of the same shape rewrites.
        snapshot = None
        if any(not span.last_core or self._coda_enabled for span in step.ordered_spans):
            snapshot = hidden_states[:start].clone()
        for span, (row_start, row_end) in zip(step.ordered_spans, ranges, strict=True):
            if not span.last_core or self._coda_enabled:
                step.states_by_request[span.request_id][span.token_start] = _NanbeigeState(
                    snapshot[row_start:row_end]
                )
        return hidden_states

    def _run_mixed_pass(self, positions, hidden_states, by_depth):
        slots = get_forward_context().slot_mapping
        assert isinstance(slots, dict)
        size = positions.numel()

        def build_slots(row_ranges):
            # Row ids are contiguous ranges; build them on the device so no
            # host-to-device copy (which synchronizes the stream) is needed.
            if len(row_ranges) == 1:
                rows = torch.arange(row_ranges[0][0], row_ranges[0][1], device=positions.device)
            else:
                rows = torch.cat(
                    [torch.arange(s, e, device=positions.device) for s, e in row_ranges]
                )
            active = torch.zeros(size, dtype=torch.bool, device=positions.device)
            active.index_fill_(0, rows, True)
            return rows, _mask_slot_mapping(slots, active)

        groups = [(depth, *build_slots(rows)) for depth, rows in by_depth.items()]
        for layer in self.model.layers:
            hidden_states = layer.forward_mixed(positions, hidden_states, groups)
        return self._finish_pass(hidden_states)

    def _forward_mixed_fused(self, step, positions, hidden_states, states, ranges):
        """Fused decode rows sharing a dispatch with prefill spans.

        Each pass runs one layer loop masked to the rows executing that
        depth: fused decode rows run every depth in sequence, prefill rows
        run only their span's depth from the stashed input. Rows outside the
        current depth keep their previous hidden values (restored from the
        span inputs) so a masked-out pass never feeds them forward.
        """
        _record_step("fused_mixed", step.ordered_spans, positions.numel())
        spans = step.ordered_spans
        for depth in range(self.num_loops):
            live = [
                index
                for index, (span, _rng) in enumerate(zip(spans, ranges, strict=True))
                if self._is_fused_span(span) or span.depth == depth
            ]
            for index, (span, (row_start, row_end)) in enumerate(zip(spans, ranges, strict=True)):
                if index not in live:
                    hidden_states[row_start:row_end] = states[index].hidden_states
            by_depth = {depth: [ranges[index] for index in live]}
            hidden_states = self._run_mixed_pass(positions, hidden_states, by_depth)
            for index in live:
                span, (row_start, row_end) = spans[index], ranges[index]
                if span.depth == depth and (not span.last_core or self._coda_enabled):
                    step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                        _NanbeigeState(hidden_states[row_start:row_end].clone())
                    )
        if self._coda_enabled:
            for span, (row_start, row_end) in zip(spans, ranges, strict=True):
                if self._is_fused_span(span):
                    step.states_by_request.setdefault(span.request_id, {})[span.token_start] = (
                        _NanbeigeState(hidden_states[row_start:row_end].clone())
                    )
        return hidden_states

    def _run_pass(self, positions, hidden_states, depth):
        fn = self._get_pass_fn(depth)
        if fn is None:
            return self._run_pass_eager(positions, hidden_states, depth)
        try:
            return fn(positions, hidden_states)
        except Exception as exc:  # dynamo/inductor failure: fall back once
            print(f"[nanbeige-compile] depth {depth} failed: {exc!r}", file=sys.stderr, flush=True)
            self._pass_fns[depth] = None
            return self._run_pass_eager(positions, hidden_states, depth)

    def _run_pass_eager(self, positions, hidden_states, depth):
        if all(isinstance(layer, _NanbeigeDecoderLayer) for layer in self.model.layers):
            hidden = hidden_states
            residual = None
            for layer in self.model.layers:
                hidden, residual = layer.forward_residual(positions, hidden, depth, residual)
            if self.skip_loop_final_norm:
                return hidden + residual
            output, _ = self.model.norm(hidden, residual)
            return output
        for layer in self.model.layers:
            hidden_states = layer(positions, hidden_states, depth)
        return self._finish_pass(hidden_states)

    def _get_pass_fn(self, depth):
        """One inductor-compiled callable per loop depth, built lazily.

        The rows dimension stays dynamic so a single artifact serves every
        padded decode size; the graph manager's capture then freezes the
        kernels it launched into the per-shape CUDA graph.
        """
        if depth not in self._pass_fns:
            if not _ENABLE_COMPILE:
                self._pass_fns[depth] = None
            else:

                def compiled_pass(positions, hidden_states):
                    hidden = hidden_states
                    residual = None
                    for layer in self.model.layers:
                        hidden, residual = layer.forward_residual(
                            positions, hidden, depth, residual
                        )
                    if self.skip_loop_final_norm:
                        return hidden + residual
                    output, _ = self.model.norm(hidden, residual)
                    return output

                compiled = torch.compile(compiled_pass, dynamic=True)
                if not _COMPILE_LOWER_IR:
                    self._pass_fns[depth] = compiled
                else:
                    from vllm.ir import enable_torch_wrap
                    from vllm.ir.op import IrOp

                    native_ops = tuple(
                        op
                        for name in _IR_NATIVE_OP_NAMES
                        if (op := IrOp.registry.get(name)) is not None
                    )

                    def lower_and_run(positions, hidden_states):
                        with ExitStack() as stack:
                            stack.enter_context(enable_torch_wrap(False))
                            for op in native_ops:
                                stack.enter_context(op.set_priority(["native"]))
                            return compiled(positions, hidden_states)

                    self._pass_fns[depth] = lower_and_run
        return self._pass_fns[depth]

    def _finish_pass(self, hidden_states):
        return hidden_states if self.skip_loop_final_norm else self.model.norm(hidden_states)


atexit.register(_dump_trace)
atexit.register(_dump_layertrace)
atexit.register(_dump_step_stats)
