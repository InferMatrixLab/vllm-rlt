"""Execute loop steps through the existing MRv2 worker and input builders."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from functools import wraps
from itertools import chain
from threading import RLock
from typing import Any, ParamSpec, TypeAlias, cast

import torch
from vllm import envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsLists, ModelRunnerOutput
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu import model_runner as mrv2
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool, set_default_max_concurrency
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.workspace import lock_workspace

from vllm_rlt.config import (
    LoopRuntimeConfig,
    supports_block_speculation,
    supports_packed_cross_depth_decode,
    supports_prefill_wavefront,
)
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.parallel import validate_parallel_config
from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
from vllm_rlt.worker.input_batch import LoopInputBuilder
from vllm_rlt.worker.kv_transfer import TransferOnlyKVConnector
from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore, loop_execution
from vllm_rlt.worker.parallel_graph import (
    LoopDPCudaGraphProxy,
    check_graph_fallback,
    coordinate_dp_graphs,
    coordinate_tp_graphs,
)
from vllm_rlt.worker.speculative import (
    mask_draft_samples,
    profile_block_verification,
    store_block_drafts,
    store_mixed_block_drafts,
    verify_speculative_block,
)

logger = init_logger("vllm.rlt.loop_model_runner")


ExecutionGroupKey: TypeAlias = tuple[int, bool, bool] | int | str
ForwardResult: TypeAlias = ModelRunnerOutput | IntermediateTensors | None


_InitParams = ParamSpec("_InitParams")
_runner_uva_capacity: ContextVar[int | None] = ContextVar("rlt_runner_uva_capacity", default=None)
_uva_default_lock = RLock()


def _uva_constructor(init: Callable[_InitParams, None]) -> Callable[_InitParams, None]:
    @wraps(init)
    def allocate(*args: _InitParams.args, **kwargs: _InitParams.kwargs) -> None:
        with _uva_default_lock:
            capacity = _runner_uva_capacity.get()
            previous = buffer_utils._DEFAULT_MAX_CONCURRENCY
            if capacity is None or capacity == previous:
                return init(*args, **kwargs)
            set_default_max_concurrency(capacity)
            try:
                return init(*args, **kwargs)
            finally:
                set_default_max_concurrency(previous)

    return allocate


def _set_native_uva_default(n: int) -> None:
    with _uva_default_lock:
        set_default_max_concurrency(n)


def _set_batch_uva_default(n: int) -> None:
    if _runner_uva_capacity.get() is None:
        _set_native_uva_default(n)


# These are the pin's two default readers and its only runner-side setter.
# Scope the override to allocation so runners can interleave model/KV setup.
UvaBufferPool.__init__ = _uva_constructor(UvaBufferPool.__init__)  # type: ignore[method-assign]
buffer_utils.StagedWriteTensor.__init__ = _uva_constructor(  # type: ignore[method-assign]
    buffer_utils.StagedWriteTensor.__init__
)
buffer_utils.set_default_max_concurrency = _set_native_uva_default
mrv2.set_default_max_concurrency = _set_batch_uva_default


@contextmanager
def _loop_uva_defaults(capacity: int) -> Iterator[None]:
    token = _runner_uva_capacity.set(capacity)
    try:
        yield
    finally:
        _runner_uva_capacity.reset(token)


def create_loop_model_runner(
    worker: Any, runner_cls: type[LoopModelRunner], *, allow_dp: bool = False
) -> LoopModelRunner:
    """Create a loop model runner with native worker-level graphs disabled."""
    parallel = worker.parallel_config
    layout = LoopLayout.from_model_config(worker.vllm_config.model_config)
    validate_parallel_config(parallel, layout)
    if parallel.data_parallel_size > 1 and not allow_dp:
        raise ValueError(
            f"{runner_cls.__name__} does not support "
            f"data_parallel_size={parallel.data_parallel_size} (requires 1)"
        )

    # UniProc shares the engine config with its worker. Keep the selected
    # loop graph mode available to the scheduler when disabling native graphs.
    worker_config = copy(worker.vllm_config)
    graph_config = copy(worker_config.compilation_config)
    graph_mode = graph_config.cudagraph_mode
    graph_config.cudagraph_mode = CUDAGraphMode.NONE
    worker_config.compilation_config = graph_config
    worker.vllm_config = worker_config
    worker.compilation_config = graph_config
    with set_current_vllm_config(worker_config):
        return runner_cls(worker_config, worker.device, graph_mode)


class LoopModelRunner(GPUModelRunner):
    """Coordinate loop operations and submit their physical MRv2 forwards."""

    _piggyback_draft_coda: bool = False
    _cross_depth_decode: bool = True
    _packed_cross_depth_decode: bool = True

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, graph_mode: CUDAGraphMode | None
    ) -> None:
        layout = LoopLayout.from_model_config(vllm_config.model_config)
        self._first_op = layout.first_op
        stages = int(layout.has_prelude) + layout.num_loops + int(layout.has_coda)
        self._uva_capacity = max(2, vllm_config.max_concurrent_batches) * stages
        with _loop_uva_defaults(self._uva_capacity):
            super().__init__(vllm_config, device)
        options = LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], vllm_config.additional_config)
        )
        self._loop_cudagraph_manager = self._make_loop_graph_manager(vllm_config, graph_mode)
        self._loop_states: LoopStateStore = {}
        self._draft_states: LoopStateStore = {}
        self._pending_loop_output: ModelRunnerOutput | AsyncModelRunnerOutput | None = None
        self._loop_input_builder = LoopInputBuilder(self_speculation=options.self_speculation)
        self._uva_pending_events: deque[Any] = deque()
        self._uva_current_event: Any | None = None
        self._uva_current_event_recorded = False
        self._early_uva_release = self._use_early_uva_release(vllm_config, options)
        self._coda_tail_moe = self._use_coda_tail_moe(vllm_config, options)
        self._trace_steps = options.trace_steps
        self._ouro_sparse = options.ouro_sparse_mode != "off"
        self._decode_pipeline = options.decode_pipeline
        self._piggyback_draft_coda = options.piggyback_draft_coda
        self._prefill_pipeline = supports_prefill_wavefront(vllm_config, options, layout)
        self._block_draft_slots = 0
        self._block_draft_logits: DraftLogitsCache | None = None
        if (
            (layout.has_coda or options.speculative_tokens > 1)
            and layout.self_speculation
            and supports_block_speculation(vllm_config, options)
        ):
            sched_config = vllm_config.scheduler_config
            token_limit = min(
                getattr(sched_config, "max_num_scheduled_tokens", None)
                or sched_config.max_num_batched_tokens,
                sched_config.max_num_batched_tokens,
            )
            draft_slots = min(
                options.speculative_tokens,
                self.max_model_len - 1,
                token_limit - 1,
            )
            if draft_slots > 0:
                self._block_draft_slots = draft_slots
                # Slots are overwritten in order on the model stream. Each live
                # slot belongs to one MRv2 request and one block at a time.
                self._block_draft_token_ids = torch.empty(
                    (self.max_num_reqs, draft_slots), dtype=torch.long, device=self.device
                )
        self._async_scheduling = bool(vllm_config.scheduler_config.async_scheduling)
        self._cross_depth_decode = options.cross_depth_decode
        self._packed_cross_depth_decode = (
            self._cross_depth_decode and supports_packed_cross_depth_decode(vllm_config)
        )
        prefill_lookahead = (
            layout.has_coda and options.async_prefill_lookahead and self._async_scheduling
        )
        if (
            self._prefill_pipeline
            or self._decode_pipeline
            or prefill_lookahead
            or self._block_draft_slots > 0
        ):
            # MRv2 already uses its own write pool when admitting requests.
            # These pools rotate at most once per physical forward, matching
            # the lifetime tracked by _submit_forward.
            self._loop_position_slots = UvaBufferPool(
                self.max_num_reqs, torch.int64, self._uva_capacity
            )
            self._loop_positions = UvaBufferPool(self.max_num_reqs, torch.int32, self._uva_capacity)

    def _use_coda_tail_moe(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        return (
            envs.VLLM_MOE_SKIP_PADDING
            and self.parallel_config.world_size == 1
            and vllm_config.kv_transfer_config is None
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and (not options.self_speculation or options.block_speculation)
            and not vllm_config.cache_config.enable_prefix_caching
            and not getattr(self.model_config, "enable_return_routed_experts", False)
            and not options.decode_pipeline
        )

    def _use_early_uva_release(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        parallel = self.parallel_config
        return (
            parallel.world_size == parallel.tensor_parallel_size
            and parallel.data_parallel_size == 1
            and vllm_config.kv_transfer_config is None
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and (not options.self_speculation or options.block_speculation)
        )

    def _make_device_event(self) -> Any:
        return torch.cuda.Event(blocking=True)

    def _empty_device_cache(self) -> None:
        torch.accelerator.empty_cache()

    def _free_device_memory(self) -> int:
        return int(torch.accelerator.get_memory_info()[0])

    def _make_loop_graph_manager(
        self, vllm_config: VllmConfig, graph_mode: CUDAGraphMode | None
    ) -> Any:
        if graph_mode in (None, CUDAGraphMode.NONE):
            return None
        return LoopCudaGraphManager(vllm_config, graph_mode)

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        with _loop_uva_defaults(self._uva_capacity):
            result = super().load_model(*args, **kwargs)
        validate = getattr(getattr(self, "model", None), "validate_rlt_runtime", None)
        if callable(validate):
            validate()
        return result

    def profile_run(self, randomize_inputs: bool = False) -> None:
        if (
            self._block_draft_logits is None
            and self._block_draft_slots
            and not self._piggyback_draft_coda
        ):
            # Account for the probability cache before vLLM sizes the KV cache.
            self._block_draft_logits = DraftLogitsCache(
                self.max_num_reqs,
                self._block_draft_slots,
                self.vocab_size,
                dtype=torch.float32,
                fill=float("-inf"),
                device=self.device,
            )
        super().profile_run(randomize_inputs=randomize_inputs)

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        super()._dummy_sampler_run(hidden_states)
        if not current_platform.is_cpu():
            profile_block_verification(self, hidden_states)

    def initialize_kv_cache(self, *args: Any, **kwargs: Any) -> None:
        if getattr(self, "_ouro_sparse", False):
            if self.vllm_config.cache_config.get_resolved_kv_cache_layout().name != "LBNHC":
                raise ValueError("sparse Ouro requires LBNHC KV layout")
            if getattr(self.model, "sparse_pool", None) is None:
                raise ValueError("sparse decode requires the Ouro model")
        with _loop_uva_defaults(self._uva_capacity):
            super().initialize_kv_cache(*args, **kwargs)
        self._packed_cross_depth_decode = (
            self._cross_depth_decode
            and supports_packed_cross_depth_decode(
                self.vllm_config, getattr(self, "kv_cache_config", None)
            )
        )
        if self.kv_connector is not NO_OP_KV_CONNECTOR:
            scheduler = self.vllm_config.scheduler_config.get_scheduler_cls()
            if getattr(scheduler, "isolated_kv_transfer", False):
                validate = getattr(self.model_state, "validate_kv_transfer", None)
                if validate is None:
                    raise ValueError("this model adapter does not support isolated KV transfer")
                validate(self)
                self.kv_connector = TransferOnlyKVConnector(self.kv_connector)

    def _needs_loop_graph_capture(self) -> bool:
        graphs = self._loop_cudagraph_manager
        return (
            graphs is not None
            and bool(graphs.sizes)
            and not graphs.warmed_up
            and hasattr(self.model_state, "create_loop_graph_capture")
        )

    def needs_cudagraph_capture(self) -> bool:
        return self._needs_loop_graph_capture() or super().needs_cudagraph_capture()

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        if not self._needs_loop_graph_capture():
            self._loop_input_builder.clear_prepared_batch()
            return super().capture_model(profile_only=profile_only)
        self._loop_input_builder.reset_graph_capture()
        memory = 0
        if super().needs_cudagraph_capture():
            memory += super().capture_model(profile_only=profile_only)
        assert self._loop_cudagraph_manager is not None
        layout = LoopLayout.from_model_config(self.model_config)
        with freeze_gc_for_cudagraph_capture():
            self._empty_device_cache()
            free_before = self._free_device_memory()
            try:
                self._loop_cudagraph_manager.warmup(self, layout, profile_only=profile_only)
                self._empty_device_cache()
                memory += max(0, free_before - self._free_device_memory())
            finally:
                if profile_only:
                    # vLLM releases the temporary KV cache and graph pool next.
                    self._loop_cudagraph_manager.discard_profile_captures()
        if not profile_only:
            if getattr(getattr(self, "parallel_config", None), "data_parallel_size", 1) > 1:
                if coordinate_dp_graphs(self, self._loop_cudagraph_manager, layout):
                    self._loop_input_builder.dp_graph_padding = True
                    self.cudagraph_manager = LoopDPCudaGraphProxy(  # type: ignore[assignment]
                        self, self._loop_cudagraph_manager
                    )
            else:
                self._loop_input_builder.tp_graph_padding = coordinate_tp_graphs(
                    self, self._loop_cudagraph_manager, layout
                )
            self._loop_input_builder.configure_core_replay(self)
            lock_workspace()
        return memory

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().update_requests(scheduler_output)
        step = loop_execution.get()
        if step is None or not (step.explicit_positions or self._decode_pipeline):
            return
        req_states = self.req_states
        starts: dict[str, int] = {}
        for span in step.spans:
            # Gather shared block tables with the earliest live position for
            # each request. A packed CORE uses a separate start for every row.
            starts[span.request_id] = min(
                starts.get(span.request_id, span.token_start), span.token_start
            )
        slots = []
        positions = []
        for request_id, start in starts.items():
            slot = req_states.req_id_to_index[request_id]
            req_states.num_computed_tokens_np[slot] = start
            req_states.num_computed_prefill_tokens[slot] = min(
                start, req_states.prefill_len.np[slot]
            )
            slots.append(slot)
            positions.append(start)
        if hasattr(self, "_loop_position_slots"):
            slot_tensor = self._loop_position_slots.copy_to_uva(slots)
            pos_tensor = self._loop_positions.copy_to_uva(positions)
        else:
            slot_tensor = async_tensor_h2d(slots, device=self.device, dtype=torch.int64)
            pos_tensor = async_tensor_h2d(positions, device=self.device, dtype=torch.int32)
        req_states.num_computed_tokens.gpu.index_copy_(0, slot_tensor, pos_tensor)

    def _base_gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        return super().gather_batch_req_state(scheduler_output, dummy_run)

    def _base_prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        return super().prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras
        )

    def _base_prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        return super().prepare_attn(input_batch)

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        return self._loop_input_builder.gather_batch_req_state(self, scheduler_output, dummy_run)

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        return self._loop_input_builder.prepare_inputs(
            self, scheduler_output, batch_req_state, batch_desc, num_active_loras
        )

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        return self._loop_input_builder.prepare_attn(self, input_batch)

    def _supports_input_layout(
        self, spans: tuple[LoopSpan, ...], *, allow_drafts: bool = False
    ) -> bool:
        return self._loop_input_builder.supports_layout(self, spans, allow_drafts=allow_drafts)

    def _can_pack_core(self) -> bool:
        can_pack = getattr(getattr(self, "model_state", None), "can_pack_core", None)
        return can_pack is not None and can_pack()

    def _record_uva_completion(self) -> None:
        if not self._uva_current_event_recorded:
            assert self._uva_current_event is not None
            self._uva_current_event.record(self.main_stream)
            self._uva_current_event_recorded = True

    def _submit_forward(
        self, scheduler_output: SchedulerOutput, *args: Any, **kwargs: Any
    ) -> ForwardResult:
        is_dummy = bool(kwargs.get("dummy_run") or (len(args) >= 2 and args[1] is True))
        if not is_dummy:
            # An intermediate RLT receipt can reach EngineCore before device work
            # finishes, and one plan can issue several MRv2 forwards. Count the
            # actual consumers before rotating MRv2's host-visible staging slots.
            if self._uva_current_event is not None:
                self._record_uva_completion()
                self._uva_pending_events.append(self._uva_current_event)
            if len(self._uva_pending_events) == self._uva_capacity:
                self._uva_current_event = self._uva_pending_events.popleft()
                self._uva_current_event.synchronize()
            else:
                self._uva_current_event = self._make_device_event()
            self._uva_current_event_recorded = False
            step = loop_execution.get()
            if (
                self._early_uva_release
                and step is not None
                and step.op in (LoopOp.PRELUDE, LoopOp.CORE)
                and self.ubatch_runner is None
                and not getattr(self.model, "rlt_core_samples", False)
            ):
                # Model states signal after enqueuing the local input readers on main_stream.
                step.release_uva_inputs = self._record_uva_completion
        return super().execute_model(scheduler_output, *args, **kwargs)

    def execute_model(
        self, scheduler_output: SchedulerOutput, *args: Any, **kwargs: Any
    ) -> ForwardResult:
        is_dummy = bool(kwargs.get("dummy_run") or (len(args) >= 2 and args[1] is True))
        if not isinstance(scheduler_output, LoopSchedulerOutput) or is_dummy:
            self._loop_input_builder.clear_prepared_batch()
            return self._submit_forward(scheduler_output, *args, **kwargs)

        if scheduler_output.kv_connector_metadata is not None:
            if not isinstance(self.kv_connector, TransferOnlyKVConnector):
                raise RuntimeError("KV transfer requires an isolated control step")
            return self.kv_connector.no_forward(scheduler_output)
        self._update_loop_requests(scheduler_output)
        op = scheduler_output.op
        if op is None:
            return self._submit_forward(scheduler_output, *args, **kwargs)

        if not getattr(self.model, "rlt_loop_ops", False):
            raise RuntimeError("the rlt worker loaded a model without the loop plugin adapter")
        if self._trace_steps:
            logger.info("rlt step %s %s", op.value, scheduler_output.spans)
        if self._pending_loop_output is not None:
            raise RuntimeError("a loop completion is still waiting to be collected")

        core_samples = op is LoopOp.CORE and getattr(self.model, "rlt_core_samples", False)
        manual_coda = op is LoopOp.CODA and any(
            span.draft_coda or span.verifies_block for span in scheduler_output.spans
        )
        contains_prefill = any(span.prefill for span in scheduler_output.spans)
        mixed_depth = len({span.depth for span in scheduler_output.spans}) > 1
        can_pack = (
            core_samples
            and self._packed_cross_depth_decode
            and not contains_prefill
            and not any(
                span.block_start is not None or span.propose_draft
                for span in scheduler_output.spans
            )
            and (
                scheduler_output.total_num_scheduled_tokens
                == len(scheduler_output.spans)
                == len(scheduler_output.num_scheduled_tokens)
            )
            and (can_pack_decode := getattr(self.model, "can_pack_decode", None)) is not None
            and can_pack_decode(getattr(self, "attn_groups", None))
        )
        async_adaptive_gate = (
            can_pack
            and self._async_scheduling
            and not self._trace_steps
            and any(span.check_exit for span in scheduler_output.spans)
        )
        packed_decode = async_adaptive_gate or (can_pack and mixed_depth)
        mixed_prefill = (
            op is LoopOp.CORE and contains_prefill and self._prefill_pipeline and mixed_depth
        )
        mixed_decode = (
            op is LoopOp.CORE
            and not contains_prefill
            and mixed_depth
            and self._prefill_pipeline
            and all(
                span.token_count == 1 and not span.check_exit for span in scheduler_output.spans
            )
            and len(scheduler_output.num_scheduled_tokens) == len(scheduler_output.spans)
        )
        partition_core = getattr(self.model, "rlt_partition_core_variants", False)
        compact_core = (
            (mixed_prefill or mixed_decode)
            and partition_core
            and self.fast_prefill is None
            and not scheduler_output.scheduled_spec_decode_tokens
            and not any(span.block_start is not None for span in scheduler_output.spans)
            and (
                self._supports_input_layout(scheduler_output.spans)
                or (
                    self._piggyback_draft_coda
                    and self._can_pack_core()
                    and self._supports_input_layout(scheduler_output.spans, allow_drafts=True)
                )
            )
        )
        decode_pipeline_eligible = (
            self._prefill_pipeline
            and partition_core
            and not contains_prefill
            and not scheduler_output.scheduled_spec_decode_tokens
        )
        ordinary_decode = (
            decode_pipeline_eligible
            and all(
                span.token_count == 1 and not span.check_exit and span.block_start is None
                for span in scheduler_output.spans
            )
            and self._supports_input_layout(scheduler_output.spans)
        )
        first_span = scheduler_output.spans[0]
        piggyback_merge_core = (
            self._piggyback_draft_coda
            and decode_pipeline_eligible
            and op is LoopOp.CORE
            and not mixed_depth
            and all(not span.check_exit for span in scheduler_output.spans)
            and (
                (
                    first_span.depth == 0
                    and all(span.token_count == 1 for span in scheduler_output.spans)
                )
                or all(
                    span.verifies_block and span.token_count == first_span.token_count
                    for span in scheduler_output.spans
                )
            )
            and self._supports_input_layout(scheduler_output.spans, allow_drafts=True)
        )
        if op is not LoopOp.CORE:
            merge_core = False
        elif not partition_core:
            merge_core = not mixed_depth
        elif contains_prefill:
            merge_core = self._prefill_pipeline and self._supports_input_layout(
                scheduler_output.spans,
                allow_drafts=self._piggyback_draft_coda,
            )
        else:
            merge_core = (ordinary_decode and not mixed_depth) or piggyback_merge_core
        if merge_core and mixed_prefill:
            # The same request can appear at several depths with different
            # chunks. Each depth still needs one unique MRv2 row per request.
            requests_by_depth = {(span.depth, span.request_id) for span in scheduler_output.spans}
            merge_core = len(requests_by_depth) == len(scheduler_output.spans)
        block_l1 = (
            {
                span
                for span in scheduler_output.spans
                if span.depth == 0
                and not span.last_core
                and (span.block_start is not None or self._piggyback_draft_coda)
                and span.token_count == 1
            }
            if op is LoopOp.CORE and not contains_prefill and not core_samples
            else set()
        )
        merge_block_l1 = len({span.propose_draft for span in block_l1}) == 2
        mixed_block_coda = (
            op is LoopOp.CODA
            and any(
                span.draft_coda and span.block_start is not None for span in scheduler_output.spans
            )
            and any(
                not span.draft_coda and not span.verifies_block for span in scheduler_output.spans
            )
        )
        merge_core_same_depth = (
            merge_core
            and not mixed_depth
            and any(span.last_core != first_span.last_core for span in scheduler_output.spans[1:])
        )
        groups = self._build_execution_groups(
            scheduler_output.spans,
            op,
            single_group=compact_core or packed_decode,
            core_samples=core_samples,
            block_l1=block_l1,
            merge_block_l1=merge_block_l1,
            merge_core=merge_core,
            merge_core_same_depth=merge_core_same_depth,
            mixed_block_coda=mixed_block_coda,
        )
        dp_size = getattr(getattr(self, "parallel_config", None), "data_parallel_size", 1)
        if dp_size > 1 and len(groups) != 1:
            raise RuntimeError(
                f"DP loop execution requires one physical forward per step, "
                f"got {len(groups)} groups for op={op.value}"
            )
        # Worker request/block deltas apply once even when several groups execute.
        exits: dict[str, int] = {}
        sampled: dict[str, list[int]] = {}
        drafts: dict[str, int] = {}
        logprobs: dict[str, LogprobsLists] = {}
        single_group = len(groups) == 1
        graphs = self._loop_cudagraph_manager
        force_eager = scheduler_output.force_eager or (
            graphs is not None
            and not single_group
            and isinstance(getattr(self, "kv_connector", None), TransferOnlyKVConnector)
        )
        for index, (key, spans) in enumerate(groups.items()):
            group_output = (
                scheduler_output
                if single_group
                else self._build_group_scheduler_output(scheduler_output, spans, first=index == 0)
            )
            step = LoopExecution(
                op,
                tuple(spans),
                self._loop_states,
                self._draft_states,
                None if force_eager else graphs,
            )
            step.dp_full_capture = dp_size > 1
            if force_eager:
                step.cudagraph_mode_override = CUDAGraphMode.NONE
            step.explicit_positions = (
                mixed_prefill
                or (compact_core and mixed_decode)
                or any(span.explicit_position for span in spans)
            )
            step.max_model_len = getattr(self, "max_model_len", None)
            step.coda_tail_moe = op is LoopOp.CODA and self._coda_tail_moe
            step.compact_core = compact_core
            step.packed_core = packed_decode
            step.async_adaptive_gate = async_adaptive_gate
            step.merged_block_l1 = merge_block_l1 and key == "block_l1"
            step.mixed_block_coda = mixed_block_coda
            step.merged_core = (
                not compact_core
                and (merge_core or core_samples)
                and any(span.last_core != spans[0].last_core for span in spans[1:])
            )
            if ordinary_decode:
                step.decode_slot_capacity = self.max_num_reqs
            result = self._execute_loop_group(
                step, group_output, args, kwargs, single_group=single_group
            )
            if result is not None:
                return result
            if key == "block_draft":
                store_block_drafts(self, step.ordered_spans)
                continue
            if manual_coda or (
                core_samples
                and (
                    step.terminal_mask_gpu is not None
                    or step.exit_depths
                    or any(span.last_core for span in spans)
                )
            ):
                if packed_decode and step.terminal_mask_gpu is None:
                    state = self.execute_model_state
                    assert state is not None
                    sample_rows = [
                        i
                        for i, span in enumerate(step.ordered_spans)
                        if span.sample or span.request_id in step.exit_depths
                    ]
                    if not sample_rows:
                        self.execute_model_state = None
                        continue
                    batch = self._loop_input_builder.packed_decode_sample_rows(
                        state.input_batch, sample_rows
                    )
                    if batch is not state.input_batch:
                        self.execute_model_state = state._replace(input_batch=batch)
                context = loop_execution.set(step)
                try:
                    sample_result = (
                        verify_speculative_block(self)
                        if key == "block_verify"
                        else super().sample_tokens(None)
                    )
                finally:
                    loop_execution.reset(context)
                # Fixed-depth CORE adapters have one terminal group even when
                # mixed prefill and decode need distinct physical forwards.
                single_receipt = single_group or (
                    core_samples
                    and getattr(
                        getattr(self, "model_state", None), "rlt_single_terminal_group", False
                    )
                )
                if (
                    single_receipt
                    and (core_samples or key == "block_verify" or mixed_block_coda)
                    and (
                        step.terminal_mask_gpu is not None
                        or not step.exit_depths
                        or all(
                            span.last_core for span in spans if span.request_id in step.exit_depths
                        )
                    )
                ):
                    assert self._pending_loop_output is None
                    self._pending_loop_output = sample_result
                    if single_group:
                        return None
                    continue
                self._collect_group_outputs(
                    sample_result, step, manual_coda, sampled, drafts, logprobs
                )
                exits.update(step.exit_depths)
            elif op is LoopOp.CORE or op is LoopOp.PRELUDE:
                self.execute_model_state = None

        if self._pending_loop_output is not None:
            return None
        if op is not LoopOp.CODA or manual_coda:
            req_ids = list(scheduler_output.num_scheduled_tokens)
            self._pending_loop_output = LoopModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[sampled.get(request_id, []) for request_id in req_ids],
                exit_depths=tuple(exits.get(span.request_id) for span in scheduler_output.spans),
                draft_tokens=drafts or None,
                logprobs_by_request=logprobs,
            )
        return None

    def execute_dp_dummy_batch(self, op: LoopOp, *, run_dummy: Callable[[], Any]) -> Any:
        """Execute a stage-aligned dummy forward on an idle or stage-mismatched DP rank."""
        self._loop_input_builder.clear_prepared_batch()
        step = LoopExecution(
            op,
            (),
            self._loop_states,
            self._draft_states,
            self._loop_cudagraph_manager,
        )
        step.is_dp_dummy = True
        step.dp_full_capture = True
        step.max_model_len = getattr(self, "max_model_len", None)
        context = loop_execution.set(step)
        try:
            return run_dummy()
        finally:
            step.dp_full_state = None
            loop_execution.reset(context)

    def _update_loop_requests(self, scheduler_output: LoopSchedulerOutput) -> None:
        self._loop_input_builder.invalidate_replay_frame_if_needed(scheduler_output)
        if not (
            scheduler_output.finished_req_ids
            or scheduler_output.preempted_req_ids
            or scheduler_output.discarded_states
        ):
            return
        release = getattr(self.model, "rlt_release_state", None)
        for request_id in chain(
            scheduler_output.finished_req_ids, scheduler_output.preempted_req_ids or ()
        ):
            for states in (self._loop_states, self._draft_states):
                removed = states.pop(request_id, None)
                if release is not None and removed:
                    for state in removed.values():
                        release(state)
        for request_id, positions in scheduler_output.discarded_states.items():
            for states in (self._loop_states, self._draft_states):
                if request_id in states:
                    for position in positions:
                        discarded = states[request_id].pop(position, None)
                        if release is not None and discarded is not None:
                            release(discarded)

    def _build_execution_groups(
        self,
        spans: tuple[LoopSpan, ...],
        op: LoopOp,
        *,
        single_group: bool,
        core_samples: bool,
        block_l1: set[LoopSpan],
        merge_block_l1: bool,
        merge_core: bool,
        merge_core_same_depth: bool = False,
        mixed_block_coda: bool = False,
    ) -> Mapping[ExecutionGroupKey, Sequence[LoopSpan]]:
        if single_group:
            return {0: spans}
        groups: dict[ExecutionGroupKey, list[LoopSpan]] = defaultdict(list)
        request_lanes: dict[str, int] = defaultdict(int)
        # Learned-gate decode reads a host receipt and keeps its own batch.
        separate_prefill = core_samples and any(span.check_exit for span in spans)
        key: ExecutionGroupKey
        for span in spans:
            if op is LoopOp.PRELUDE:
                key = 0
            elif core_samples and span.propose_draft:
                key = "block_draft"
            elif core_samples and span.last_core and span.verifies_block:
                key = "block_verify"
            elif core_samples:
                key = span.depth, separate_prefill and span.prefill, False
            elif merge_core_same_depth:
                key = span.depth, False, False
            elif merge_block_l1 and span in block_l1:
                key = "block_l1"
            elif op is LoopOp.CORE:
                key = span.depth, span.last_core and not merge_core, span.propose_draft
            elif (
                op is LoopOp.CODA
                and span.draft_coda
                and span.block_start is not None
                and not mixed_block_coda
            ):
                key = "block_draft"
            elif op is LoopOp.CODA and span.verifies_block:
                key = "block_verify"
            else:
                key = request_lanes[span.request_id]
                request_lanes[span.request_id] += 1
            groups[key].append(span)

        return groups

    @staticmethod
    def _build_group_scheduler_output(
        scheduler_output: LoopSchedulerOutput, spans: Sequence[LoopSpan], *, first: bool
    ) -> LoopSchedulerOutput:
        """Route encoder work to its requests and apply lifecycle deltas once."""
        counts: dict[str, int] = defaultdict(int)
        for span in spans:
            counts[span.request_id] += span.token_count
        return replace(
            scheduler_output,
            spans=tuple(spans),
            num_scheduled_tokens=dict(counts),
            total_num_scheduled_tokens=sum(counts.values()),
            scheduled_new_reqs=scheduler_output.scheduled_new_reqs if first else [],
            scheduled_cached_reqs=(
                scheduler_output.scheduled_cached_reqs if first else CachedRequestData.make_empty()
            ),
            scheduled_encoder_inputs={
                request_id: inputs
                for request_id, inputs in scheduler_output.scheduled_encoder_inputs.items()
                if request_id in counts
            },
            finished_req_ids=scheduler_output.finished_req_ids if first else set(),
            preempted_req_ids=scheduler_output.preempted_req_ids if first else None,
            free_encoder_mm_hashes=scheduler_output.free_encoder_mm_hashes if first else [],
            encoder_input_updates=scheduler_output.encoder_input_updates if first else {},
            encoder_cache_events=scheduler_output.encoder_cache_events if first else None,
            new_block_ids_to_zero=(scheduler_output.new_block_ids_to_zero if first else None),
            kv_cache_block_copies=(scheduler_output.kv_cache_block_copies if first else None),
        )

    def _execute_loop_group(
        self,
        step: LoopExecution,
        output: LoopSchedulerOutput,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        single_group: bool,
    ) -> ForwardResult:
        context = loop_execution.set(step)
        builder = self._loop_input_builder
        forward_args = args, kwargs
        try:
            if builder.try_bind_core_replay(
                self, step, output, single_group=single_group, forward_args=forward_args
            ):
                self._replay_core(step)
                return None
            result = self._submit_forward(output, *args, **kwargs)
            builder.update_replay_frame(
                self, step, single_group=single_group, forward_args=forward_args
            )
            return result
        except BaseException as error:
            # Even a fail-stop launch may have overwritten the borrowed buffers.
            builder.discard_replay_frame()
            if isinstance(error, Exception) and (
                self.vllm_config.parallel_config.tensor_parallel_size > 1
                or getattr(self.vllm_config.parallel_config, "data_parallel_size", 1) > 1
            ):
                check_graph_fallback(self.vllm_config, step, str(error))
            raise
        finally:
            step.dp_full_state = None
            loop_execution.reset(context)

    @torch.inference_mode()
    def _replay_core(self, step: LoopExecution) -> None:
        # Reuse device views on the same stream. No new UVA slot is consumed.
        prepared = step.prepared_batch
        assert prepared is not None and prepared.replay_frame is not None
        frame = prepared.replay_frame
        batch = frame.input_batch
        positions = batch.positions if frame.model_positions is None else frame.model_positions
        with set_forward_context(
            frame.attn_metadata,
            self.vllm_config,
            num_tokens=batch.num_tokens_after_padding,
            slot_mapping=frame.slot_mapping,
            is_padding=batch.is_padding,
        ):
            self.model(input_ids=batch.input_ids, positions=positions)

    @staticmethod
    def _collect_group_outputs(
        result: AsyncModelRunnerOutput | ModelRunnerOutput | None,
        step: LoopExecution,
        manual_coda: bool,
        sampled: dict[str, list[int]],
        drafts: dict[str, int],
        logprobs: dict[str, LogprobsLists],
    ) -> None:
        draft_requests = (
            {span.request_id for span in step.ordered_spans if span.draft_coda}
            if manual_coda
            else set()
        )
        raw_sampled_ids = None
        if draft_requests:
            assert isinstance(result, AsyncOutput)
            # MRv2 already copies the raw sampler rows. Its public
            # result omits draft rows because they are uncommitted.
            raw_sampled_ids = result.sampled_token_ids
        if isinstance(result, AsyncModelRunnerOutput):
            result = result.get_output()
        if result is not None:
            if raw_sampled_ids is not None:
                drafts.update(
                    (request_id, int(raw_sampled_ids[row, 0]))
                    for row, request_id in enumerate(result.req_ids)
                    if request_id in draft_requests
                )
            sampled.update(
                (request_id, ids)
                for request_id, ids in zip(result.req_ids, result.sampled_token_ids)
                if request_id not in draft_requests
            )
            if result.logprobs is not None:
                for row, (request_id, ids) in enumerate(
                    zip(result.req_ids, result.sampled_token_ids)
                ):
                    if ids:
                        logprobs[request_id] = result.logprobs.slice_request(row, len(ids))

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncModelRunnerOutput | ModelRunnerOutput | None:
        if self._pending_loop_output is None:
            return super().sample_tokens(grammar_output)
        result, self._pending_loop_output = self._pending_loop_output, None
        return result

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        output, num_sampled, num_rejected = super().sample(
            hidden_states, input_batch, grammar_output
        )
        step = loop_execution.get()
        if step is not None and step.terminal_mask_gpu is not None:
            num_sampled = torch.where(step.terminal_mask_gpu, num_sampled, 0)
        elif (
            step is not None
            and step.op is LoopOp.CORE
            and not step.packed_core
            and getattr(self.model, "rlt_core_samples", False)
        ):
            # A prefill chunk on its last loop can advance without emitting a token.
            pending = [
                i
                for i, span in enumerate(step.ordered_spans)
                if not span.last_core
                and not span.sample
                and span.request_id not in step.exit_depths
            ]
            if pending:
                rows = async_tensor_h2d(pending, device=num_sampled.device, dtype=torch.long)
                step.uncommitted_row_ids = rows
                num_sampled = num_sampled.clone()
                num_sampled.index_fill_(0, rows, 0)
        store_mixed_block_drafts(self, step, input_batch, output.sampled_token_ids)
        return output, mask_draft_samples(step, num_sampled), num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        draft_tokens: torch.Tensor | None = None,
    ) -> None:
        self._loop_input_builder.clear_prepared_batch()
        step = loop_execution.get()
        if step is not None and step.terminal_mask_gpu is not None:
            idx_mapping = torch.where(step.terminal_mask_gpu, idx_mapping, -1)
        elif step is not None and step.uncommitted_row_ids is not None:
            idx_mapping = idx_mapping.clone()
            idx_mapping.index_fill_(0, step.uncommitted_row_ids, -1)
        return super().postprocess_sampled(
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            draft_tokens,
        )
