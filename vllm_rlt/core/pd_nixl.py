"""Synchronous loop scheduling with native NIXL pull and a trusted router."""

from __future__ import annotations

import math
import time
from abc import abstractmethod
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import NixlConnectorMetadata
from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_handoff import compatible_pages, handoff_key, layout_key, valid_source
from vllm_rlt.core.pd_prelude import valid_decode_installation
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler, _IterationDetails
from vllm_rlt.core.state import _RequestState

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


@dataclass(slots=True)
class Receive:
    deadline: float
    source: tuple[str, str]
    generation: int
    # None until the connector owns the destination of an outstanding READ.
    pages: set[int] | None = None
    failed: bool = False


class LoopNixlScheduler(LoopScheduler):
    """P commits one sample. D admits prompt + sample only after all ranks complete."""

    connector: NixlPullConnector
    isolated_kv_transfer = True

    @abstractmethod
    def validate_pd_model(self, model: ModelConfig) -> None:
        """Reject layouts that cannot transfer the full committed prompt."""

    def __init__(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        cfg = vllm_config.kv_transfer_config
        model = vllm_config.model_config
        assert model is not None
        self.validate_pd_model(model)
        parallel = vllm_config.parallel_config
        self.tp_size = parallel.tensor_parallel_size
        if (
            cfg is None
            or cfg.kv_connector != "NixlConnector"
            or cfg.kv_role not in ("kv_producer", "kv_consumer")
            or cfg.kv_buffer_device != "cuda"
            or cfg.kv_load_failure_policy != "fail"
            or cfg.get_from_extra_config("bidirectional_kv_xfer", False)
            or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            or any(
                g.host_resident or not g.enable_kv_transfer for g in kv_cache_config.kv_cache_groups
            )
        ):
            raise ValueError("NIXL PD requires native GPU pull and all hybrid cache groups")
        self._producer = cfg.kv_role == "kv_producer"
        if (
            vllm_config.lora_config is not None
            or vllm_config.speculative_config is not None
            or self.self_speculation
            or self.decode_pipeline
        ):
            raise ValueError("NIXL PD does not support LoRA, speculation or decode pipelining")
        if (
            parallel.world_size != self.tp_size
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.use_ubatching
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.cache_config.enable_extensible_kv_cache
            or model.enable_sleep_mode
        ):
            raise ValueError("NIXL PD requires TP-only execution and static uncached KV storage")
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError("NIXL PD requires synchronous scheduling")
        self._graphs = not model.enforce_eager
        if self._graphs:
            mode = vllm_config.compilation_config.cudagraph_mode
            if self._producer and mode is not CUDAGraphMode.PIECEWISE:
                raise ValueError("NIXL P supports eager execution or PIECEWISE")
            if not self._producer and mode is not CUDAGraphMode.FULL_DECODE_ONLY:
                raise ValueError("NIXL D supports eager execution or FULL_DECODE_ONLY")
        self._graph_padding = cfg.get_from_extra_config("rlt_graph_padding", False)
        if not isinstance(self._graph_padding, bool) or (self._graph_padding and not self._graphs):
            raise ValueError("rlt_graph_padding requires a boolean and an enabled PD graph mode")
        self._first_prelude = cfg.get_from_extra_config("rlt_first_prelude_graph", False)
        if not isinstance(self._first_prelude, bool) or (
            self._first_prelude and (self._producer or not self._graphs)
        ):
            raise ValueError("rlt_first_prelude_graph requires a boolean and D decode graphs")
        self._timeout = float(cfg.get_from_extra_config("rlt_receive_timeout_s", 90))
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("receive timeout must be positive and finite")
        # NIXL would truncate P's prompt for these cache/verification modes.
        # T0 must be sampled against the same full prefix that D imports.
        if (
            vllm_config.num_reprefillable_tokens
            or kv_cache_config.has_mamba_layers
            or any(g.prefix_replay_tokens for g in kv_cache_config.kv_cache_groups)
        ):
            raise ValueError("NIXL PD requires full prompt export without local recomputation")
        connector = KVConnectorFactory.create_connector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )
        if not isinstance(connector, NixlPullConnector) or connector.connector_scheduler is None:
            raise ValueError("PD requires the pinned vLLM NIXL pull scheduler")
        self.connector = connector
        self._native_scheduler = connector.connector_scheduler
        self.connector.bind_kv_cache_manager(self._kv_cache_manager)
        self._groups = kv_cache_config.transfer_groups
        self._num_blocks = kv_cache_config.num_blocks
        self._layout = layout_key(kv_cache_config, self.layout.num_loops)
        self._receives: dict[str, Receive] = {}
        self._sending: set[str] = set()
        self._unpublished: set[str] = set()
        self._dirty = False
        self._control_last = False

    def get_kv_connector(self) -> NixlPullConnector:
        return self.connector

    def _validate_request(self, request: LoopRequest) -> None:
        super()._validate_request(request)
        params = request.kv_transfer_params
        if self._producer and params is None:
            return  # Local generation, including requests with a one-token output budget.
        loop = request.loop_params
        if (
            request.sampling_params is None
            or request.sampling_params.temperature != 0
            or loop.target_loops not in (None, self.layout.num_loops)
            or any(x is not None for x in (loop.exit_threshold, loop.min_loops, loop.max_loops))
        ):
            raise VLLMValidationError("PD requires greedy full-depth generation")
        if self._producer:
            if (
                request.max_tokens != 1
                or not isinstance(params, dict)
                or params.get("do_remote_decode") is not True
                or params.get("do_remote_prefill", False) is not False
                # Native proxies also send null routing fields on a cache miss.
                or any(
                    value is not None
                    for key, value in params.items()
                    if key not in ("do_remote_decode", "do_remote_prefill")
                )
            ):
                raise VLLMValidationError("P must sample exactly once for remote decode")
            return
        if (
            request.num_prompt_tokens < 2
            or not isinstance(params, dict)
            or params.get("rlt_layout") != self._layout
            or not valid_source(params, self._groups, request.num_prompt_tokens - 1, self.tp_size)
            or request.prompt_token_ids is None
            or params.get("rlt_handoff") != handoff_key(request.prompt_token_ids, params)
        ):
            raise VLLMValidationError("incompatible kv_transfer_params or token history")
        source = (params["remote_engine_id"], params["remote_request_id"])
        for other in self._receives.values():
            if other.source == source or (
                other.source[0] == source[0]
                and other.generation != params["remote_registration_generation"]
            ):
                raise VLLMValidationError("duplicate READ or conflicting NIXL registration")

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        rid = request.request_id
        state = self._request_states.get(rid)
        params = request.kv_transfer_params
        if state is None or state.request is not request or params is None:
            return
        if not self._producer:
            self._receives[rid] = Receive(
                time.monotonic() + self._timeout,
                (params["remote_engine_id"], params["remote_request_id"]),
                params["remote_registration_generation"],
            )
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        # Pending receives are polled even without a new allocation. P has
        # nothing to send until admission. An arrival alone cannot force a poll.
        length = request.num_prompt_tokens
        self.connector.on_new_request(request)
        if request.num_prompt_tokens != length:
            self._reject_request(state, "NIXL changed the committed prompt length")

    def _error(self, req: Request, message: str) -> EngineCoreOutput:
        req.status = RequestStatus.FINISHED_ERROR
        return EngineCoreOutput(
            req.request_id,
            [],
            finish_reason=FinishReason.ERROR,
            error=RequestError(code="kv_transfer_failed", message=message),
        )

    def _commit_tokens(
        self,
        request: LoopRequest,
        tokens: list[int],
        grouped: dict[int, list[EngineCoreOutput]],
        *,
        logprobs: LogprobsLists | None,
    ) -> int:
        committed = super()._commit_tokens(request, tokens, grouped, logprobs=logprobs)
        if not self._producer or request.kv_transfer_params is None:
            return committed
        rid = request.request_id
        blocks = self._kv_cache_manager.get_block_ids(rid)
        held, params = self.connector.request_finished_all_groups(request, blocks)
        self._dirty = True
        request.kv_transfer_params = None
        transfer = dict(params or {}, rlt_layout=self._layout, rlt_num_blocks=self._num_blocks)
        if (
            not held
            or transfer.get("remote_request_id") != rid
            or not valid_source(transfer, self._groups, request.num_prompt_tokens, self.tp_size)
            or transfer["remote_block_ids"]
            != self._native_scheduler.get_exchange_clipped_blocks(blocks)
        ):
            # No route was published. Cancel the queued lease on the next
            # control step before the worker starts its expiration timer.
            self._unpublished.add(rid)
            grouped[request.client_index][-1] = self._error(request, "partial native cache export")
            return committed
        transfer["rlt_handoff"] = handoff_key(request.all_token_ids, transfer)
        self._sending.add(rid)
        grouped[request.client_index][-1].kv_transfer_params = transfer
        return committed

    def _reject_request(self, state: _RequestState, message: str) -> None:
        req = state.request
        self._rejected_outputs_by_client[req.client_index].append(self._error(req, message))
        self._release_finished_request(state, was_admitted=False)

    def _admit_transfers(self) -> None:
        if not self._receives:
            return
        now = time.monotonic()
        busy = sum(
            s.request.status == RequestStatus.RUNNING
            or (s.request.status == RequestStatus.WAITING and s.request.num_computed_tokens > 0)
            for s in self._request_states.values()
        )
        # When a model pass is ready, give it a turn after a control step.
        # Defer allocation itself so a submitted READ is always dispatched
        # immediately. Deadlines and mandatory cleanup still run every turn.
        defer = self._control_last and busy > 0 and not self._dirty
        busy += sum(r.pages is not None for r in self._receives.values())
        for rid, receive in list(self._receives.items()):
            state = self._request_states[rid]
            req = state.request
            if receive.pages is not None and now > receive.deadline + self._timeout:
                raise RuntimeError("NIXL read failed to quiesce before the drain deadline")
            if req.is_finished():
                continue
            if now >= receive.deadline:
                self._reject_request(state, "NIXL receive timed out")
                continue
            if defer or receive.pages is not None or busy >= self.max_num_active_seqs:
                continue
            count, asynchronous = self.connector.get_num_new_matched_tokens(req, 0)
            if not asynchronous or count != req.num_prompt_tokens - 1:
                self._reject_request(state, "native prefill frontier mismatch")
                continue
            kv = self._kv_cache_manager
            # Reserve T0's slot atomically. On a page boundary it must never
            # shift the native tail alignment or be a destination of this READ.
            allocation = kv.allocate_slots(
                req,
                1,
                num_external_computed_tokens=count,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=self.connector.get_loaded_kv_cache_group_ids(req),
            )
            if allocation is None:
                continue
            blocks = KVCacheBlocks(
                tuple(
                    table[: (count - 1) // group.block_size + 1]
                    for table, group in zip(kv.get_blocks(rid).blocks, self._groups, strict=True)
                )
            )
            clipped = self._native_scheduler.get_exchange_clipped_blocks(
                blocks.get_unhashed_block_ids_all_groups()
            )
            assert req.kv_transfer_params is not None
            remote = req.kv_transfer_params["remote_block_ids"]
            if not compatible_pages(self._groups, count, clipped, remote):
                self._reject_request(state, "incompatible transfer group page mapping")
                continue
            receive.pages = {b for group in clipped for b in group}
            self.connector.update_state_after_alloc(req, blocks, count)
            self._dirty = True
            busy += 1

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._admit_transfers()
        if self._dirty or ((self._sending or self._receives) and not self._control_last):
            self._dirty = False
            self._control_last = True
            output = LoopSchedulerOutput.make_empty()
            # Transfer-only dispatches also enter GPUWorker.annotate_profile().
            if _IterationDetails is not None:
                output.iteration_details = _IterationDetails()
            output.has_pending_kv_transfers = bool(self._sending or self._receives)
            meta = self.connector.build_connector_meta(output)
            if self._unpublished:
                if not isinstance(meta, NixlConnectorMetadata):
                    raise RuntimeError("cannot abort an unpublished NIXL lease")
                for rid in self._unpublished:
                    meta.reqs_to_send.pop(rid, None)
                    meta.reqs_not_processed.add(rid)
            output.kv_connector_metadata = meta
            return output
        self._control_last = False
        output = super().schedule(throttle_prefills)
        for new in output.scheduled_new_reqs:
            req = self._request_states[new.req_id].request
            if self._producer and req.kv_transfer_params:
                self.connector.update_state_after_alloc(
                    req, self._kv_cache_manager.get_blocks(new.req_id), 0
                )
                self._dirty = True
            elif not self._producer and req.prefill_stats is not None and not req.num_preemptions:
                req.prefill_stats.set(req.num_prompt_tokens, 0, req.num_computed_tokens)
        if self._graphs and output.spans:
            can_replay = self._can_replay_prefill if self._producer else self._can_replay_decode
            if can_replay(output):
                output.transfer_replay = "padded" if self._graph_padding else "exact"
        return output

    def _can_replay_prefill(self, output: LoopSchedulerOutput) -> bool:
        # The producer also accepts local requests. Never route them, a mixed
        # step or an overlapping chunk through the PD prefill graph.
        if (
            output.kv_connector_metadata is not None
            or output.scheduled_spec_decode_tokens
            or len(output.num_scheduled_tokens) != len(output.spans)
        ):
            return False
        for span in output.spans:
            req = self._request_states[span.request_id].request
            if (
                not span.prefill
                or span.explicit_position
                or span.depth != output.spans[0].depth
                or req.kv_transfer_params is None
                or req.status != RequestStatus.RUNNING
                or req.num_preemptions
                or span.token_start != req.num_computed_tokens
                or span.token_end > req.num_prompt_tokens
            ):
                return False
        return True

    def _can_replay_decode(self, output: LoopSchedulerOutput) -> bool:
        # MRv2 installs new requests and block tables outside the graph.
        installing = bool(output.scheduled_new_reqs)
        if (
            output.kv_connector_metadata is not None
            or (installing and not (self._first_prelude and valid_decode_installation(output)))
            or output.scheduled_spec_decode_tokens
            or output.total_num_scheduled_tokens != len(output.spans)
            or len(output.num_scheduled_tokens) != len(output.spans)
        ):
            return False
        for span in output.spans:
            req = self._request_states[span.request_id].request
            if (
                span.token_count != 1
                or span.depth != output.spans[0].depth
                or span.explicit_position
                or span.request_id in self._receives
                or req.status != RequestStatus.RUNNING
            ):
                return False
            if span.prefill:
                if installing:
                    route = req.kv_transfer_params
                    if route is None or route.get("remote_num_tokens") != span.token_start:
                        return False
                elif output.op not in (LoopOp.CORE, LoopOp.CODA):
                    return False
                if (
                    span.chunk_id != 0
                    or not span.token_start
                    or span.token_start != req.num_computed_tokens
                    or span.token_end != req.num_prompt_tokens
                    or req.num_output_tokens
                    or req.num_preemptions
                ):
                    return False
            elif not req.num_output_tokens:
                return False
        return True

    def _release_finished_request(self, state: _RequestState, *, was_admitted: bool) -> None:
        req = state.request
        rid = req.request_id
        if not req.is_finished() or state.num_in_flight_spans:
            return
        if rid in self._sending or rid in self._unpublished:
            # Release the worker slot once. P's physical KV stays leased.
            if was_admitted:
                self._req_ids_to_remove_from_worker.add(rid)
            return
        receive = self._receives.get(rid)
        if receive is not None and receive.pages is not None:
            return  # Cancellation and timeout must drain all ranks first.
        self._receives.pop(rid, None)
        if req.kv_transfer_params is not None:
            # NIXL queues this object for a later abort notification and
            # mutates its route. Keep the ID and pages, but own that dict.
            cleanup = copy(req)
            cleanup.kv_transfer_params = dict(req.kv_transfer_params)
            self.connector.request_finished_all_groups(
                cleanup, self._kv_cache_manager.get_block_ids(rid)
            )
            req.kv_transfer_params = None
            self._dirty = True
        super()._release_finished_request(state, was_admitted=was_admitted)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        # A synchronous control receipt confirms all workers discarded the
        # unpublished requests. Published pages still require finished_sending.
        meta = scheduler_output.kv_connector_metadata
        if self._unpublished and isinstance(meta, NixlConnectorMetadata):
            for rid in self._unpublished.intersection(meta.reqs_not_processed):
                self._unpublished.remove(rid)
                self._release_finished_request(self._request_states[rid], was_admitted=False)
        reply = model_runner_output.kv_connector_output
        if reply is not None:
            self.connector.update_connector_output(reply)
            for receive in self._receives.values():
                if receive.pages and not receive.pages.isdisjoint(reply.invalid_block_ids):
                    receive.failed = True
            for rid in reply.finished_recving or ():
                received = self._receives.get(rid)
                if received is None or received.pages is None:
                    continue
                del self._receives[rid]
                state = self._request_states[rid]
                req = state.request
                if not req.is_finished():
                    if rid in reply.failed_recving or received.failed:
                        self._reject_request(state, "native NIXL read failed")
                        continue
                    req.num_computed_tokens = req.num_prompt_tokens - 1
                    # The first model step must still deliver NewRequestData.
                    req.status = RequestStatus.WAITING
                self._release_finished_request(state, was_admitted=False)
            for rid in self._sending.intersection(reply.finished_sending or ()):
                self._sending.remove(rid)
                self._release_finished_request(self._request_states[rid], was_admitted=False)
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if reply is not None and reply.kv_connector_stats and outputs:
            stats = next(iter(outputs.values())).scheduler_stats
            if stats is not None:
                stats.kv_connector_stats = reply.kv_connector_stats.to_dict()
        return outputs

    def has_finished_requests(self) -> bool:
        # EngineCore must still dispatch controls when no model pass is ready.
        # The last canceled READ or outstanding lease can be its only work.
        return bool(
            self._dirty
            or self._sending
            or self._unpublished
            or self._receives
            or super().has_finished_requests()
        )

    def shutdown(self) -> None:
        self.connector.shutdown()
        super().shutdown()


class InklingNixlScheduler(LoopNixlScheduler):
    """Keep the scheduler path used by existing Inkling launchers."""

    def validate_pd_model(self, model: ModelConfig) -> None:
        from vllm_rlt.models.inkling2.pd import validate_inkling_model

        validate_inkling_model(model, self.layout)
