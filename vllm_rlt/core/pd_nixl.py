"""Synchronous loop scheduling with native NIXL pull and a trusted router."""

from __future__ import annotations

import math
import time
from abc import abstractmethod
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import NixlConnectorMetadata
from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.output import LoopSchedulerOutput, can_run_transfer_only
from vllm_rlt.core.pd_handoff import compatible_pages, handoff_key, layout_key, valid_source
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler, _IterationDetails
from vllm_rlt.core.state import _RequestState

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_rlt.core.loop_types import LoopSpan


@dataclass(slots=True)
class Receive:
    deadline: float
    source: tuple[str, str]
    generation: int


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
            or KVConnectorFactory.get_connector_class(cfg) is not NixlPullConnector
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
        self._eager = model.enforce_eager
        first = cfg.get_from_extra_config("rlt_first_prelude_graph", False)
        if not isinstance(first, bool) or (first and (self._producer or self._eager)):
            raise ValueError("rlt_first_prelude_graph requires a boolean and D decode graphs")
        self._first_prelude_graph = first
        mode = CUDAGraphMode.PIECEWISE if self._producer else CUDAGraphMode.FULL_DECODE_ONLY
        if not self._eager and vllm_config.compilation_config.cudagraph_mode is not mode:
            role = "P" if self._producer else "D"
            raise ValueError(f"NIXL {role} supports eager execution or {mode.name}")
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
        self.connector = cast(
            NixlPullConnector,
            KVConnectorFactory.create_connector(
                vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
            ),
        )
        if self.connector.connector_scheduler is None:
            raise ValueError("PD requires the pinned vLLM NIXL pull scheduler")
        self._native_scheduler = self.connector.connector_scheduler
        self.connector.bind_kv_cache_manager(self._kv_cache_manager)
        self._groups = kv_cache_config.transfer_groups
        self._num_blocks = kv_cache_config.num_blocks
        self._layout = layout_key(kv_cache_config, self.layout.num_loops)
        self._max_loads = vllm_config.scheduler_config.max_num_inflight_kv_loads
        self._loads_per_step = vllm_config.scheduler_config.max_async_kv_loads_per_step
        self._receives: dict[str, Receive] = {}
        self._submitted: set[str] = set()
        self._invalid_reads: set[str] = set()
        self._sending: set[str] = set()
        self._unpublished: set[str] = set()
        self._dirty = False
        self._model_turn = False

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
        depth: int,
        logprobs: LogprobsLists | None,
    ) -> int:
        committed = super()._commit_tokens(request, tokens, grouped, depth=depth, logprobs=logprobs)
        if not self._producer or request.kv_transfer_params is None:
            return committed
        rid = request.request_id
        # The last prefill chunk advances the window after the last allocation.
        kv = self._kv_cache_manager
        kv.remove_skipped_blocks(
            request_id=rid,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )
        blocks = kv.get_block_ids_for_computed_tokens(rid, request.num_computed_tokens)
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

    def _prefill_hits(self, request: LoopRequest) -> tuple[int, int]:
        if self._producer:
            return super()._prefill_hits(request)
        return 0, request.num_computed_tokens

    def _holds_waiting_kv(self, request: LoopRequest) -> bool:
        return (
            not self._producer
            and request.status == RequestStatus.WAITING
            and request.num_computed_tokens > 0
        )

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        if self._pause_state == PauseState.UNPAUSED:
            return super().get_num_unfinished_requests()
        return sum(
            state.request.status == RequestStatus.RUNNING
            or self._holds_waiting_kv(state.request)
            or (
                state.request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and rid in self._submitted
            )
            for rid, state in self._request_states.items()
        )

    def _pending_transfers(self) -> bool:
        return bool(
            self._sending
            or self._submitted
            or (self._pause_state == PauseState.UNPAUSED and self._receives)
        )

    def _prefix_blocks(self, rid: str, count: int) -> KVCacheBlocks:
        # Keep the native block objects, excluding any extra page reserved for T0.
        return KVCacheBlocks(
            tuple(
                table[: (count - 1) // group.block_size + 1]
                for table, group in zip(
                    self._kv_cache_manager.get_blocks(rid).blocks, self._groups, strict=True
                )
            )
        )

    def _decode_headroom(self, req: LoopRequest) -> int:
        # A parked READ cannot be preempted to let a full worker finish.
        # T0 already has a slot. Do not count on future window evictions.
        held = max(req.num_prompt_tokens, req.num_computed_tokens)
        end = min(self.max_model_len, req.num_prompt_tokens + req.max_tokens - 1)
        if held >= end:
            return 0
        return sum(cdiv(end, g.block_size) - cdiv(held, g.block_size) for g in self._groups)

    def _admit_transfers(self) -> None:
        if not self._receives:
            return
        now = time.monotonic()
        running = waiting = 0
        for state in self._request_states.values():
            if state.request.status == RequestStatus.RUNNING:
                running += 1
            elif self._holds_waiting_kv(state.request):
                waiting += 1
        # A completed READ keeps its slot through first install. A canceled
        # READ keeps it through the final aggregated completion.
        loads = waiting + len(self._submitted)
        slots = self.max_num_active_seqs - running - loads
        # Only an explicit in-flight limit allows a READ ahead of a worker slot.
        budget = slots if self._max_loads is None else self._max_loads - loads
        reserved: int | None = None
        if self._loads_per_step is not None:
            budget = min(budget, self._loads_per_step)
        # Keep alternating with ready model work. A zero budget still needs
        # deadline processing and cleanup for every outstanding load.
        if self._pause_state != PauseState.UNPAUSED or (
            self._model_turn and (running or waiting) and not self._dirty
        ):
            budget = 0
        for rid, receive in list(self._receives.items()):
            state = self._request_states[rid]
            req = state.request
            if rid in self._submitted and now > receive.deadline + self._timeout:
                raise RuntimeError("NIXL read failed to quiesce before the drain deadline")
            if req.is_finished():
                continue
            if now >= receive.deadline:
                self._reject_request(state, "NIXL receive timed out")
                continue
            if budget <= 0 or rid in self._submitted:
                continue
            count, asynchronous = self.connector.get_num_new_matched_tokens(req, 0)
            if not asynchronous or count != req.num_prompt_tokens - 1:
                self._reject_request(state, "native prefill frontier mismatch")
                continue
            kv = self._kv_cache_manager
            if slots <= 0 and reserved is None:
                reserved = sum(
                    self._decode_headroom(s.request)
                    for key, s in self._request_states.items()
                    if s.request.status == RequestStatus.RUNNING
                    or self._holds_waiting_kv(s.request)
                    or (key in self._submitted and not s.request.is_finished())
                )
            # Reserve T0's slot atomically. On a page boundary it must never
            # shift the native tail alignment or be a destination of this READ.
            allocation = kv.allocate_slots(
                req,
                1,
                reserved_blocks=reserved or 0,
                num_external_computed_tokens=count,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=self.connector.get_loaded_kv_cache_group_ids(req),
            )
            if allocation is None:
                continue
            blocks = self._prefix_blocks(rid, count)
            local = blocks.get_unhashed_block_ids_all_groups()
            assert req.kv_transfer_params is not None
            remote = req.kv_transfer_params["remote_block_ids"]
            if not compatible_pages(self._groups, count, local, remote):
                self._reject_request(state, "incompatible transfer group page mapping")
                continue
            self.connector.update_state_after_alloc(req, blocks, count)
            self._submitted.add(rid)
            self._dirty = True
            budget -= 1
            slots -= 1
            if reserved is not None:
                reserved += self._decode_headroom(req)

    def _control_step(self, output: LoopSchedulerOutput) -> LoopSchedulerOutput:
        self._dirty = False
        # Transfer-only dispatches also enter GPUWorker.annotate_profile().
        if _IterationDetails is not None and output.iteration_details is None:
            output.iteration_details = _IterationDetails()
        if hasattr(output, "has_pending_kv_transfers"):
            output.has_pending_kv_transfers = self._pending_transfers()
        meta = self.connector.build_connector_meta(output)
        if self._unpublished:
            if not isinstance(meta, NixlConnectorMetadata):
                raise RuntimeError("cannot abort an unpublished NIXL lease")
            for rid in self._unpublished:
                meta.reqs_to_send.pop(rid, None)
                meta.reqs_not_processed.add(rid)
        output.kv_connector_metadata = meta
        return output

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._admit_transfers()
        pending = self._pending_transfers()
        if self._dirty or (pending and not self._model_turn):
            self._model_turn = True
            return self._control_step(LoopSchedulerOutput.make_empty())

        self._model_turn = False
        output = super().schedule(throttle_prefills)
        # An unused model turn can collect a receipt. Even zero-token steps
        # must reach the runner if they release slots or update block tables.
        if pending and not output.spans and can_run_transfer_only(output):
            return self._control_step(output)
        for new in output.scheduled_new_reqs:
            req = self._request_states[new.req_id].request
            if self._producer and req.kv_transfer_params:
                self.connector.update_state_after_alloc(
                    req, self._kv_cache_manager.get_blocks(new.req_id), 0
                )
                self._dirty = True
        if output.spans:
            output.force_eager = self._eager or not self._can_replay_dispatch(output)
        return output

    def _can_replay_dispatch(self, output: LoopSchedulerOutput) -> bool:
        """Only check this dispatch. READ completion gates admission, not graph width."""
        op = output.op
        if (
            op is None
            or not output.spans
            or output.kv_connector_metadata is not None
            or output.scheduled_spec_decode_tokens
            or output.preempted_req_ids
            or not output.finished_req_ids.isdisjoint(output.num_scheduled_tokens)
            or len(output.num_scheduled_tokens) != len(output.spans)
        ):
            return False
        new: dict[str, NewRequestData] = {}
        if not self._producer and output.scheduled_new_reqs:
            if not self._first_prelude_graph or op is not LoopOp.PRELUDE:
                return False
            new = {r.req_id: r for r in output.scheduled_new_reqs}
            if len(new) != len(output.scheduled_new_reqs):
                return False

        total = 0
        for span in output.spans:
            rid = span.request_id
            req = self._request_states[rid].request
            if (
                req.status != RequestStatus.RUNNING
                or span.explicit_position
                or span.depth != output.spans[0].depth
                or output.num_scheduled_tokens.get(rid) != span.token_count
            ):
                return False
            total += span.token_count
            if self._producer:
                if (
                    req.kv_transfer_params is None
                    or not span.prefill
                    or req.num_preemptions
                    or span.token_start != req.num_computed_tokens
                    or span.token_end > req.num_prompt_tokens
                ):
                    return False
            elif span.token_count != 1 or (op is LoopOp.PRELUDE and (span.depth or span.sample)):
                return False
            elif span.prefill:
                # T0 stays a prompt row through Core and Coda. Only its first
                # Prelude carries a new request and an imported block table.
                if (
                    span.chunk_id
                    or req.num_output_tokens
                    or req.num_preemptions
                    or not 0 < span.token_start == req.num_computed_tokens
                    or span.token_end != req.num_prompt_tokens
                ):
                    return False
                if op is LoopOp.PRELUDE and not self._valid_install(req, span, new.pop(rid, None)):
                    return False
            elif not req.num_output_tokens:
                return False
        return not new and total == output.total_num_scheduled_tokens

    def _valid_install(self, req: LoopRequest, span: LoopSpan, row: NewRequestData | None) -> bool:
        route = req.kv_transfer_params
        return (
            row is not None
            and route is not None
            and route.get("remote_num_tokens") == row.num_computed_tokens == span.token_start
            and row.prompt_token_ids is not None
            and row.prompt_len == len(row.prefill_token_ids) == span.token_end
            and row.prefill_token_ids[-1]
            == row.prompt_token_ids[-1]
            == req.all_token_ids[span.token_start]
            and bool(row.block_ids)
            and all(row.block_ids)
            and row.block_ids == self._kv_cache_manager.get_block_ids(row.req_id)
        )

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
        if rid in self._submitted:
            return  # Cancellation and timeout must drain all ranks first.
        self._receives.pop(rid, None)
        if req.kv_transfer_params is not None:
            # NIXL queues this object for a later abort notification and
            # mutates its route. Keep the ID and pages, but own that dict.
            # Pull submission clears do_remote_prefill. Once installed, D
            # has no abort notification to send, but still needs the hook.
            notify = self._producer or bool(req.kv_transfer_params.get("do_remote_prefill"))
            cleanup = copy(req)
            cleanup.kv_transfer_params = dict(req.kv_transfer_params)
            self.connector.request_finished_all_groups(
                cleanup, self._kv_cache_manager.get_block_ids(rid)
            )
            req.kv_transfer_params = None
            self._dirty |= notify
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
            # Native HMA reports failed request IDs at final rank completion.
            # Only flat block errors need a reverse lookup and a pending record.
            if reply.invalid_block_ids:
                for rid in self._submitted:
                    prefix = self._request_states[rid].request.num_prompt_tokens - 1
                    ids = self._prefix_blocks(rid, prefix).get_unhashed_block_ids_all_groups()
                    if any(not reply.invalid_block_ids.isdisjoint(group) for group in ids):
                        self._invalid_reads.add(rid)
            for rid in reply.finished_recving or ():
                if rid not in self._submitted:
                    continue
                self._submitted.remove(rid)
                del self._receives[rid]
                failed = rid in reply.failed_recving or rid in self._invalid_reads
                self._invalid_reads.discard(rid)
                state = self._request_states[rid]
                req = state.request
                if not req.is_finished():
                    if failed:
                        self._reject_request(state, "native NIXL read failed")
                        continue
                    req.num_computed_tokens = req.num_prompt_tokens - 1
                    # The first model step must still deliver NewRequestData.
                    req.status = RequestStatus.WAITING
                    self._model_turn = True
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
            or self._unpublished
            or self._pending_transfers()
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
