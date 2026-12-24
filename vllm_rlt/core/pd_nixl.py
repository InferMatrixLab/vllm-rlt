"""Inkling 1P1D. The trusted router forwards the producer's kv_transfer_params."""

import hashlib
import json
import math
import struct
import time
from copy import copy
from dataclasses import dataclass

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import NixlConnectorMetadata
from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.outputs import LogprobsLists
from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd_prelude import valid_decode_installation
from vllm_rlt.core.request import LoopRequest
from vllm_rlt.core.scheduler import LoopScheduler, _IterationDetails
from vllm_rlt.core.state import _RequestState


@dataclass
class Receive:
    deadline: float
    source: tuple[str, str]
    generation: int
    # None until the connector owns the destination of an outstanding READ.
    pages: set[int] | None = None
    failed: bool = False


def layout_key(config, depth):
    """Include the ordered owners and cache specs. P and D can have different capacities."""
    groups = [
        (
            g.block_size,
            g.sliding_window_reach,
            [(n, str(spec)) for n, spec in g.kv_cache_specs.items()],
        )
        for g in config.transfer_groups
    ]
    return hashlib.sha256(json.dumps([config.kv_cache_layout, depth, groups]).encode()).hexdigest()


def handoff_key(tokens, params):
    """Catch accidental mixing of a valid history and another request's page list."""
    digest = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens))
    identity = (
        params["remote_engine_id"],
        params["remote_request_id"],
        params["remote_registration_generation"],
        params["remote_block_ids"],
        params["rlt_num_blocks"],
    )
    digest.update(json.dumps(identity, separators=(",", ":")).encode())
    return digest.hexdigest()


def compatible_pages(groups, length, local, remote):
    """The native pull aligns group tails. Every live token needs two real pages."""
    if not len(groups) == len(local) == len(remote):
        return False
    for group, dest, source in zip(groups, local, remote, strict=True):
        reach = group.sliding_window_reach
        first = max(0, length - reach) if reach else 0
        needed = (length - 1) // group.block_size - first // group.block_size + 1
        if not needed <= len(dest) <= len(source):
            return False
        if any(b <= 0 for b in dest) or any(b <= 0 for b in source[-len(dest) :]):
            return False
    return True


def _valid_source(params, groups, count, degree):
    if (
        params.get("transfer_mode") != "pull"
        or params.get("do_remote_prefill") is not True
        or params.get("do_remote_decode") is not False
        or any(
            type(params.get(k)) is not int or params[k] != expected
            for k, expected in (
                ("tp_size", degree),
                ("pp_size", 1),
                ("dcp_size", 1),
                ("remote_num_tokens", count),
            )
        )
        or any(
            not isinstance(params.get(k), str) or not params[k]
            for k in ("remote_engine_id", "remote_request_id", "remote_host")
        )
        or type(params.get("remote_port")) is not int
        or not 0 < params["remote_port"] <= 65535
        or type(params.get("remote_registration_generation")) is not int
        or params["remote_registration_generation"] < 0
    ):
        return False
    # Producer monotonic timestamps are not comparable with this host's clock.
    # Native NIXL rebases the deadline and checks it before and after each READ.
    for key in ("remote_blocks_expiry_time", "remote_lease_extension"):
        value = params.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            return False
    pages = params.get("remote_block_ids")
    capacity = params.get("rlt_num_blocks")
    if (
        type(capacity) is not int
        or not isinstance(pages, (list, tuple))
        or len(pages) != len(groups)
    ):
        return False
    used = set()
    for group, ids in zip(groups, pages, strict=True):
        if (
            not isinstance(ids, (list, tuple))
            or not 0 < len(ids) <= (count - 1) // group.block_size + 1
        ):
            return False
        for block in ids:
            if type(block) is not int or not 0 <= block < capacity or block in used:
                return False
            if block:
                used.add(block)
    return True


class InklingNixlScheduler(LoopScheduler):
    """P commits one sample. D admits prompt + sample only after all ranks complete."""

    connector: NixlPullConnector
    isolated_kv_transfer = True

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        cfg = vllm_config.kv_transfer_config
        model = vllm_config.model_config
        text = model.hf_text_config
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
            raise ValueError("Inkling requires native GPU pull and all hybrid cache groups")
        self._producer = cfg.kv_role == "kv_producer"
        if (
            not getattr(text, "loop_core_layers", None)
            or not self.layout.has_prelude
            or not self.layout.has_coda
            or self.layout.num_loops < 1
            or getattr(text, "loop_share_cache", True)
            or str(model.dtype) != "torch.bfloat16"
            or vllm_config.lora_config is not None
            or vllm_config.speculative_config is not None
            or self.self_speculation
            or self.decode_pipeline
        ):
            raise ValueError("Inkling PD requires full-depth BF16 and independent per-pass KV")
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
            raise ValueError("Inkling PD requires TP-only execution and static uncached KV storage")
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError("Inkling PD requires synchronous scheduling")
        self._graphs = not model.enforce_eager
        if self._graphs:
            mode = vllm_config.compilation_config.cudagraph_mode
            if self._producer and mode is not CUDAGraphMode.PIECEWISE:
                raise ValueError("Inkling P supports eager execution or PIECEWISE")
            if not self._producer and mode is not CUDAGraphMode.FULL_DECODE_ONLY:
                raise ValueError("Inkling D supports eager execution or FULL_DECODE_ONLY")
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
        connector = KVConnectorFactory.create_connector(
            vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )
        if not isinstance(connector, NixlPullConnector) or connector.connector_scheduler is None:
            raise ValueError("Inkling requires the pinned vLLM NIXL pull scheduler")
        self.connector = connector
        self._native_scheduler = connector.connector_scheduler
        self.connector.bind_kv_cache_manager(self._kv_cache_manager)
        if self._native_scheduler._prefill_backoff():
            raise ValueError("Inkling must export the entire prompt after the final CODA")
        self._groups = kv_cache_config.transfer_groups
        self._num_blocks = kv_cache_config.num_blocks
        self._layout = layout_key(kv_cache_config, self.layout.num_loops)
        self._receives: dict[str, Receive] = {}
        self._sending: set[str] = set()
        self._unpublished: set[str] = set()
        self._dirty = False
        self._control_last = False

    def get_kv_connector(self):
        return self.connector

    def _validate_request(self, request):
        super()._validate_request(request)
        params = request.kv_transfer_params
        if self._producer and params is None:
            return  # Local generation, including requests with a one-token output budget.
        loop = request.loop_params
        if (
            request.sampling_params.temperature != 0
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
            or not _valid_source(params, self._groups, request.num_prompt_tokens - 1, self.tp_size)
            or params.get("rlt_handoff") != handoff_key(request.prompt_token_ids, params)
        ):
            raise VLLMValidationError("incompatible Inkling kv_transfer_params or token history")
        source = (params["remote_engine_id"], params["remote_request_id"])
        for other in self._receives.values():
            if other.source == source or (
                other.source[0] == source[0]
                and other.generation != params["remote_registration_generation"]
            ):
                raise VLLMValidationError("duplicate READ or conflicting NIXL registration")

    def add_request(self, request):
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
        self.connector.on_new_request(request)

    def _error(self, req, message):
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
            or not _valid_source(transfer, self._groups, request.num_prompt_tokens, self.tp_size)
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

    def _reject_receive(self, state, message):
        req = state.request
        self._rejected_outputs_by_client[req.client_index].append(self._error(req, message))
        self._release_finished_request(state, was_admitted=False)

    def _admit_transfers(self):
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
                self._reject_receive(state, "NIXL receive timed out")
                continue
            if defer or receive.pages is not None or busy >= self.max_num_active_seqs:
                continue
            count, asynchronous = self.connector.get_num_new_matched_tokens(req, 0)
            if not asynchronous or count != req.num_prompt_tokens - 1:
                self._reject_receive(state, "native prefill frontier mismatch")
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
                self._reject_receive(state, "incompatible transfer group page mapping")
                continue
            receive.pages = {b for group in clipped for b in group}
            self.connector.update_state_after_alloc(req, blocks, count)
            self._dirty = True
            busy += 1

    def schedule(self, throttle_prefills=False):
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

    def _can_replay_prefill(self, output):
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
            # An abort before allocation queues an empty notification. Native
            # metadata holds the request until the next control dispatch.
            cleanup = copy(req)
            cleanup.kv_transfer_params = dict(req.kv_transfer_params)
            self.connector.request_finished_all_groups(
                cleanup, self._kv_cache_manager.get_block_ids(rid)
            )
            req.kv_transfer_params = None
            self._dirty = True
        super()._release_finished_request(state, was_admitted=was_admitted)

    def update_from_output(self, scheduler_output, model_runner_output):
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
                        self._reject_receive(state, "native NIXL read failed")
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

    def has_finished_requests(self):
        return bool(
            self._dirty
            or self._sending
            or self._unpublished
            or self._receives
            or super().has_finished_requests()
        )

    def shutdown(self):
        self.connector.shutdown()
        super().shutdown()
