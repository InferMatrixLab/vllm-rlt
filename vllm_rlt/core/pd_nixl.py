"""Single-host Inkling P/D using vLLM's native, pull-mode NixlConnector."""

import hashlib
import json
import math
import os
import time
from copy import copy
from dataclasses import dataclass
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.request import RequestStatus

from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.core.pd import InklingHandoffScheduler, history_key, ticket_for
from vllm_rlt.core.pd_receipt import ReceiptAuthority, confirm_receipt, receipt_key

logger = init_logger(__name__)


@dataclass
class Receive:
    deadline: float
    proof: bytes
    engine: str
    generation: int
    # None until local destination pages have been handed to the connector.
    pages: set[int] | None = None
    failed: bool = False


def layout_key(config):
    groups = [
        (
            g.block_size,
            g.sliding_window_reach,
            [(n, str(spec)) for n, spec in g.kv_cache_specs.items()],
        )
        for g in config.kv_cache_groups
    ]
    return hashlib.sha256(json.dumps([config.kv_cache_layout, groups]).encode()).hexdigest()


def compatible_pages(groups, length, local, remote):
    """The native pull aligns group tails. Every live token must have two real pages."""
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


class InklingNixlScheduler(InklingHandoffScheduler):
    connector: NixlPullConnector

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        cfg = vllm_config.kv_transfer_config
        role = "kv_producer" if self.role == "prefill" else "kv_consumer"
        if (
            cfg is None
            or cfg.kv_connector != "NixlConnector"
            or cfg.kv_role != role
            or cfg.kv_buffer_device != "cuda"
            or cfg.get_from_extra_config("bidirectional_kv_xfer", False)
            or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            or vllm_config.speculative_config is not None
            or str(vllm_config.model_config.dtype) != "torch.bfloat16"
        ):
            raise ValueError("Inkling requires native GPU pull, matching role and hybrid cache")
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
        if any(
            g.host_resident or not g.enable_kv_transfer for g in kv_cache_config.kv_cache_groups
        ):
            raise ValueError("every Inkling cache group must be registered on device")
        self._groups = kv_cache_config.transfer_groups
        self._layout = layout_key(kv_cache_config)
        self._timeout = float(cfg.get_from_extra_config("rlt_receive_timeout_s", 90))
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("receive timeout must be positive and finite")
        self._receives: dict[str, Receive] = {}
        self._sending: set[str] = set()
        self._dirty = False
        self._control_last = False
        self._issuer = None
        if self.role == "prefill":
            self._issuer = ReceiptAuthority(
                self.root, lambda: self._native_scheduler._registration_generation
            )

    def get_kv_connector(self):
        return self.connector

    def _validate_request(self, request):
        if request.kv_transfer_params:
            raise VLLMValidationError("only local producer-issued Inkling tickets are accepted")
        super()._validate_request(request)

    def _check_receipt(self, request, directory: Path, ids):
        try:
            history = history_key(ids)
            receipt = json.loads((directory / f"sample-{history}").read_text())
            params = receipt["transfer"]
            if (
                receipt["layout"] != self._layout
                or params["transfer_mode"] != "pull"
                or params["tp_size"] != self.tp_size
                or params["remote_num_tokens"] != len(ids) - 1
                or params["pp_size"] != 1
                or params["dcp_size"] != 1
                or params["remote_blocks_expiry_time"] <= time.perf_counter()
                or not params["do_remote_prefill"]
                or params["do_remote_decode"]
                or len(params["remote_block_ids"]) != len(self._groups)
                or any(
                    not params.get(k)
                    for k in ("remote_engine_id", "remote_request_id", "remote_host", "remote_port")
                )
                or type(params.get("remote_registration_generation")) is not int
            ):
                raise ValueError
            key = receipt_key(directory.name, history, receipt)
            if not confirm_receipt(self.root, key, claim=True):
                raise ValueError("producer does not confirm this live NIXL receipt")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise VLLMValidationError("incomplete, expired or incompatible NIXL receipt") from exc
        request.kv_transfer_params = params

    def add_request(self, request):
        super().add_request(request)
        state = self._request_states.get(request.request_id)
        if state is None or state.request is not request or ticket_for(request) is None:
            return
        if self.role == "prefill":
            request.kv_transfer_params = {"do_remote_decode": True}
        else:
            params = request.kv_transfer_params
            key = receipt_key(
                ticket_for(request),
                history_key(request.prompt_token_ids),
                {"layout": self._layout, "transfer": params},
            )
            self._receives[request.request_id] = Receive(
                time.monotonic() + self._timeout,
                key,
                params["remote_engine_id"],
                params["remote_registration_generation"],
            )
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        self.connector.on_new_request(request)
        self._dirty = True

    def _error(self, req, message):
        req.status = RequestStatus.FINISHED_ERROR
        return EngineCoreOutput(
            req.request_id,
            [],
            finish_reason=FinishReason.ERROR,
            error=RequestError(code="handoff_failed", message=message),
        )

    def _commit_tokens(self, request, tokens, grouped, *, logprobs):
        super()._commit_tokens(request, tokens, grouped, logprobs=logprobs)
        if self.role != "prefill" or not ticket_for(request):
            return
        rid = request.request_id
        held, params = self.connector.request_finished_all_groups(
            request, self._kv_cache_manager.get_block_ids(rid)
        )
        self._dirty = True
        if held:
            self._sending.add(rid)
        # Retire the native request exactly once, including publication failures.
        request.kv_transfer_params = None
        if not held or not params or params["remote_num_tokens"] != request.num_prompt_tokens:
            grouped[request.client_index][-1] = self._error(request, "partial native cache export")
            return
        path = self.root / ticket_for(request) / f"sample-{history_key(request.all_token_ids)}"
        try:
            receipt = {"layout": self._layout, "transfer": params}
            data = json.dumps(receipt)
            key = receipt_key(path.parent.name, history_key(request.all_token_ids), receipt)
            self._issuer.publish(rid, key, params["remote_registration_generation"])
            tmp = path.with_suffix(".partial")
            tmp.write_text(data)
            os.replace(tmp, path)
        except (OSError, ValueError):
            self._issuer.retire(rid)
            grouped[request.client_index][-1] = self._error(request, "cannot publish NIXL receipt")

    def _admit_transfers(self):
        now = time.monotonic()
        busy = sum(s.request.status == RequestStatus.RUNNING for s in self._request_states.values())
        busy += sum(r.pages is not None for r in self._receives.values())
        active_generations = {
            r.engine: r.generation for r in self._receives.values() if r.pages is not None
        }
        for rid, receive in list(self._receives.items()):
            state = self._request_states[rid]
            req = state.request
            if receive.pages is not None and now > receive.deadline + self._timeout:
                # Missing all-rank quiescence: terminate this engine, never recycle the pages.
                raise RuntimeError("NIXL read failed to quiesce before the drain deadline")
            if req.is_finished():
                continue
            if now >= receive.deadline:
                self._rejected_outputs_by_client[req.client_index].append(
                    self._error(req, "NIXL receive timed out")
                )
                self._release_finished_request(state)
                continue
            if receive.pages is not None or busy >= self.max_num_active_seqs:
                continue
            if active_generations.get(receive.engine, receive.generation) != receive.generation:
                continue  # Let prior native operations finish before switching registration.
            count, asynchronous = self.connector.get_num_new_matched_tokens(req, 0)
            if not asynchronous or count != req.num_prompt_tokens - 1:
                self._rejected_outputs_by_client[req.client_index].append(
                    self._error(req, "native prefill frontier mismatch")
                )
                self._release_finished_request(state)
                continue
            kv = self._kv_cache_manager
            allocation = kv.allocate_slots(
                req,
                0,
                num_external_computed_tokens=count,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=self.connector.get_loaded_kv_cache_group_ids(req),
            )
            if allocation is None:
                continue
            if not confirm_receipt(self.root, receive.proof, claim=False):
                self._rejected_outputs_by_client[req.client_index].append(
                    self._error(req, "producer NIXL lease or registration changed")
                )
                self._release_finished_request(state)
                continue
            blocks = kv.get_blocks(rid)
            clipped = self._native_scheduler.get_exchange_clipped_blocks(
                blocks.get_unhashed_block_ids_all_groups()
            )
            assert req.kv_transfer_params is not None
            remote = req.kv_transfer_params["remote_block_ids"]
            if not compatible_pages(self._groups, count, clipped, remote):
                self._rejected_outputs_by_client[req.client_index].append(
                    self._error(req, "incompatible transfer group page mapping")
                )
                self._release_finished_request(state)
                continue
            receive.pages = {b for group in blocks.get_block_ids() for b in group if b}
            active_generations[receive.engine] = receive.generation
            self.connector.update_state_after_alloc(req, blocks, count)
            self._dirty = True
            busy += 1

    def schedule(self, throttle_prefills=False):
        self._admit_transfers()
        if self._dirty or ((self._sending or self._receives) and not self._control_last):
            self._dirty = False
            self._control_last = True
            output = LoopSchedulerOutput.make_empty()
            output.has_pending_kv_transfers = bool(self._sending or self._receives)
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
            return output
        self._control_last = False
        output = super().schedule(throttle_prefills)
        if self.role == "prefill":
            for new in output.scheduled_new_reqs:
                req = self._request_states[new.req_id].request
                if ticket_for(req):
                    self.connector.update_state_after_alloc(
                        req, self._kv_cache_manager.get_blocks(new.req_id), 0
                    )
                    self._dirty = True
        return output

    def _release_finished_request(self, state):
        req = state.request
        rid = req.request_id
        if not req.is_finished() or state.num_in_flight_spans:
            return
        if rid in self._sending:
            # Keep KV pages leased, but free the model runner's request slot.
            if state.known_to_worker:
                self._req_ids_to_remove_from_worker.add(rid)
                state.known_to_worker = False
            return
        receive = self._receives.get(rid)
        if receive is not None and receive.pages is not None:
            return
        self._receives.pop(rid, None)
        if req.kv_transfer_params:
            if receive is not None and not confirm_receipt(self.root, receive.proof, claim=False):
                # No READ was submitted. A notification using an obsolete registration
                # is unsafe too. Let P retire its native lease on expiry.
                self._native_scheduler._stop_heartbeat(rid)
            else:
                # The pinned scheduler queues the request itself for an empty-block
                # cleanup notification. Its metadata must survive until the next tick.
                cleanup = copy(req)
                cleanup.kv_transfer_params = dict(req.kv_transfer_params)
                self.connector.request_finished_all_groups(
                    cleanup, self._kv_cache_manager.get_block_ids(rid)
                )
            req.kv_transfer_params = None
            self._dirty = True
        super()._release_finished_request(state)

    def update_from_output(self, scheduler_output, model_runner_output):
        reply = model_runner_output.kv_connector_output
        if reply is not None:
            self.connector.update_connector_output(reply)
            for receive in self._receives.values():
                if receive.pages and not receive.pages.isdisjoint(reply.invalid_block_ids):
                    receive.failed = True
            for rid in reply.finished_recving or ():
                received = self._receives.pop(rid, None)
                if received is None or received.pages is None:
                    continue
                state = self._request_states[rid]
                req = state.request
                if not req.is_finished():
                    if rid in reply.failed_recving or received.failed:
                        self._rejected_outputs_by_client[req.client_index].append(
                            self._error(req, "native NIXL read failed")
                        )
                    else:
                        req.num_computed_tokens = req.num_prompt_tokens - 1
                        req.status = RequestStatus.RUNNING
                self._release_finished_request(state)
            for rid in self._sending.intersection(reply.finished_sending or ()):
                self._issuer.retire(rid)
                self._sending.remove(rid)
                self._release_finished_request(self._request_states[rid])
            if reply.kv_connector_stats and not reply.kv_connector_stats.is_empty():
                logger.info(
                    "Inkling NIXL transfer stats %s", json.dumps(reply.kv_connector_stats.data)
                )
        return super().update_from_output(scheduler_output, model_runner_output)

    def has_finished_requests(self):
        return bool(
            self._dirty or self._sending or self._receives or super().has_finished_requests()
        )

    def shutdown(self):
        if self._issuer is not None:
            self._issuer.close()
            self._issuer = None
        self.connector.shutdown()
        super().shutdown()
