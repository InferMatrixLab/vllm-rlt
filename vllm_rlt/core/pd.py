"""Single-host, synchronous Inkling handoff at a completed prompt boundary."""

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.request import RequestStatus

from vllm_rlt.core.kv_reservation import commit_reservation
from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.core.scheduler import LoopScheduler


def ticket_for(request):
    return (request.sampling_params.extra_args or {}).get("rlt_pd_ticket")


def history_key(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


@dataclass
class CacheHandoff:
    ticket: str
    history: str
    length: int
    blocks: tuple[list[int], ...]
    store: bool


class InklingHandoffScheduler(LoopScheduler):
    """P samples once. D starts with prompt + that token at the imported frontier."""

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.root = Path(os.environ["RLT_PD_ROOT"])
        self.role = os.environ["RLT_PD_ROLE"]
        text = vllm_config.model_config.hf_text_config
        if (
            self.role not in {"prefill", "decode"}
            or not self.root.is_dir()
            or not vllm_config.model_config.enforce_eager
            or vllm_config.scheduler_config.async_scheduling
            or vllm_config.cache_config.enable_prefix_caching
            or self.self_speculation
            or self.decode_pipeline
            or self.layout.num_loops != 3
            or getattr(text, "loop_share_cache", True)
            or (
                getattr(text, "num_hidden_layers", 0),
                getattr(text, "hidden_size", 0),
                getattr(text, "loop_core_layers", None),
            )
            != (24, 2304, range(6, 18))
            or self.tp_size not in (1, 2)
            or vllm_config.parallel_config.world_size != self.tp_size
            or vllm_config.parallel_config.data_parallel_size != 1
            or vllm_config.parallel_config.decode_context_parallel_size != 1
        ):
            raise ValueError("Inkling PD requires synchronous eager Mini VarLoop TP1/TP2")

    def _validate_request(self, request):
        super()._validate_request(request)
        ticket = ticket_for(request)
        if ticket is None:
            return  # Colocated control on the same instance.
        try:
            if not isinstance(ticket, str) or UUID(ticket).hex != ticket:
                raise ValueError
        except (TypeError, ValueError):
            raise VLLMValidationError("invalid Inkling handoff ticket") from None
        directory = self.root / ticket
        if not directory.is_dir() or directory.is_symlink():
            raise VLLMValidationError("unknown Inkling handoff ticket")
        if (
            request.sampling_params.temperature != 0
            or request.loop_params.target_loops not in (None, 3)
            or request.loop_params.exit_threshold is not None
            or request.loop_params.min_loops is not None
            or request.loop_params.max_loops is not None
        ):
            raise VLLMValidationError("handoff requires greedy full-depth decode")
        ids = request.prompt_token_ids
        if self.role == "prefill":
            if request.max_tokens != 1:
                raise VLLMValidationError("prefill must sample exactly one token")
        else:
            if len(ids) < 2:
                raise VLLMValidationError("missing sampled prefill token")
            self._check_receipt(request, directory, ids)

        try:
            (directory / self.role).touch(exist_ok=False)
        except OSError:
            raise VLLMValidationError("handoff ticket is closed or already claimed") from None

    def _check_receipt(self, request, directory, ids):
        raise NotImplementedError


class InklingPDScheduler(InklingHandoffScheduler):
    """The blocking tmpfs reference backend."""

    def __init__(self, vllm_config, *args, **kwargs):
        if vllm_config.kv_transfer_config is not None:
            raise ValueError("tmpfs scheduler requires kv_transfer_config to be unset")
        super().__init__(vllm_config, *args, **kwargs)

    def _check_receipt(self, request, directory, ids):
        if not (directory / f"sample-{history_key(ids)}").is_file() or not all(
            (directory / f"{history_key(ids[:-1])}.{rank}.safetensors").is_file()
            for rank in range(self.tp_size)
        ):
            raise VLLMValidationError("incomplete or incompatible Inkling handoff")

    def _commit_tokens(self, request, tokens, grouped, *, logprobs):
        ticket = ticket_for(request)
        if self.role == "prefill" and ticket is not None:
            digest = history_key([*request.prompt_token_ids, tokens[0]])
            try:
                (self.root / ticket / f"sample-{digest}").touch(exist_ok=False)
            except OSError:
                request.status = RequestStatus.FINISHED_ERROR
                grouped[request.client_index].append(
                    EngineCoreOutput(
                        request.request_id,
                        [],
                        finish_reason=FinishReason.ERROR,
                        error=RequestError(
                            code="handoff_failed", message="Cannot publish prefill receipt"
                        ),
                    )
                )
                return
        super()._commit_tokens(request, tokens, grouped, logprobs=logprobs)

    def _reserve_span(self, state, budget, selected, *, allow_preemption=True):
        req = state.request
        if (
            self.role == "decode"
            and ticket_for(req) is not None
            and not state.known_to_worker
            and not state.spans
            and req.num_computed_tokens == 0
            and req.num_preemptions == 0
        ):
            count = req.num_prompt_tokens - 1
            work = self._plan_entry_span(state, budget, count, None)
            if work is None:
                return None
            kv = self._kv_cache_manager
            blocks = kv.allocate_slots(
                req, 1, num_external_computed_tokens=count, delay_cache_blocks=True
            )
            if blocks is None:
                return None
            commit_reservation(kv, state, work, blocks, count)
            self._num_active_prefill_spans += work.prefill
            return work
        return super()._reserve_span(state, budget, selected, allow_preemption=allow_preemption)

    def schedule(self, throttle_prefills=False):
        output = super().schedule(throttle_prefills)
        new = {r.req_id for r in output.scheduled_new_reqs}
        for span in output.spans:
            req = self._request_states[span.request_id].request
            if ticket_for(req) is None:
                continue
            store = self.role == "prefill"
            length = req.num_prompt_tokens if store else req.num_prompt_tokens - 1
            if store:
                if output.op != LoopOp.CODA or span.token_end != length:
                    continue
            elif span.request_id not in new or span.token_start != length:
                continue
            assert req.prompt_token_ids is not None
            output.handoffs.append(
                CacheHandoff(
                    ticket_for(req),
                    history_key(req.prompt_token_ids[:length]),
                    length,
                    self._kv_cache_manager.get_block_ids(req.request_id),
                    store,
                )
            )
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if getattr(model_runner_output, "handoff_failed", False):
            # No rank may launch a forward on partially imported pages. Fail the
            # scheduled batch as a unit and let normal terminal cleanup retire it.
            for rid in scheduler_output.num_scheduled_tokens:
                state = self._request_states.get(rid)
                if state is None or state.request.is_finished():
                    continue
                state.request.status = RequestStatus.FINISHED_ERROR
                self._rejected_outputs_by_client[state.request.client_index].append(
                    EngineCoreOutput(
                        rid,
                        [],
                        finish_reason=FinishReason.ERROR,
                        error=RequestError(
                            code="handoff_failed", message="Inkling cache transfer failed"
                        ),
                    )
                )
        return super().update_from_output(scheduler_output, model_runner_output)
