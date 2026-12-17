"""vLLM V1 connector entry point for plugin2 Ascend PD transfers.

The class follows ``KVConnectorBase_V1`` so vLLM can construct it through
``KVTransferConfig.kv_connector_module_path``.  Transport-specific state lives in
:mod:`vllm_rlt.kv_transfer.connector` and is created lazily after KV caches exist.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

from .config import PDConfig, validate_ascend_pd_model
from .connector import PDTransferConnector
from .process_group import destroy_pair_process_group, init_pair_process_group


def _canonical_transfer_id(request_id: str) -> str:
    """Strip vLLM's completion request suffix from a client request ID."""
    if not request_id.startswith("cmpl-"):
        return request_id
    body = request_id[5:]
    suffix_start = body.rfind("-")
    if suffix_start <= 0:
        return request_id
    client_suffix_start = body.rfind("-", 0, suffix_start)
    if client_suffix_start <= 0 or not body[client_suffix_start + 1 : suffix_start].isdigit():
        return request_id
    return body[:client_suffix_start]


@dataclass(frozen=True, slots=True)
class PDConnectorMetadata(KVConnectorMetadata):
    """Serializable scheduler-to-worker metadata for one engine step."""

    generation: str | None = None
    operation: str = "progress"
    operations: tuple[dict[str, Any], ...] = ()
    finished_req_ids: tuple[str, ...] = ()


class _CacheView:
    """Small geometry view over the native vLLM KV cache tensors."""

    def __init__(
        self,
        kv_caches: dict[str, Any],
        *,
        layout: str | None = None,
        block_size: int | None = None,
    ) -> None:
        if not kv_caches:
            raise ValueError("PD connector requires at least one KV cache tensor")
        tensors = tuple(kv_caches.values())
        first = tensors[0]
        tensor = first[0] if isinstance(first, (tuple, list)) else first
        self.layers: list[Any] = []
        for layer_tensor in tensors:
            if isinstance(layer_tensor, (tuple, list)):
                if len(layer_tensor) != 2:
                    raise ValueError("PD connector requires key/value cache pairs")
                self.layers.append((layer_tensor[0], layer_tensor[1]))
            elif layer_tensor.dim() >= 1 and layer_tensor.shape[0] == 2:
                self.layers.append((layer_tensor[0], layer_tensor[1]))
            else:
                self.layers.append((layer_tensor, layer_tensor))
        if tensor.dim() >= 1 and tensor.shape[0] == 2:
            self.key_cache = tensor[0]
            self.value_cache = tensor[1]
        else:
            self.key_cache = tensor
            self.value_cache = tensor
        if self.key_cache.dim() < 3:
            raise ValueError("PD connector requires block/layer/token KV dimensions")
        self.device = self.key_cache.device
        self.num_blocks = int(self.key_cache.shape[0])
        if self.key_cache.dim() == 4:
            # Ascend's LBHNC path exposes each layer as [block, token, head,
            # dim], while the explicit HND path uses [block, head, token,
            # dim].  The view is contiguous in both cases, so use the
            # relative token/head extents to preserve the native layout.
            candidates = []
            if block_size is not None:
                if self.key_cache.shape[1] == block_size:
                    candidates.append("NHD")
                if self.key_cache.shape[2] == block_size:
                    candidates.append("HND")
            if len(candidates) == 1:
                inferred = candidates[0]
            elif layout in ("HND", "NHD") and layout in candidates:
                inferred = layout
            else:
                inferred = "NHD" if self.key_cache.shape[1] > self.key_cache.shape[2] else "HND"
            self.layout = inferred
            self.block_size = int(
                self.key_cache.shape[2] if self.layout == "HND" else self.key_cache.shape[1]
            )
        else:
            self.layout = layout or "NHD"
            self.block_size = int(self.key_cache.shape[-1])
        if self.layout not in ("HND", "NHD"):
            raise ValueError(f"unsupported KV cache layout {self.layout!r}")
        self.num_layers = len(self.layers)
        self.storage_depths = 1
        self.fp8_scale = None
        if self.key_cache.dim() == 4:
            element = self.key_cache.element_size()
            self.layer_regions = [
                {
                    "key_ptr": key.data_ptr(),
                    "value_ptr": value.data_ptr(),
                    "block_bytes": key.stride(0) * element,
                    "head_bytes": key.stride(1 if self.layout == "HND" else 2) * element,
                    "token_bytes": key.stride(2 if self.layout == "HND" else 1) * element,
                    "num_heads": int(key.shape[1] if self.layout == "HND" else key.shape[2]),
                    "layout": self.layout,
                }
                for key, value in self.layers
            ]
        else:
            self.layer_regions = None


class AscendHcclConnector(KVConnectorBase_V1):
    """Native vLLM connector facade for the generation-aware HCCL transport."""

    prefer_cross_layer_blocks = True

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self.vllm_config = vllm_config
        self._pd_config = PDConfig.from_additional_config(vllm_config.additional_config)
        if self._pd_config is None and vllm_config.kv_transfer_config is not None:
            self._pd_config = PDConfig.from_additional_config(
                vllm_config.kv_transfer_config.kv_connector_extra_config
            )
        if self._pd_config is None:
            raise ValueError("AscendHcclConnector requires rlt_pd=true")
        if self._pd_config.device_type != "npu":
            raise ValueError("AscendHcclConnector requires rlt_pd_device_type=npu")
        validate_ascend_pd_model(vllm_config, self._pd_config)
        self._kv_caches: dict[str, Any] = {}
        self._pd: PDTransferConnector | None = None
        self._metadata: PDConnectorMetadata | None = None
        self._finished_sends: set[str] = set()
        self._finished_receives: set[str] = set()
        self._load_errors: set[int] = set()
        self._handshake_metadata: dict[Any, Any] = {}
        self._applied_operations: set[str] = set()
        self._source_operations: dict[str, dict[str, Any]] = {}
        self._queued_sources: set[str] = set()
        self._delayed_requests: set[str] = set()
        self._outgoing_requests: set[str] = set()
        self._request_operations: dict[str, dict[str, Any]] = {}
        self._request_transfer_ids: dict[str, str] = {}
        self._transfer_request_ids: dict[str, str] = {}
        self._prefill_ready: set[str] = set()
        self._pair_process_group: Any | None = None
        self._standalone_pair = False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any) -> str | None:
        return "HND"

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self._kv_caches = dict(kv_caches)
        if self.role is not KVConnectorRole.WORKER:
            return
        if self._pd is not None:
            return
        import torch.distributed as dist

        cache = _CacheView(
            self._kv_caches,
            layout=self.get_required_kvcache_layout(self.vllm_config) or "HND",
            block_size=self.vllm_config.cache_config.block_size,
        )
        role_name = self._pd_config.role
        if role_name is None:
            raise ValueError("Ascend HCCL PD requires rlt_pd_role for independent services")
        use_default_group = dist.is_initialized() and (
            dist.get_world_size()
            == len(self._pd_config.prefill_devices) + len(self._pd_config.decode_devices)
        )
        if use_default_group:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            pair_rank = 0 if role_name == "prefill" else 1
            process_group = None
            prefill_world_size = len(self._pd_config.prefill_devices)
        else:
            self._standalone_pair = True
            pair_rank = 0 if role_name == "prefill" else 1
            self._pair_process_group = init_pair_process_group(
                self._pd_config.master_addr,
                self._pd_config.master_port + self._pd_config.pair_index,
                pair_rank,
                timeout=self._pd_config.startup_timeout,
                group_name=f"rlt-pd-{self._pd_config.pair_index}",
            )
            rank = pair_rank
            world_size = 2
            process_group = self._pair_process_group
            prefill_world_size = 1
        hidden = None
        from .transport import HcclTransport

        transport = HcclTransport(
            f"rlt-{rank}",
            cache,
            hidden,
            self._pd_config,
            rank=rank,
            world_size=world_size,
            prefill_world_size=prefill_world_size,
            dist=dist,
            process_group=process_group,
        )
        peer_rank = (
            1 - pair_rank
            if process_group is not None
            else (
                rank + len(self._pd_config.prefill_devices)
                if rank < len(self._pd_config.prefill_devices)
                else rank - len(self._pd_config.prefill_devices)
            )
        )
        peer_info = dict(transport.info, agent=f"rlt-{peer_rank}", rank=peer_rank)
        transport.connect(peer_info)
        self._pd = PDTransferConnector(
            transport,
            cache,
            hidden,
            self._pd_config,
            role=role_name,
            max_slots=(
                self._pd_config.max_receiving_requests + self._pd_config.max_draining_requests + 1
            ),
            on_event=self._on_event,
        )

    def _on_event(self, kind: str, **fields: Any) -> None:
        if kind == "received":
            self._finished_receives.add(fields["tid"])
        elif kind == "released" and fields.get("role") == "prefill":
            self._finished_sends.add(fields["tid"])
        if kind == "released":
            tid = fields["tid"]
            self._applied_operations.discard(tid)
            self._source_operations.pop(tid, None)
            self._queued_sources.discard(tid)
            self._outgoing_requests.discard(tid)
            self._prefill_ready.discard(tid)

    def mark_prefill_ready(self, request_ids: set[str]) -> None:
        """Allow source submission after the model's final loop pass."""
        for request_id in request_ids:
            self._prefill_ready.add(self._request_transfer_ids.get(request_id, request_id))

    def bind_connector_metadata(self, connector_metadata: Any) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._metadata = connector_metadata
        if self._pd is not None and self._pd.role == "prefill":
            peer = f"rlt-{1 - self._pd.transport.rank}"
            for operation in getattr(connector_metadata, "operations", ()):
                transfer_id = _canonical_transfer_id(operation["tid"])
                request_id = operation.get("request_id")
                if isinstance(request_id, str) and request_id:
                    self._request_transfer_ids[request_id] = transfer_id
                    self._transfer_request_ids[transfer_id] = request_id
                self._source_operations[transfer_id] = {
                    **operation,
                    "tid": transfer_id,
                    "peer": peer,
                    "tables": tuple(tuple(table) for table in operation["tables"]),
                }
        elif self._pd is not None and self._pd.role == "decode":
            for operation in getattr(connector_metadata, "operations", ()):
                transfer_id = _canonical_transfer_id(operation["tid"])
                request_id = operation.get("request_id")
                if isinstance(request_id, str) and request_id:
                    self._request_transfer_ids[request_id] = transfer_id
                    self._transfer_request_ids[transfer_id] = request_id

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        self._metadata = None

    def set_xfer_handshake_metadata(self, metadata: dict[int, Any]) -> None:
        """Connect the paired HCCL peer after vLLM's worker handshake."""

        self._handshake_metadata = dict(metadata)
        if self._pd is None:
            return
        for peer in metadata.values():
            if isinstance(peer, dict) and "info" in peer:
                self._pd.transport.connect(peer["info"])

    def handle_control(self, message: dict[str, Any]) -> bool:
        """Apply a reserve/receive/commit/cancel control message."""

        if self._pd is None:
            raise RuntimeError("HCCL connector has not registered KV caches")
        return self._pd.command(message)

    def progress(self) -> None:
        if self._pd is not None:
            self._pd.progress()

    def _apply_metadata(self) -> None:
        if self._pd is None or self._metadata is None:
            return
        rank = self._pd.transport.rank
        if self._standalone_pair:
            peer_rank = 1 - rank
        else:
            prefill_count = len(self._pd_config.prefill_devices)
            peer_rank = rank + prefill_count if rank < prefill_count else rank - prefill_count
        peer = f"rlt-{peer_rank}"
        for operation in self._metadata.operations:
            tid = operation["tid"]
            tid = _canonical_transfer_id(tid)
            if tid in self._applied_operations:
                continue
            tables = tuple(tuple(table) for table in operation["tables"])
            if self._pd.role == "decode":
                self._pd.reserve_destination(
                    tid,
                    peer=peer,
                    target_tables=tables,
                    target_slot=int(operation.get("target_slot", 0)),
                    start=0,
                    end=int(operation["end"]),
                    final=False,
                )
                self._pd.transport.arm_receive(tid, peer)
            else:
                self._source_operations[tid] = {
                    **operation,
                    "tid": tid,
                    "peer": peer,
                    "tables": tables,
                }
            self._applied_operations.add(tid)

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        scheduler_output = kwargs.get("scheduler_output")
        if self._pd is not None and self._pd.role == "prefill" and scheduler_output is not None:
            for request in getattr(scheduler_output, "scheduled_new_reqs", ()):
                request_id = request.req_id
                if request_id in self._source_operations:
                    continue
                tables = tuple(tuple(table) for table in request.block_ids)
                tokens = tuple(request.prompt_token_ids or ())
                if tables and tokens:
                    self._source_operations[request_id] = {
                        "peer": f"rlt-{1 - self._pd.transport.rank}",
                        "tables": tables,
                        "end": len(tokens),
                        "target_slot": 0,
                    }
        del forward_context
        self._apply_metadata()
        if self._pd is not None:
            self._pd.progress()

    def wait_for_layer_load(self, layer_name: str) -> None:
        del layer_name
        if self._pd is not None:
            self._pd.progress()

    def save_kv_layer(
        self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any
    ) -> None:
        del layer_name, kv_layer, attn_metadata, kwargs
        if self._pd is not None:
            self._pd.progress()

    def wait_for_save(self) -> None:
        if self._pd is not None and self._pd.role == "prefill":
            ready = self._prefill_ready.intersection(self._source_operations)
            if ready:
                import torch

                torch.npu.synchronize()
                for tid in ready:
                    self._queue_source_if_ready(tid, self._source_operations[tid])
        if self._pd is not None:
            self._pd.progress()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        if self._pd is not None and self._pd.role == "decode":
            for request_id in finished_req_ids:
                transfer_id = self._request_transfer_ids.get(request_id, request_id)
                transfer = self._pd.transfers.get(transfer_id)
                if transfer is not None and transfer.ready:
                    self._pd.finish_destination(transfer_id)
        sends = {
            self._transfer_request_ids.get(request_id, request_id)
            for request_id in self._finished_sends
        }
        receives = {
            self._transfer_request_ids.get(request_id, request_id)
            for request_id in self._finished_receives
        }
        self._finished_sends = set()
        self._finished_receives = set()
        return sends, receives

    def get_block_ids_with_load_errors(self) -> set[int]:
        errors, self._load_errors = self._load_errors, set()
        return errors

    def shutdown(self) -> None:
        if self._pd is not None:
            self._pd.close()
            self._pd = None
        if self._pair_process_group is not None:
            destroy_pair_process_group(self._pair_process_group)
            self._pair_process_group = None

    def get_handshake_metadata(self) -> dict[str, Any] | None:
        return None if self._pd is None else self._pd.startup_info()

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int, bool]:
        if self._scheduler_is_prefill():
            return 0, False
        params = getattr(request, "kv_transfer_params", None) or {}
        if not params.get("do_remote_prefill"):
            return 0, False
        prompt_tokens = getattr(request, "num_prompt_tokens", None)
        if prompt_tokens is None:
            prompt_tokens = len(getattr(request, "prompt_token_ids", ()) or ())
        remote_tokens = int(params.get("remote_num_tokens") or prompt_tokens)
        transfer_id = str(
            params.get("transfer_id") or params.get("remote_request_id") or request.request_id
        )
        self._request_transfer_ids[request.request_id] = transfer_id
        self._transfer_request_ids[transfer_id] = request.request_id
        return max(0, min(remote_tokens, int(prompt_tokens)) - num_computed_tokens), True

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        if num_external_tokens <= 0:
            return
        request_id = request.request_id
        params = getattr(request, "kv_transfer_params", None) or {}
        transfer_id = str(
            params.get("transfer_id") or params.get("remote_request_id") or request_id
        )
        self._request_transfer_ids[request_id] = transfer_id
        self._transfer_request_ids[transfer_id] = request_id
        self._request_operations[request_id] = {
            "tables": tuple(tuple(table) for table in blocks.get_block_ids()),
            "end": int(num_external_tokens),
        }

    def build_connector_meta(self, scheduler_output: Any) -> PDConnectorMetadata:
        operations = []
        for request in getattr(scheduler_output, "scheduled_new_reqs", ()):
            tokens = tuple(request.prompt_token_ids or ())
            tables = tuple(tuple(table) for table in request.block_ids)
            saved = self._request_operations.get(request.req_id)
            params = getattr(request, "kv_transfer_params", None) or {}
            transfer_id = self._request_transfer_ids.get(
                request.req_id,
                str(
                    params.get("transfer_id")
                    or params.get("remote_request_id")
                    or _canonical_transfer_id(request.req_id)
                ),
            )
            if saved is not None:
                tables = saved["tables"]
            if tokens and tables:
                operations.append(
                    {
                        "kind": "transfer",
                        "tid": transfer_id,
                        "request_id": request.req_id,
                        "tables": tables,
                        "end": int(saved["end"] if saved is not None else len(tokens)),
                        "target_slot": 0,
                    }
                )
                if self._scheduler_is_prefill():
                    self._outgoing_requests.add(request.req_id)
        metadata = PDConnectorMetadata(
            operations=tuple(operations),
            finished_req_ids=tuple(getattr(scheduler_output, "finished_req_ids", ())),
        )
        self._metadata = metadata
        return metadata

    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        transfer_id = self._request_transfer_ids.get(request.request_id, request.request_id)
        if self.role is KVConnectorRole.SCHEDULER and request.request_id in self._outgoing_requests:
            self._delayed_requests.add(request.request_id)
            return True, {"tid": transfer_id}
        return False, None

    def update_connector_output(self, connector_output: Any) -> None:
        for request_id in connector_output.finished_sending or ():
            self._delayed_requests.discard(request_id)

    def delayed_requests(self) -> set[str]:
        return set(self._delayed_requests)

    def _scheduler_is_prefill(self) -> bool:
        if self._pd_config.role is not None:
            return self._pd_config.role == "prefill"
        rank_text = os.environ.get("RANK")
        if rank_text is None:
            return False
        try:
            return int(rank_text) < len(self._pd_config.prefill_devices)
        except ValueError:
            return False

    def _queue_source_if_ready(self, tid: str, operation: dict[str, Any]) -> None:
        if self._pd is None or self._pd.role != "prefill" or tid in self._queued_sources:
            return
        self._pd.queue_source(
            tid,
            peer=operation["peer"],
            source_tables=operation["tables"],
            target_tables=operation["tables"],
            target_slot=int(operation.get("target_slot", 0)),
            start=0,
            end=int(operation["end"]),
            final=False,
        )
        self._queued_sources.add(tid)

    def get_kv_connector_stats(self) -> dict[str, Any] | None:
        return None if self._pd is None else self._pd.transport.transfer_stats


HcclConnector = AscendHcclConnector
