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


@dataclass(frozen=True, slots=True)
class PDConnectorMetadata(KVConnectorMetadata):
    """Serializable scheduler-to-worker metadata for one engine step."""

    generation: str | None = None
    operation: str = "progress"
    operations: tuple[dict[str, Any], ...] = ()
    finished_req_ids: tuple[str, ...] = ()


class _CacheView:
    """Small geometry view over the native vLLM KV cache tensors."""

    def __init__(self, kv_caches: dict[str, Any], *, layout: str | None = None) -> None:
        if not kv_caches:
            raise ValueError("PD connector requires at least one KV cache tensor")
        tensors = tuple(kv_caches.values())
        tensor = tensors[0]
        self.layers: list[Any] = []
        for layer_tensor in tensors:
            if layer_tensor.dim() >= 1 and layer_tensor.shape[0] == 2:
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
        self.block_size = (
            int(self.key_cache.shape[2])
            if self.key_cache.dim() == 4
            else int(self.key_cache.shape[-1])
        )
        self.layout = layout or ("HND" if self.key_cache.dim() == 4 else "NHD")
        if self.layout not in ("HND", "NHD"):
            raise ValueError(f"unsupported KV cache layout {self.layout!r}")
        if self.key_cache.dim() == 4 and self.layout != "HND":
            raise ValueError("Ascend HCCL PD currently requires HND KV cache layout")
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
                    "head_bytes": key.stride(1) * element,
                    "token_bytes": key.stride(2) * element,
                    "num_heads": int(key.shape[1]),
                    "layout": self.layout,
                }
                for key, value in self.layers
            ]
        else:
            self.layer_regions = None


def _hidden_buffer(vllm_config: Any, kv_caches: dict[str, Any], slots: int):
    import torch

    model_config = getattr(vllm_config, "model_config", None)
    hidden_size = None
    for candidate in (
        model_config,
        getattr(model_config, "hf_text_config", None),
        getattr(model_config, "hf_config", None),
        getattr(getattr(model_config, "hf_config", None), "text_config", None),
    ):
        if candidate is not None and getattr(candidate, "hidden_size", None) is not None:
            hidden_size = int(candidate.hidden_size)
            break
    if hidden_size is None:
        raise ValueError("Ascend HCCL PD requires model hidden_size for hidden-state transfer")
    tensor = next(iter(kv_caches.values()))
    return torch.empty((slots, hidden_size), dtype=tensor.dtype, device=tensor.device)


class AscendHcclConnector(KVConnectorBase_V1):
    """Native vLLM connector facade for the generation-aware HCCL transport."""

    prefer_cross_layer_blocks = True

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None) -> None:
        # Lightweight CPU contract fixtures from older vLLM releases do not
        # carry the field required by KVConnectorBase_V1. Real VllmConfig
        # instances always provide it through the KV transfer configuration.
        if not hasattr(vllm_config, "kv_transfer_config"):
            from types import SimpleNamespace

            vllm_config.kv_transfer_config = SimpleNamespace(is_kv_producer=False)
        super().__init__(vllm_config, role, kv_cache_config)
        self.vllm_config = vllm_config
        self._pd_config = PDConfig.from_additional_config(vllm_config.additional_config)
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
        self._pending_hidden: dict[str, Any] = {}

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

        if not dist.is_initialized() or not dist.is_hccl_available():
            raise RuntimeError("AscendHcclConnector requires an initialized HCCL process group")
        cache = _CacheView(
            self._kv_caches,
            layout=self.get_required_kvcache_layout(self.vllm_config) or "HND",
        )
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        hidden = _hidden_buffer(
            self.vllm_config,
            self._kv_caches,
            self._pd_config.max_receiving_requests + self._pd_config.max_draining_requests + 1,
        )
        from .transport import HcclTransport

        transport = HcclTransport(
            f"rlt-{rank}",
            cache,
            hidden,
            self._pd_config,
            rank=rank,
            world_size=world_size,
            prefill_world_size=len(self._pd_config.prefill_devices),
            dist=dist,
        )
        peer_rank = rank + len(self._pd_config.prefill_devices)
        if rank >= len(self._pd_config.prefill_devices):
            peer_rank = rank - len(self._pd_config.prefill_devices)
        peer_info = dict(transport.info, agent=f"rlt-{peer_rank}", rank=peer_rank)
        transport.connect(peer_info)
        role_name = "prefill" if rank < len(self._pd_config.prefill_devices) else "decode"
        self._pd = PDTransferConnector(
            transport,
            cache,
            hidden,
            self._pd_config,
            role=role_name,
            max_slots=hidden.shape[0],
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
            self._pending_hidden.pop(tid, None)
            self._outgoing_requests.discard(tid)

    def bind_connector_metadata(self, connector_metadata: Any) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._metadata = connector_metadata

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
        prefill_count = len(self._pd_config.prefill_devices)
        peer = f"rlt-{rank + prefill_count if rank < prefill_count else rank - prefill_count}"
        for operation in self._metadata.operations:
            tid = operation["tid"]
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
                    final=True,
                )
                self._pd.transport.arm_receive(tid, peer)
            else:
                self._source_operations[tid] = {
                    **operation,
                    "peer": peer,
                    "tables": tables,
                }
            self._applied_operations.add(tid)

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        del forward_context, kwargs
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
            for tid, operation in self._source_operations.items():
                self._queue_source_if_ready(tid, operation)
        if self._pd is not None:
            self._pd.progress()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        if self._pd is not None and self._pd.role == "decode":
            for request_id in finished_req_ids:
                transfer = self._pd.transfers.get(request_id)
                if transfer is not None and transfer.ready:
                    self._pd.finish_destination(request_id)
        sends, receives = self._finished_sends, self._finished_receives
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

    def get_handshake_metadata(self) -> dict[str, Any] | None:
        return None if self._pd is None else self._pd.startup_info()

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int, bool]:
        if self._scheduler_is_prefill():
            return 0, False
        prompt_tokens = getattr(request, "num_prompt_tokens", None)
        if prompt_tokens is None:
            prompt_tokens = len(getattr(request, "prompt_token_ids", ()) or ())
        return max(0, int(prompt_tokens) - num_computed_tokens), True

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        del request, blocks, num_external_tokens

    def build_connector_meta(self, scheduler_output: Any) -> PDConnectorMetadata:
        operations = []
        for request in getattr(scheduler_output, "scheduled_new_reqs", ()):
            tokens = tuple(request.prompt_token_ids or ())
            tables = tuple(tuple(table) for table in request.block_ids)
            if tokens and tables:
                operations.append(
                    {
                        "kind": "transfer",
                        "tid": request.req_id,
                        "tables": tables,
                        "end": len(tokens),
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
        if (
            self.role is KVConnectorRole.SCHEDULER
        ) and request.request_id in self._outgoing_requests:
            self._delayed_requests.add(request.request_id)
            return True, {"tid": request.request_id}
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

    def record_hidden_states(self, hidden_states: Any, request_ids: Any) -> None:
        """Record final-row candidates before ``wait_for_save`` queues source data."""

        if self._pd is None or self._pd.role != "prefill":
            return
        for row, request_id in enumerate(request_ids):
            if request_id in self._source_operations:
                self._pending_hidden[request_id] = hidden_states[row]
                self._queue_source_if_ready(request_id, self._source_operations[request_id])

    def _queue_source_if_ready(self, tid: str, operation: dict[str, Any]) -> None:
        if self._pd is None or self._pd.role != "prefill" or tid in self._queued_sources:
            return
        hidden_state = self._pending_hidden.get(tid)
        if hidden_state is None:
            return
        self._pd.queue_source(
            tid,
            peer=operation["peer"],
            source_tables=operation["tables"],
            target_tables=operation["tables"],
            target_slot=int(operation.get("target_slot", 0)),
            start=0,
            end=int(operation["end"]),
            final=True,
        )
        self._pd.copy_hidden(tid, self._pending_hidden.pop(tid))
        self._queued_sources.add(tid)
        self._pd.progress()

    def get_kv_connector_stats(self) -> dict[str, Any] | None:
        return None if self._pd is None else self._pd.transport.transfer_stats


HcclConnector = AscendHcclConnector
