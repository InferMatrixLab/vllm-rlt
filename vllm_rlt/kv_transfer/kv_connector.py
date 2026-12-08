"""vLLM V1 connector entry point for plugin2 Ascend PD transfers.

The class follows ``KVConnectorBase_V1`` so vLLM can construct it through
``KVTransferConfig.kv_connector_module_path``.  Transport-specific state lives in
:mod:`vllm_rlt.kv_transfer.connector` and is created lazily after KV caches exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1, KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
except ImportError:  # Importing the module remains possible for CPU contract tests.

    class KVConnectorBase_V1:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class KVConnectorMetadata:  # type: ignore[no-redef]
        pass

    class KVConnectorRole:  # type: ignore[no-redef]
        WORKER = "worker"
        SCHEDULER = "scheduler"


from .config import PDConfig, validate_ascend_pd_model
from .connector import PDTransferConnector


@dataclass(frozen=True, slots=True)
class PDConnectorMetadata(KVConnectorMetadata):
    """Serializable scheduler-to-worker metadata for one engine step."""

    generation: str | None = None
    operation: str = "progress"


class _CacheView:
    """Small geometry view over the native vLLM KV cache tensors."""

    def __init__(self, kv_caches: dict[str, Any]) -> None:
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
        self.layout = "HND" if self.key_cache.dim() == 4 else "NHD"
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
        tensor = next(iter(kv_caches.values()))
        hidden_size = int(tensor.shape[-1])
    tensor = next(iter(kv_caches.values()))
    return torch.empty((slots, hidden_size), dtype=tensor.dtype, device=tensor.device)


class AscendHcclConnector(KVConnectorBase_V1):
    """Native vLLM connector facade for the generation-aware HCCL transport."""

    prefer_cross_layer_blocks = True

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self.vllm_config = vllm_config
        self.role = role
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

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any) -> str | None:
        return "HND"

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self._kv_caches = dict(kv_caches)
        if self.role is not KVConnectorRole.WORKER and str(self.role).lower() not in (
            "worker",
            "kv_worker",
        ):
            return
        if self._pd is not None:
            return
        import torch.distributed as dist

        if not dist.is_initialized() or not dist.is_hccl_available():
            raise RuntimeError("AscendHcclConnector requires an initialized HCCL process group")
        cache = _CacheView(self._kv_caches)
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

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        del forward_context, kwargs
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
        if self._pd is not None:
            self._pd.progress()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        del finished_req_ids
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
        del request, num_computed_tokens
        return 0, False

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        del request, blocks, num_external_tokens

    def build_connector_meta(self, scheduler_output: Any) -> PDConnectorMetadata:
        del scheduler_output
        metadata = PDConnectorMetadata()
        self._metadata = metadata
        return metadata

    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        del request, block_ids
        return False, None

    def update_connector_output(self, connector_output: Any) -> None:
        del connector_output

    def get_kv_connector_stats(self) -> dict[str, Any] | None:
        return None if self._pd is None else self._pd.transport.transfer_stats


HcclConnector = AscendHcclConnector
