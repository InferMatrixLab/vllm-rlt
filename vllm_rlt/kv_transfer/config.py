"""Validated settings for the plugin2 Ascend PD transport."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


def _parse_devices(value: object, name: str) -> tuple[int, ...]:
    if isinstance(value, str):
        try:
            value = tuple(int(part.strip()) for part in value.split(",") if part.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must contain integer device indices") from exc
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of device indices")
    devices = tuple(value)
    if not devices or any(type(device) is not int or device < 0 for device in devices):
        raise ValueError(f"{name} must contain nonnegative integer device indices")
    if len(set(devices)) != len(devices):
        raise ValueError(f"{name} must not contain duplicate device indices")
    return devices


@dataclass(frozen=True, slots=True)
class PDConfig:
    """The transport contract shared by all workers in one PD deployment."""

    prefill_devices: tuple[int, ...] = (0,)
    decode_devices: tuple[int, ...] = (1,)
    device_type: str = "npu"
    backend: str = "HCCL"
    role: str | None = None
    transfer_chunk_bytes: int = 256 * 1024**2
    max_inflight_bytes: int = 2 * 1024**3
    max_transfer_descriptors: int = 256
    max_control_messages: int = 32
    max_pending_requests: int = 256
    max_receiving_requests: int = 32
    max_draining_requests: int = 8
    startup_timeout: float = 300.0
    request_timeout: float = 300.0
    shutdown_timeout: float = 30.0
    master_addr: str = "127.0.0.1"
    master_port: int = 29600
    pair_index: int = 0

    def __post_init__(self) -> None:
        prefill = _parse_devices(self.prefill_devices, "prefill_devices")
        decode = _parse_devices(self.decode_devices, "decode_devices")
        if set(prefill) & set(decode):
            raise ValueError("PD prefill and decode devices must be distinct")
        if self.device_type not in ("cuda", "npu"):
            raise ValueError("PD device_type must be cuda or npu")
        if self.role not in (None, "prefill", "decode"):
            raise ValueError("PD role must be prefill, decode, or omitted")
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("PD transport backend must be specified")
        object.__setattr__(self, "prefill_devices", prefill)
        object.__setattr__(self, "decode_devices", decode)
        positive = (
            "max_pending_requests",
            "transfer_chunk_bytes",
            "max_inflight_bytes",
            "max_transfer_descriptors",
            "max_control_messages",
        )
        for name in positive:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_receiving_requests", "max_draining_requests"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.transfer_chunk_bytes > self.max_inflight_bytes:
            raise ValueError("transfer_chunk_bytes exceeds max_inflight_bytes")
        for name in ("startup_timeout", "request_timeout", "shutdown_timeout"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.device_type == "npu" and self.backend.upper() != "HCCL":
            raise ValueError("Ascend PD requires the HCCL backend")
        if self.device_type == "npu" and len(prefill) != len(decode):
            raise ValueError("Ascend HCCL PD requires equal Prefill and Decode pools")
        if not isinstance(self.master_addr, str) or not self.master_addr.strip():
            raise ValueError("master_addr must be a nonempty host name")
        if type(self.master_port) is not int or not 1 <= self.master_port <= 65535:
            raise ValueError("master_port must be a valid TCP port")
        if type(self.pair_index) is not int or not 0 <= self.pair_index < len(prefill):
            raise ValueError("pair_index must identify a configured P/D pair")

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> PDConfig | None:
        """Read ``rlt_pd_*`` values from vLLM's additional configuration."""

        values = dict(config or {})
        enabled = values.pop("rlt_pd", False)
        if type(enabled) is not bool:
            raise ValueError("rlt_pd must be a boolean")
        names = {
            "rlt_pd_prefill_devices": "prefill_devices",
            "rlt_pd_decode_devices": "decode_devices",
            "rlt_pd_device_type": "device_type",
            "rlt_pd_backend": "backend",
            "rlt_pd_role": "role",
            "rlt_pd_transfer_chunk_bytes": "transfer_chunk_bytes",
            "rlt_pd_max_inflight_bytes": "max_inflight_bytes",
            "rlt_pd_max_transfer_descriptors": "max_transfer_descriptors",
            "rlt_pd_max_control_messages": "max_control_messages",
            "rlt_pd_max_pending_requests": "max_pending_requests",
            "rlt_pd_max_receiving_requests": "max_receiving_requests",
            "rlt_pd_max_draining_requests": "max_draining_requests",
            "rlt_pd_startup_timeout": "startup_timeout",
            "rlt_pd_request_timeout": "request_timeout",
            "rlt_pd_shutdown_timeout": "shutdown_timeout",
            "rlt_pd_master_addr": "master_addr",
            "rlt_pd_master_port": "master_port",
            "rlt_pd_pair_index": "pair_index",
        }
        kwargs: dict[str, object] = {}
        for key, value in values.items():
            if not key.startswith("rlt_pd_"):
                continue
            target = names.get(key)
            if target is None:
                raise ValueError(f"Unknown RLT PD option {key!r}")
            kwargs[target] = value
        if not enabled and not kwargs:
            return None
        return cls(**kwargs)


def validate_ascend_pd_model(vllm_config: object, config: PDConfig) -> None:
    """Reject execution combinations without a defined HCCL handoff contract."""

    if config.device_type != "npu":
        return
    model = getattr(vllm_config, "model_config", None)
    cache = getattr(vllm_config, "cache_config", None)
    scheduler = getattr(vllm_config, "scheduler_config", None)
    if getattr(cache, "enable_prefix_caching", False):
        raise ValueError("Ascend HCCL PD does not support prefix caching")
    if getattr(scheduler, "wavefront_chunked_prefill", False):
        raise ValueError("Ascend HCCL PD requires full prefill without wavefront chunking")
    if getattr(scheduler, "chunked_prefill_enabled", False) or getattr(
        scheduler, "enable_chunked_prefill", False
    ):
        raise ValueError("Ascend HCCL PD requires full prefill without chunking")
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("Ascend HCCL PD does not support speculative decoding")
    text_config = getattr(model, "hf_text_config", None)
    hf_config = getattr(model, "hf_config", None)
    model_type = (
        getattr(model, "model_type", None)
        or getattr(text_config, "model_type", None)
        or getattr(hf_config, "model_type", "")
    )
    if "huginn" in str(model_type).lower() or getattr(model, "requires_boundary_kv", False):
        raise ValueError("Ascend HCCL PD does not support Huginn or boundary KV")
    attention_config = getattr(vllm_config, "attention_config", None)
    attention_backend = getattr(attention_config, "backend", None) or getattr(
        vllm_config, "attention_backend", None
    )
    backend_name = getattr(attention_backend, "value", attention_backend)
    if backend_name is not None and str(backend_name).lower() != "ascend_eager":
        raise ValueError("Ascend HCCL PD requires attention_backend=ascend_eager")
