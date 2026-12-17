"""Descriptor geometry and same-host HCCL point-to-point transport.

The transport owns only device buffers and asynchronous communication handles.
Request admission, generation identity and KV validity stay with the connector.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any


def kv_segments(info: dict[str, Any], tables: Any, start: int, end: int):
    """Yield byte ranges for ``[start, end)`` across every KV layer and plane."""

    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("invalid KV range")
    page = info["block_size"]
    if type(page) is not int or page <= 0:
        raise ValueError("invalid KV block size")
    regions = (info, info["scale_region"]) if info.get("scale_region") else (info,)
    tables = tuple(tables)
    for table in tables:
        if end > len(table) * page:
            raise ValueError("KV range exceeds allocation")
        for logical in range(start // page, (end - 1) // page + 1):
            block = table[logical]
            if type(block) is not int or not 0 <= block < info["num_blocks"]:
                raise ValueError("physical block outside registered pool")
            lo = max(start - logical * page, 0)
            hi = min(end - logical * page, page)
            for region in regions:
                layer_regions = region.get("layer_regions")
                if layer_regions:
                    for layer_region in layer_regions:
                        for base in (layer_region["key_ptr"], layer_region["value_ptr"]):
                            address = base + block * layer_region["block_bytes"]
                            if layer_region.get("layout") == "HND":
                                for head in range(layer_region["num_heads"]):
                                    yield (
                                        address
                                        + head * layer_region["head_bytes"]
                                        + lo * layer_region["token_bytes"],
                                        (hi - lo) * layer_region["token_bytes"],
                                        info["device"],
                                    )
                            elif lo == 0 and hi == page:
                                yield address, layer_region["block_bytes"], info["device"]
                            else:
                                yield (
                                    address + lo * layer_region["token_bytes"],
                                    (hi - lo) * layer_region["token_bytes"],
                                    info["device"],
                                )
                    continue
                for base in (region["key_ptr"], region["value_ptr"]):
                    address = base + block * region["block_bytes"]
                    if lo == 0 and hi == page:
                        yield address, region["block_bytes"], info["device"]
                    else:
                        for layer in range(region["num_layers"]):
                            yield (
                                address
                                + layer * region["layer_bytes"]
                                + lo * region["token_bytes"],
                                (hi - lo) * region["token_bytes"],
                                info["device"],
                            )


def coalesce_segments(source: Any, target: Any):
    """Merge adjacent source and target ranges while preserving byte order."""

    current: list[int] | None = None
    for src, dst in zip_longest(source, target):
        if src is None or dst is None or src[1] != dst[1]:
            raise ValueError("incompatible source/target KV geometry")
        if (
            current is not None
            and current[0] + current[2] == src[0]
            and current[1] + current[2] == dst[0]
            and current[3] == src[2]
            and current[4] == dst[2]
        ):
            current[2] += src[1]
            continue
        if current is not None:
            yield tuple(current)
        current = [src[0], dst[0], src[1], src[2], dst[2]]
    if current is not None:
        yield tuple(current)


def partition_segments(
    source: Any,
    target: Any,
    byte_limit: int,
    descriptor_limit: int,
    *,
    coalesce: bool = True,
):
    """Split paired ranges by bytes and descriptors without a staging copy."""

    if type(byte_limit) is not int or byte_limit < 1:
        raise ValueError("byte_limit must be positive")
    if type(descriptor_limit) is not int or descriptor_limit < 1:
        raise ValueError("descriptor_limit must be positive")
    if coalesce:
        pairs = coalesce_segments(source, target)
    else:
        pairs = []
        for src, dst in zip_longest(source, target):
            if src is None or dst is None or src[1] != dst[1]:
                raise ValueError("incompatible source/target KV geometry")
            pairs.append((src[0], dst[0], src[1], src[2], dst[2]))
    local: list[tuple[int, int, Any]] = []
    remote: list[tuple[int, int, Any]] = []
    size = 0
    for src_address, dst_address, length, src_device, dst_device in pairs:
        if type(length) is not int or length < 0:
            raise ValueError("descriptor length must be a nonnegative integer")
        offset = 0
        while offset < length:
            amount = min(length - offset, byte_limit - size)
            local.append((src_address + offset, amount, src_device))
            remote.append((dst_address + offset, amount, dst_device))
            size += amount
            offset += amount
            if size == byte_limit or len(local) == descriptor_limit:
                yield local, remote, size
                local, remote, size = [], [], 0
    if local:
        yield local, remote, size


@dataclass
class Transfer:
    """One submitted communication operation and its ownership lifetime."""

    handle: Any
    transfer_id: str
    sequence: int
    size: int
    submitted: float


def _account(stats: dict[str, dict[str, Any]], transfer_id: str, **fields: Any) -> None:
    entry = stats.setdefault(transfer_id, {"transfer_id": transfer_id})
    for key, value in fields.items():
        if key.endswith("_bytes") or key.endswith("_chunks"):
            entry[key] = entry.get(key, 0) + value
        else:
            entry[key] = value


class HcclTransport:
    """Asynchronous HCCL transport for one rank in a same-host 2P2D group."""

    preserve_segments = True
    serialize_transfers = True

    @staticmethod
    def _tag(transfer_id: str, sequence: int) -> int:
        digest = hashlib.sha256(f"{transfer_id}:{sequence}".encode()).digest()
        return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF

    def __init__(
        self,
        name: str,
        cache: Any,
        hidden: Any | None,
        config: Any,
        *,
        rank: int,
        world_size: int,
        prefill_world_size: int,
        dist: Any | None = None,
        process_group: Any | None = None,
    ) -> None:
        if config.device_type != "npu" or config.backend.upper() != "HCCL":
            raise ValueError("HcclTransport requires an Ascend HCCL PDConfig")
        if dist is None:
            import torch.distributed as dist_module

            dist = dist_module
        if process_group is None and (not dist.is_initialized() or not dist.is_hccl_available()):
            raise RuntimeError("HCCL process group is not initialized")
        if process_group is not None:
            world_size = 2
            prefill_world_size = 1
            rank = int(rank)
        decode_world_size = world_size - prefill_world_size
        if prefill_world_size < 1 or decode_world_size != prefill_world_size:
            raise ValueError("Ascend HCCL PD requires equal nonempty Prefill and Decode pools")
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("HCCL rank is outside the process group")
        self.name = name
        self.cache = cache
        self.hidden = hidden
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.prefill_world_size = prefill_world_size
        self.dist = dist
        self.peers: dict[str, dict[str, Any]] = {}
        self.pair_groups: dict[tuple[int, int], Any] = {}
        self.pair_local_ranks: dict[tuple[int, int], int] = {}
        if process_group is not None:
            pair = (0, 1)
            self.pair_groups[pair] = process_group
            self.pair_local_ranks[pair] = rank
        else:
            for index in range(prefill_world_size):
                pair = (index, prefill_world_size + index)
                group = dist.new_group(ranks=list(pair), backend="hccl")
                if rank in pair:
                    self.pair_groups[pair] = group
                    self.pair_local_ranks[pair] = 0 if rank == pair[0] else 1
        self._warmup_pair_groups()
        self.sends: deque[Transfer] = deque()
        self.receive_plans: dict[tuple[str, int], dict[str, Any]] = {}
        self.receive_started: set[tuple[str, int]] = set()
        self.receives: dict[tuple[str, int], Any] = {}
        self.ack_sends: deque[Transfer] = deque()
        self.ack_receives: dict[str, Any] = {}
        self.start_sends: deque[Transfer] = deque()
        self.start_receives: dict[str, Any] = {}
        self.send_keys: set[tuple[str, int]] = set()
        self.inflight_bytes = 0
        self.bytes_sent = 0
        self.transfers = 0
        self.transfer_seconds = 0.0
        self.transfer_stats: dict[str, dict[str, Any]] = {}
        key = cache.key_cache
        layer_region = (getattr(cache, "layer_regions", None) or [None])[0]
        self.info = {
            "agent": name,
            "rank": rank,
            "world_size": world_size,
            "transport": "HCCL",
            "key_ptr": key.data_ptr(),
            "value_ptr": cache.value_cache.data_ptr(),
            "hidden_ptr": hidden.data_ptr() if hidden is not None else None,
            "hidden_bytes": hidden.stride(0) * hidden.element_size() if hidden is not None else 0,
            "hidden_rows": hidden.shape[0] if hidden is not None else 0,
            "device": str(key.device),
            "num_blocks": cache.num_blocks,
            "block_size": cache.block_size,
            "num_layers": cache.num_layers,
            "depths": cache.storage_depths,
            "block_bytes": (
                layer_region["block_bytes"]
                if layer_region is not None
                else key.stride(0) * key.element_size()
            ),
            "layer_bytes": key.stride(1) * key.element_size(),
            "token_bytes": (
                layer_region["token_bytes"]
                if layer_region is not None
                else key.stride(2) * key.element_size()
            ),
            "kv_dtype": str(key.dtype),
            "fp8_scale": getattr(cache, "fp8_scale", None),
            "scale_region": None,
            "layer_regions": getattr(cache, "layer_regions", None),
        }

    def _warmup_pair_groups(self) -> None:
        import torch

        for pair, group in self.pair_groups.items():
            if self.rank == pair[0]:
                buffer = torch.zeros(1, dtype=torch.uint8, device=self.cache.device)
                operation = self.dist.isend(buffer, dst=pair[1], group=group, tag=pair[1])
            else:
                buffer = torch.empty(1, dtype=torch.uint8, device=self.cache.device)
                operation = self.dist.irecv(buffer, src=pair[0], group=group, tag=pair[1])
            operation.wait()

    @property
    def pending(self) -> list[Any]:
        return (
            list(self.sends)
            + list(self.receive_plans.values())
            + list(self.receives.values())
            + list(self.ack_sends)
            + list(self.ack_receives.values())
            + list(self.start_sends)
            + list(self.start_receives.values())
        )

    def connect(self, peer: dict[str, Any]) -> None:
        for key in (
            "block_size",
            "num_blocks",
            "num_layers",
            "depths",
            "kv_dtype",
        ):
            if peer.get(key) != self.info.get(key):
                raise ValueError(f"PD KV geometry mismatch: {key}")
        if peer.get("fp8_scale") != self.info.get("fp8_scale"):
            raise ValueError("P and D must use the same calibrated FP8 scale")
        local_layers = self.info.get("layer_regions")
        peer_layers = peer.get("layer_regions")
        if (local_layers is None) != (peer_layers is None):
            raise ValueError("PD KV layer geometry mismatch")
        if local_layers is not None and (
            len(local_layers) != len(peer_layers)
            or any(
                (
                    local["block_bytes"],
                    local["head_bytes"],
                    local["token_bytes"],
                    local.get("num_heads"),
                    local.get("layout"),
                )
                != (
                    remote["block_bytes"],
                    remote["head_bytes"],
                    remote["token_bytes"],
                    remote.get("num_heads"),
                    remote.get("layout"),
                )
                for local, remote in zip(local_layers, peer_layers, strict=True)
            )
        ):
            raise ValueError("PD KV layer geometry mismatch")
        if peer.get("world_size") != self.world_size:
            raise ValueError("HCCL world size mismatch")
        peer_rank = peer.get("rank")
        if type(peer_rank) is not int or peer_rank == self.rank:
            raise ValueError("HCCL peer rank is invalid")
        pair = (
            (self.rank, peer_rank)
            if self.rank < self.prefill_world_size
            else (peer_rank, self.rank)
        )
        if pair not in self.pair_groups:
            raise ValueError("HCCL peer is not in a prefill/decode subgroup")
        local_rank = self.pair_local_ranks[pair]
        name = peer.get("agent")
        if not isinstance(name, str) or not name:
            raise ValueError("HCCL peer identity is missing")
        self.peers[name] = dict(
            peer,
            group=self.pair_groups[pair],
            local_rank=local_rank,
            peer_local_rank=1 - local_rank,
        )

    def _address_view(self, address: int, size: int):
        regions = []
        for layer in getattr(self.cache, "layers", ()):
            if isinstance(layer, tuple):
                regions.extend(layer)
            else:
                regions.append(layer)
        if not regions:
            regions.extend((self.cache.key_cache, self.cache.value_cache))
        if self.hidden is not None:
            regions.append(self.hidden)
        for tensor in regions:
            base = tensor.data_ptr()
            # KV cache tensors can contain padding between physical blocks.
            # Flattening a non-contiguous byte view with ``reshape`` would
            # copy logical elements and break address-based descriptors.
            element = tensor.element_size()
            storage_span = (
                sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) + 1
            ) * element
            offset = int(address) - base
            if 0 <= offset <= storage_span - size:
                byte_tensor = tensor.view(_torch().uint8)
                byte_storage = byte_tensor.as_strided(
                    (storage_span,),
                    (1,),
                    storage_offset=tensor.storage_offset() * element,
                )
                return byte_storage[offset : offset + size]
        raise ValueError("HCCL descriptor is outside local storage")

    def _address_tensor(self, address: int, size: int):
        """Return a writable native-dtype view over an address range."""
        for tensor in self._cache_regions():
            element = tensor.element_size()
            base = tensor.data_ptr()
            offset = int(address) - base
            if (
                0 <= offset
                and offset % element == 0
                and size % element == 0
                and offset + size
                <= (
                    sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
                    + 1
                )
                * element
            ):
                return tensor.as_strided(
                    (size // element,),
                    (1,),
                    storage_offset=tensor.storage_offset() + offset // element,
                )
        raise ValueError("HCCL descriptor is outside local storage")

    def _cache_regions(self):
        regions = []
        for layer in getattr(self.cache, "layers", ()):
            if isinstance(layer, tuple):
                regions.extend(layer)
            else:
                regions.append(layer)
        if not regions:
            regions.extend((self.cache.key_cache, self.cache.value_cache))
        if self.hidden is not None:
            regions.append(self.hidden)
        return regions

    def _copy_to_buffer(self, descriptors: list[tuple[int, int, Any]], size: int):
        torch = _torch()
        buffer = torch.empty(size, dtype=torch.uint8, device=self.cache.device)
        offset = 0
        for address, length, _ in descriptors:
            view = self._address_view(address, int(length))
            buffer[offset : offset + length].copy_(view)
            offset += length
        if offset != size:
            raise ValueError("HCCL source descriptor bytes do not match transfer size")
        return buffer

    def _copy_from_buffer(self, buffer: Any, descriptors: list[tuple[int, int, Any]]) -> None:
        offset = 0
        for address, length, _ in descriptors:
            target = self._address_tensor(address, int(length))
            target.copy_(buffer[offset : offset + length].view(target.dtype))
            offset += length
        if offset != buffer.numel():
            raise ValueError("HCCL target descriptor bytes do not match transfer size")
        # The receive staging buffer and the KV cache use different NPU
        # streams.  Make the destination visible before signalling the
        # scheduler that the remote prefix is ready for decode.
        _torch().npu.synchronize()

    def prepare_receive(
        self,
        transfer_id: str,
        peer: str,
        target_tables: Any,
        target_slot: int,
        start: int,
        end: int,
        final: bool,
    ) -> int:
        if start != 0:
            raise ValueError("HCCL PD does not support prefix-cached imports")
        if any(key[0] == transfer_id for key in (*self.receive_plans, *self.receives)):
            raise RuntimeError("duplicate HCCL receive generation")
        if type(target_slot) is not int or target_slot < 0:
            raise ValueError("HCCL destination slot is invalid")
        if peer not in self.peers:
            raise ValueError("HCCL peer is not connected")
        target = list(kv_segments(self.info, target_tables, start, end))
        chunks = list(
            partition_segments(
                target,
                target,
                self.config.transfer_chunk_bytes,
                self.config.max_transfer_descriptors,
                coalesce=False,
            )
        )
        peer_info = self.peers[peer]
        now = time.monotonic()
        for sequence, (descriptors, _, size) in enumerate(chunks):
            self.receive_plans[(transfer_id, sequence)] = {
                "buffer": _torch().empty(size, dtype=_torch().uint8, device=self.cache.device),
                "descriptors": descriptors,
                "peer": peer,
                "rank": peer_info["rank"],
                "group": peer_info["group"],
                "transfer_id": transfer_id,
                "sequence": sequence,
                "size": size,
                "submitted": now,
            }
        return len(chunks)

    def start_receive(self, transfer_id: str, sequence: int | None = None) -> None:
        keys = (
            [(transfer_id, sequence)]
            if sequence is not None
            else [key for key in self.receive_plans if key[0] == transfer_id]
        )
        if not keys or any(key not in self.receive_plans for key in keys):
            raise ValueError("unknown HCCL receive plan")
        self.receive_started.update(keys)

    def arm_receive(self, transfer_id: str, peer: str) -> None:
        """Post data receives before the source submits its send."""

        if transfer_id in self.start_receives or any(
            key[0] == transfer_id for key in self.receives
        ):
            return
        peer_info = self.peers[peer]
        for key, plan in list(self.receive_plans.items()):
            if key[0] != transfer_id:
                continue
            work = self.dist.irecv(
                plan["buffer"],
                src=peer_info["rank"],
                tag=self._tag(transfer_id, plan["sequence"]),
                group=peer_info["group"],
            )
            self.receives[key] = {
                **plan,
                "work": work,
                "future": _work_future(work),
                "copied": False,
                "event": None,
            }
            del self.receive_plans[key]

    def signal_receive_start(self, transfer_id: str, peer: str) -> None:
        """Signal the destination immediately before the first data send."""

        peer_info = self.peers[peer]
        buffer = _torch().ones(1, dtype=_torch().uint8, device=self.cache.device)
        work = self.dist.isend(
            buffer,
            dst=peer_info["rank"],
            tag=self._tag(transfer_id, -2),
            group=peer_info["group"],
        )
        self.start_sends.append(
            Transfer((work, buffer, _work_future(work)), transfer_id, -2, 1, time.monotonic())
        )

    def send_ack(self, transfer_id: str, peer: str) -> None:
        """Send a pair-ordered receipt after all destination copies are visible."""

        peer_info = self.peers[peer]
        buffer = _torch().ones(1, dtype=_torch().uint8, device=self.cache.device)
        work = self.dist.isend(
            buffer,
            dst=peer_info["rank"],
            tag=self._tag(transfer_id, -1),
            group=peer_info["group"],
        )
        self.ack_sends.append(
            Transfer((work, buffer, _work_future(work)), transfer_id, -1, 1, time.monotonic())
        )

    def start_ack_receive(self, transfer_id: str, peer: str) -> None:
        peer_info = self.peers[peer]
        buffer = _torch().empty(1, dtype=_torch().uint8, device=self.cache.device)
        work = self.dist.irecv(
            buffer,
            src=peer_info["rank"],
            tag=self._tag(transfer_id, -1),
            group=peer_info["group"],
        )
        self.ack_receives[transfer_id] = {
            "peer": peer,
            "buffer": buffer,
            "work": work,
            "future": _work_future(work),
            "submitted": time.monotonic(),
        }

    def submit(
        self,
        transfer_id: str,
        sequence: int,
        peer: str,
        local: list[tuple[int, int, Any]],
        remote: list[tuple[int, int, Any]],
        size: int,
    ) -> bool:
        if self.inflight_bytes + size > self.config.max_inflight_bytes:
            return False
        if len(local) != len(remote) or any(
            src[1] != dst[1] for src, dst in zip(local, remote, strict=True)
        ):
            raise ValueError("HCCL source and target descriptor sizes differ")
        if peer not in self.peers:
            raise ValueError("HCCL peer is not connected")
        if (transfer_id, sequence) in self.send_keys:
            raise RuntimeError("duplicate HCCL transfer sequence")
        peer_info = self.peers[peer]
        buffer = self._copy_to_buffer(local, size)
        work = self.dist.isend(
            buffer,
            dst=peer_info["rank"],
            tag=self._tag(transfer_id, sequence),
            group=peer_info["group"],
        )
        self.sends.append(
            Transfer(
                (work, buffer, _work_future(work)),
                transfer_id,
                sequence,
                size,
                time.monotonic(),
            )
        )
        self.send_keys.add((transfer_id, sequence))
        self.inflight_bytes += size
        _account(
            self.transfer_stats,
            transfer_id,
            status="in_flight",
            submitted_bytes=size,
            submitted_chunks=1,
        )
        return True

    @staticmethod
    def _done(ticket: Any) -> bool:
        future = ticket.handle[2]
        if future is not None:
            return bool(future.done())
        work = ticket.handle[0]
        try:
            return bool(work.is_completed())
        except (AttributeError, NotImplementedError):
            return False

    def poll(self):
        now = time.monotonic()
        finished: list[Transfer] = []
        remaining: deque[Transfer] = deque()
        for ticket in self.sends:
            if now - ticket.submitted > self.config.request_timeout:
                _account(self.transfer_stats, ticket.transfer_id, status="timeout")
                raise TimeoutError("HCCL send timed out; device memory must be quarantined")
            if not self._done(ticket):
                remaining.append(ticket)
                continue
            ticket.handle[0].wait()
            self.inflight_bytes -= ticket.size
            self.bytes_sent += ticket.size
            self.transfers += 1
            self.transfer_seconds += now - ticket.submitted
            _account(
                self.transfer_stats,
                ticket.transfer_id,
                status="complete",
                completed_bytes=ticket.size,
                completed_chunks=1,
            )
            self.send_keys.remove((ticket.transfer_id, ticket.sequence))
            finished.append(ticket)
        self.sends = remaining
        ack_remaining: deque[Transfer] = deque()
        for ticket in self.ack_sends:
            if now - ticket.submitted > self.config.request_timeout:
                raise TimeoutError("HCCL acknowledgement timed out")
            if not self._done(ticket):
                ack_remaining.append(ticket)
                continue
            ticket.handle[0].wait()
        self.ack_sends = ack_remaining
        start_remaining: deque[Transfer] = deque()
        for ticket in self.start_sends:
            if now - ticket.submitted > self.config.request_timeout:
                raise TimeoutError("HCCL receive-start signal timed out")
            if not self._done(ticket):
                start_remaining.append(ticket)
                continue
            ticket.handle[0].wait()
        self.start_sends = start_remaining
        for transfer_id, account in self.transfer_stats.items():
            if account.get("status") == "complete" and any(
                ticket.transfer_id == transfer_id for ticket in self.sends
            ):
                account["status"] = "in_flight"
        notifications: list[tuple[str, str, int]] = []
        for transfer_id, receive in list(self.start_receives.items()):
            if now - receive["submitted"] > self.config.request_timeout:
                raise TimeoutError("HCCL receive-start signal timed out")
            if not _work_done(receive["work"], receive["future"]):
                continue
            receive["work"].wait()
            self.start_receive(transfer_id)
            del self.start_receives[transfer_id]
        for transfer_id, receive in list(self.ack_receives.items()):
            if now - receive["submitted"] > self.config.request_timeout:
                raise TimeoutError("HCCL acknowledgement timed out")
            if not _work_done(receive["work"], receive["future"]):
                continue
            receive["work"].wait()
            notifications.append((receive["peer"], transfer_id, -1))
            del self.ack_receives[transfer_id]
        for key, plan in list(self.receive_plans.items()):
            if key not in self.receive_started:
                continue
            if now - plan["submitted"] > self.config.request_timeout:
                _account(self.transfer_stats, plan["transfer_id"], status="timeout")
                raise TimeoutError("HCCL receive timed out; device memory must be quarantined")
            work = self.dist.irecv(
                plan["buffer"],
                src=plan["rank"],
                tag=self._tag(plan["transfer_id"], plan["sequence"]),
                group=plan["group"],
            )
            future = _work_future(work)
            self.receives[key] = {
                **plan,
                "work": work,
                "future": future,
                "copied": False,
                "event": None,
            }
            del self.receive_plans[key]
            self.receive_started.remove(key)
        for key, receive in list(self.receives.items()):
            if now - receive["submitted"] > self.config.request_timeout:
                _account(self.transfer_stats, receive["transfer_id"], status="timeout")
                raise TimeoutError("HCCL receive timed out; device memory must be quarantined")
            if not _work_done(receive["work"], receive["future"]):
                continue
            receive["work"].wait()
            if not receive["copied"]:
                self._copy_from_buffer(receive["buffer"], receive["descriptors"])
                receive["event"] = _record_event(self.cache.device)
                receive["copied"] = True
                _account(
                    self.transfer_stats,
                    receive["transfer_id"],
                    status="pending_ready",
                    bytes_received=receive["size"],
                    received_chunks=1,
                )
            event = receive["event"]
            if event is not None and not event.query():
                continue
            notifications.append((receive["peer"], receive["transfer_id"], receive["sequence"]))
            _account(
                self.transfer_stats,
                receive["transfer_id"],
                status="complete",
                ready_chunks=1,
            )
            del self.receives[key]
        limit = max(32, int(getattr(self.config, "max_pending_requests", 256)) * 4)
        if len(self.transfer_stats) > limit:
            for transfer_id in list(self.transfer_stats):
                if len(self.transfer_stats) <= limit:
                    break
                if not self.busy(transfer_id):
                    del self.transfer_stats[transfer_id]
        return finished, notifications

    def busy(self, transfer_id: str) -> bool:
        return (
            any(ticket.transfer_id == transfer_id for ticket in self.sends)
            or any(ticket.transfer_id == transfer_id for ticket in self.ack_sends)
            or transfer_id in self.ack_receives
            or any(ticket.transfer_id == transfer_id for ticket in self.start_sends)
            or transfer_id in self.start_receives
            or any(item.get("transfer_id") == transfer_id for item in self.receive_plans.values())
            or any(item.get("transfer_id") == transfer_id for item in self.receives.values())
        )

    def cancel(self, transfer_id: str) -> None:
        self.receive_plans = {
            key: plan
            for key, plan in self.receive_plans.items()
            if plan["transfer_id"] != transfer_id
        }
        self.receive_started = {key for key in self.receive_started if key[0] != transfer_id}

    def close(self) -> None:
        if (
            self.sends
            or self.receive_plans
            or self.receives
            or self.ack_sends
            or self.ack_receives
            or self.start_sends
            or self.start_receives
        ):
            raise RuntimeError("cannot close HCCL transport with in-flight transfers")
        self.peers.clear()


def _torch():
    import torch

    return torch


def _work_future(work: Any) -> Any | None:
    """Return a completion future when torch_npu exposes one."""

    try:
        return work.get_future()
    except (AttributeError, NotImplementedError, RuntimeError):
        return None


def _work_done(work: Any, future: Any | None) -> bool:
    if future is not None:
        return bool(future.done())
    try:
        return bool(work.is_completed())
    except (AttributeError, NotImplementedError):
        return False


def _record_event(device: Any):
    torch = _torch()
    module = torch.npu if str(device).startswith("npu") and hasattr(torch, "npu") else torch.cuda
    event = module.Event()
    event.record(module.current_stream(device))
    return event
