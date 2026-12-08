"""Generation-aware PD protocol built on the transport contract."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .transport import kv_segments, partition_segments


@dataclass
class TransferGeneration:
    """State owned by one transfer generation until both sides release it."""

    tid: str
    peer: str
    outgoing: bool
    slot: int
    target_slot: int = 0
    chunks: deque = field(default_factory=deque)
    next_sequence: int = 0
    expected: int | None = None
    received: set[int] = field(default_factory=set)
    committed: bool = False
    acknowledged: bool = False
    ready: bool = False
    cancelled: bool = False
    cancel_confirmed: bool = False
    compute_done: bool = False
    local_complete: bool = False
    ack_waiting: bool = False
    start_signaled: bool = False
    started: float = field(default_factory=time.monotonic)


class PDTransferConnector:
    """Coordinate reservation, transfer generations and safe resource release.

    The connector has no scheduler or request model dependency.  A plugin worker
    supplies block tables and invokes these methods from its lifecycle hooks.
    ``on_event`` is the control-plane callback used to send reserve, commit,
    receipt, acknowledgement and release messages to the peer.
    """

    def __init__(
        self,
        transport: Any,
        cache: Any,
        hidden: Any,
        config: Any,
        *,
        role: str,
        max_slots: int,
        on_event: Callable[..., None] | None = None,
        release_slot: Callable[[TransferGeneration], None] | None = None,
    ) -> None:
        if role not in ("prefill", "decode"):
            raise ValueError("PD connector role must be prefill or decode")
        if type(max_slots) is not int or max_slots < 1:
            raise ValueError("PD connector max_slots must be positive")
        self.transport = transport
        self.cache = cache
        self.hidden = hidden
        self.config = config
        self.role = role
        self.on_event = on_event or (lambda *args, **kwargs: None)
        self.release_slot = release_slot or (lambda transfer: None)
        self.transfers: dict[str, TransferGeneration] = {}
        self.free_slots = list(reversed(range(max_slots)))
        self.wire_owner: str | None = None
        self.transfer_cursor = 0
        self._closed = False

    @property
    def has_pending(self) -> bool:
        return bool(self.transfers or self.transport.pending)

    def startup_info(self, model_fingerprint: str | None = None) -> dict[str, Any]:
        if model_fingerprint is not None and (
            not isinstance(model_fingerprint, str) or not model_fingerprint
        ):
            raise ValueError("model_fingerprint must be a nonempty string")
        return {
            "info": self.transport.info,
            "fingerprint": model_fingerprint,
            "transfer_slots": len(self.free_slots) + len(self.transfers),
            "role": self.role,
        }

    def connect(self, peers: list[dict[str, Any]]) -> None:
        for peer in peers:
            self.transport.connect(peer)
        self.on_event("connected", role=self.role)

    def reserve_destination(
        self,
        tid: str,
        *,
        peer: str,
        target_tables: Any,
        target_slot: int,
        start: int,
        end: int,
        final: bool = True,
    ) -> TransferGeneration:
        self._ensure_open()
        self._new_generation(tid)
        if not self.free_slots:
            raise RuntimeError("PD destination staging capacity exhausted")
        slot = self.free_slots.pop()
        transfer = TransferGeneration(tid, peer, False, slot, target_slot)
        self.transfers[tid] = transfer
        try:
            expected = self.transport.prepare_receive(
                tid, peer, target_tables, slot, start, end, final
            )
            if type(expected) is int and expected > 0:
                transfer.expected = expected
        except BaseException:
            self._drop(transfer)
            raise
        self.on_event("reserved", tid=tid, slot=slot, role=self.role)
        return transfer

    def queue_source(
        self,
        tid: str,
        *,
        peer: str,
        source_tables: Any,
        target_tables: Any,
        target_slot: int,
        start: int,
        end: int,
        source_slot: int = 0,
        final: bool = True,
        ready_event: Any = None,
    ) -> TransferGeneration:
        self._ensure_open()
        self._new_generation(tid)
        if (
            type(source_slot) is not int
            or not 0 <= source_slot < self.transport.info["hidden_rows"]
        ):
            raise ValueError("source hidden slot is outside the registered pool")
        if not self.free_slots:
            raise RuntimeError("PD source staging capacity exhausted")
        slot = self.free_slots.pop()
        transfer = TransferGeneration(tid, peer, True, slot, target_slot)
        self.transfers[tid] = transfer
        try:
            peer_info = self.transport.peers[peer]
            source = list(kv_segments(self.transport.info, source_tables, start, end))
            target = list(kv_segments(peer_info, target_tables, start, end))
            if final:
                hidden_size = self.transport.info["hidden_bytes"]
                source.append(
                    (
                        self.transport.info["hidden_ptr"] + source_slot * hidden_size,
                        hidden_size,
                        self.transport.info["device"],
                    )
                )
                target.append(
                    (
                        peer_info["hidden_ptr"] + target_slot * hidden_size,
                        hidden_size,
                        peer_info["device"],
                    )
                )
            if self.transport.preserve_segments and final and source:
                kv_count = len(source) - 1
                partitions = list(
                    partition_segments(
                        source[:kv_count],
                        target[:kv_count],
                        self.config.transfer_chunk_bytes,
                        self.config.max_transfer_descriptors,
                        coalesce=False,
                    )
                )
                partitions.extend(
                    partition_segments(
                        source[kv_count:],
                        target[kv_count:],
                        self.config.transfer_chunk_bytes,
                        self.config.max_transfer_descriptors,
                        coalesce=False,
                    )
                )
            else:
                partitions = list(
                    partition_segments(
                        source,
                        target,
                        self.config.transfer_chunk_bytes,
                        self.config.max_transfer_descriptors,
                        coalesce=not self.transport.preserve_segments,
                    )
                )
            for local, remote, size in partitions:
                transfer.chunks.append((ready_event, transfer.next_sequence, local, remote, size))
                transfer.next_sequence += 1
            transfer.compute_done = True
        except BaseException:
            self._drop(transfer)
            raise
        self.on_event("prefill_started", tid=tid, role=self.role)
        return transfer

    def start_receive(self, tid: str, sequence: int | None = None) -> None:
        transfer = self._get(tid)
        if transfer.outgoing or transfer.cancelled:
            raise RuntimeError("receive can only be started for an active destination")
        self.transport.start_receive(tid, sequence)

    def commit(self, tid: str, count: int) -> None:
        transfer = self._get(tid)
        if transfer.outgoing or transfer.cancelled:
            raise RuntimeError("commit requires an active incoming transfer")
        if type(count) is not int or count <= 0:
            raise RuntimeError("invalid transfer commit count")
        if transfer.expected is not None and transfer.expected != count:
            raise RuntimeError("conflicting transfer commit")
        transfer.expected = count

    def acknowledge(self, tid: str) -> None:
        transfer = self._get(tid)
        if not transfer.outgoing:
            raise RuntimeError("acknowledgement requires an outgoing transfer")
        transfer.acknowledged = True

    def mark_compute_complete(self, tid: str) -> None:
        transfer = self._get(tid)
        if not transfer.outgoing:
            raise RuntimeError("only a source generation has compute completion")
        transfer.compute_done = True

    def copy_hidden(self, tid: str, hidden_state: Any) -> None:
        """Copy a completed source hidden state into the owned staging slot."""

        transfer = self._get(tid)
        if not transfer.outgoing:
            raise RuntimeError("hidden staging is owned by source generations")
        self.hidden[transfer.slot].copy_(hidden_state)

    def cancel(self, tid: str) -> None:
        transfer = self.transfers.get(tid)
        if transfer is None:
            return
        transfer.cancelled = True
        if transfer.outgoing:
            transfer.chunks.clear()
            transfer.cancel_confirmed = True
        else:
            self.transport.cancel(tid)
        self._try_release(transfer)

    def cancel_safe(self, tid: str) -> None:
        transfer = self._get(tid)
        if not transfer.cancelled:
            raise RuntimeError("unexpected cancellation acknowledgement")
        transfer.cancel_confirmed = True
        self._try_release(transfer)

    def progress(self) -> None:
        self._ensure_open()
        _, notifications = self.transport.poll()
        if self.wire_owner is not None:
            owner = self.transfers.get(self.wire_owner)
            if owner is None or (not owner.chunks and not self.transport.busy(self.wire_owner)):
                self.wire_owner = None
        for peer, tid, sequence in notifications:
            transfer = self.transfers.get(tid)
            if transfer is None or transfer.cancelled:
                continue
            if peer != transfer.peer or type(sequence) is not int:
                raise RuntimeError("invalid transfer completion")
            if sequence == -1:
                if not transfer.outgoing:
                    raise RuntimeError("invalid incoming acknowledgement")
                transfer.acknowledged = True
                continue
            if transfer.outgoing:
                raise RuntimeError("invalid outgoing transfer completion")
            if sequence < 0:
                raise RuntimeError("invalid transfer completion")
            if transfer.ready:
                if sequence not in transfer.received:
                    raise RuntimeError("late KV write after decode activation")
                continue
            transfer.received.add(sequence)
        transfers = list(self.transfers.values())
        if transfers:
            start = self.transfer_cursor % len(transfers)
            transfers = transfers[start:] + transfers[:start]
            self.transfer_cursor += 1
        for transfer in transfers:
            if transfer.cancelled:
                self._try_release(transfer)
                continue
            if transfer.outgoing:
                self._submit_one(transfer)
                if transfer.compute_done and not transfer.chunks and not transfer.committed:
                    transfer.committed = True
                    if not transfer.ack_waiting and hasattr(self.transport, "start_ack_receive"):
                        self.transport.start_ack_receive(transfer.tid, transfer.peer)
                        transfer.ack_waiting = True
                    self.on_event(
                        "commit", tid=transfer.tid, count=transfer.next_sequence, role=self.role
                    )
                if (
                    transfer.committed
                    and transfer.acknowledged
                    and not self.transport.busy(transfer.tid)
                ):
                    self._try_release(transfer)
                continue
            if transfer.expected is not None:
                if any(sequence >= transfer.expected for sequence in transfer.received):
                    raise RuntimeError("unexpected transfer sequence")
                if len(transfer.received) == transfer.expected and not transfer.ready:
                    transfer.ready = True
                    transfer.local_complete = True
                    if hasattr(self.transport, "send_ack"):
                        self.transport.send_ack(transfer.tid, transfer.peer)
                    self.on_event("received", tid=transfer.tid, role=self.role)
                    self.on_event("ack", tid=transfer.tid, role=self.role)
        outgoing = [
            transfer for transfer in transfers if transfer.outgoing and not transfer.cancelled
        ]
        while outgoing and any(self._submit_one(transfer) for transfer in outgoing):
            outgoing = [transfer for transfer in outgoing if transfer.chunks]

    def finish_destination(self, tid: str) -> None:
        """Release a received destination after its consumer retires the request."""

        transfer = self._get(tid)
        if transfer.outgoing or not transfer.ready:
            raise RuntimeError("destination must be received before it can be retired")
        transfer.local_complete = True
        self._try_release(transfer, require_cancel_safe=False)

    def _submit_one(self, transfer: TransferGeneration) -> bool:
        if not transfer.chunks:
            return False
        if self.transport.serialize_transfers:
            if self.wire_owner is None:
                self.wire_owner = transfer.tid
            elif self.wire_owner != transfer.tid:
                return False
        event, sequence, local, remote, size = transfer.chunks[0]
        if event is not None and hasattr(event, "query") and not event.query():
            return False
        if not transfer.start_signaled and hasattr(self.transport, "signal_receive_start"):
            self.transport.signal_receive_start(transfer.tid, transfer.peer)
            transfer.start_signaled = True
        if not self.transport.submit(transfer.tid, sequence, transfer.peer, local, remote, size):
            return False
        transfer.chunks.popleft()
        self.on_event("transfer_started", tid=transfer.tid, sequence=sequence, role=self.role)
        return True

    def _try_release(
        self, transfer: TransferGeneration, *, require_cancel_safe: bool = True
    ) -> None:
        if (
            require_cancel_safe
            and transfer.cancelled
            and not transfer.ready
            and not transfer.cancel_confirmed
        ):
            return
        if self.transport.busy(transfer.tid):
            return
        if (
            transfer.outgoing
            and not transfer.cancelled
            and (transfer.chunks or not transfer.committed or not transfer.acknowledged)
        ):
            return
        if transfer.tid not in self.transfers:
            return
        self.release_slot(transfer)
        self._drop(transfer)
        self.on_event("released", tid=transfer.tid, role=self.role)

    def _drop(self, transfer: TransferGeneration) -> None:
        self.transfers.pop(transfer.tid, None)
        if transfer.slot not in self.free_slots:
            self.free_slots.append(transfer.slot)
        if self.wire_owner == transfer.tid:
            self.wire_owner = None

    def _new_generation(self, tid: str) -> None:
        if not isinstance(tid, str) or not tid:
            raise ValueError("transfer ID must be a nonempty string")
        if tid in self.transfers:
            raise RuntimeError("duplicate transfer generation")

    def _get(self, tid: str) -> TransferGeneration:
        try:
            return self.transfers[tid]
        except KeyError as exc:
            raise KeyError(f"unknown transfer generation {tid!r}") from exc

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PD connector is closed")

    def command(self, message: dict[str, Any]) -> bool:
        kind = message.get("kind")
        if kind == "connect":
            self.connect(message["peers"])
        elif kind == "reserve":
            self.reserve_destination(
                message["tid"],
                peer=message["peer"],
                target_tables=message["tables"],
                target_slot=message.get("target_slot", 0),
                start=message.get("start", 0),
                end=message["end"],
                final=message.get("final", True),
            )
        elif kind == "send":
            self.queue_source(
                message["tid"],
                peer=message["peer"],
                source_tables=message["source_tables"],
                target_tables=message["target_tables"],
                target_slot=message.get("target_slot", 0),
                start=message.get("start", 0),
                end=message["end"],
                source_slot=message.get("source_slot", 0),
                final=message.get("final", True),
            )
        elif kind == "start_receive":
            self.start_receive(message["tid"], message.get("sequence"))
        elif kind == "commit":
            self.commit(message["tid"], message["count"])
        elif kind == "ack":
            self.acknowledge(message["tid"])
        elif kind == "cancel":
            self.cancel(message["tid"])
        elif kind == "cancel_safe":
            self.cancel_safe(message["tid"])
        elif kind == "finish":
            self.finish_destination(message["tid"])
        else:
            return False
        return True

    def close(self) -> dict[str, Any]:
        if self.has_pending:
            raise RuntimeError("cannot close connector with pending transfers")
        self.transport.close()
        self._closed = True
        return {
            "bytes_sent": self.transport.bytes_sent,
            "transfers": self.transport.transfers,
            "transfer_seconds": self.transport.transfer_seconds,
            "transfer_stats": self.transport.transfer_stats,
        }


PDStageConnector = PDTransferConnector


def transfer_fingerprint(model_config: Any, weights: Any, *, dtype: str, layout: str) -> str:
    """Create a stable handshake identity for model and KV layout."""

    digest = hashlib.sha256()
    import torch

    for tensor in weights:
        digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    payload = json.dumps(
        {
            "model": repr(model_config),
            "weights": digest.hexdigest(),
            "dtype": dtype,
            "layout": layout,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()
