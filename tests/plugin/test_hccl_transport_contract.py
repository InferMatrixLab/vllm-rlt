"""CPU lifecycle checks for the HCCL transport without an NPU allocation."""

from collections import deque
from types import SimpleNamespace

import pytest

from vllm_rlt.kv_transfer.transport import HcclTransport, Transfer, kv_segments


class _PendingFuture:
    def done(self):
        return False


class _PendingWork:
    def get_future(self):
        return _PendingFuture()


def _transport_stub():
    transport = HcclTransport.__new__(HcclTransport)
    transport.receive_plans = {}
    transport.receive_started = set()
    transport.receives = {}
    transport.sends = deque()
    transport.ack_sends = deque()
    transport.ack_receives = {}
    transport.start_sends = deque()
    transport.start_receives = {}
    transport.transfer_stats = {}
    return transport


def test_send_timeout_is_fail_closed():
    transport = _transport_stub()
    transport.config = SimpleNamespace(request_timeout=0)
    future = _PendingFuture()
    transport.sends = deque([Transfer((_PendingWork(), None, future), "tid", 0, 16, 0)])
    with pytest.raises(TimeoutError, match="HCCL send timed out"):
        transport.poll()
    assert transport.transfer_stats["tid"]["status"] == "timeout"


def test_cancel_drops_unposted_receive_plan():
    transport = _transport_stub()
    transport.receive_plans = {("tid", 0): {"transfer_id": "tid"}}
    assert transport.busy("tid")
    transport.cancel("tid")
    assert not transport.busy("tid")


def test_duplicate_receive_generation_is_rejected():
    transport = _transport_stub()
    transport.receive_plans = {("tid", 0): {"transfer_id": "tid"}}
    with pytest.raises(RuntimeError, match="duplicate HCCL receive generation"):
        transport.prepare_receive("tid", "peer", (), 0, 0, 1, True)


def test_kv_segments_reject_unallocated_ranges():
    info = {
        "block_size": 4,
        "num_blocks": 2,
        "num_layers": 1,
        "device": "npu",
        "key_ptr": 100,
        "value_ptr": 200,
        "block_bytes": 16,
        "layer_bytes": 16,
        "token_bytes": 4,
        "scale_region": None,
    }
    assert len(list(kv_segments(info, ((0, 1),), 1, 3))) == 2
    with pytest.raises(ValueError, match="exceeds allocation"):
        list(kv_segments(info, ((0,),), 0, 5))
