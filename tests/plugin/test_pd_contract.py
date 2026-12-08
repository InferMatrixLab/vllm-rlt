"""CPU contract tests for PD configuration and generation ownership."""

from dataclasses import dataclass

import pytest

from vllm_rlt.kv_transfer.config import PDConfig, validate_ascend_pd_model
from vllm_rlt.kv_transfer.connector import PDTransferConnector
from vllm_rlt.kv_transfer.transport import coalesce_segments, partition_segments


def test_pd_config_rejects_invalid_contracts():
    with pytest.raises(ValueError, match="distinct"):
        PDConfig(prefill_devices=(0,), decode_devices=(0,))
    with pytest.raises(ValueError, match="chunk_bytes exceeds"):
        PDConfig(transfer_chunk_bytes=8, max_inflight_bytes=4)
    with pytest.raises(ValueError, match="HCCL"):
        PDConfig(device_type="npu", backend="UCX")
    with pytest.raises(ValueError, match="equal"):
        PDConfig(prefill_devices=(0,), decode_devices=(1, 2))


def test_pd_config_reads_additional_config():
    config = PDConfig.from_additional_config(
        {
            "rlt_pd": True,
            "rlt_pd_prefill_devices": "0,1",
            "rlt_pd_decode_devices": (2, 3),
            "rlt_pd_device_type": "npu",
        }
    )
    assert config is not None
    assert config.prefill_devices == (0, 1)
    assert config.decode_devices == (2, 3)


def test_runtime_args_expose_pd_contract():
    from argparse import ArgumentParser

    from vllm_rlt.entrypoints.runtime_args import add_runtime_args, apply_runtime_args

    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={}, async_scheduling=False, scheduler_cls=None, worker_cls="auto"
    )
    add_runtime_args(parser)
    args = parser.parse_args(
        [
            "--rlt-pd",
            "--rlt-pd-prefill-devices",
            "0,1",
            "--rlt-pd-decode-devices",
            "2,3",
            "--rlt-pd-device-type",
            "npu",
        ]
    )
    apply_runtime_args(args)
    assert args.additional_config["rlt_pd"] is True
    assert PDConfig.from_additional_config(args.additional_config).decode_devices == (2, 3)


def test_ascend_guards_run_before_hccl_creation():
    from types import SimpleNamespace

    config = PDConfig(device_type="npu", backend="HCCL")
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        scheduler_config=SimpleNamespace(wavefront_chunked_prefill=False),
        model_config=SimpleNamespace(model_type="ouro"),
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="prefix caching"):
        validate_ascend_pd_model(vllm_config, config)


def test_hnd_cache_view_and_hidden_buffer_use_model_geometry():
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from vllm_rlt.kv_transfer.kv_connector import _CacheView, _hidden_buffer

    tensor = torch.empty((2, 3, 2, 4, 2), dtype=torch.bfloat16)
    cache = _CacheView({"layer.0": tensor})
    assert cache.num_blocks == 3
    assert cache.block_size == 4
    assert cache.layer_regions[0]["num_heads"] == 2
    hidden = _hidden_buffer(
        SimpleNamespace(model_config=SimpleNamespace(hidden_size=16)),
        {"layer.0": tensor},
        2,
    )
    assert hidden.shape == (2, 16)


def test_connector_metadata_drives_worker_transfer_operations():
    pytest.importorskip("vllm")
    from types import SimpleNamespace

    from vllm_rlt.kv_transfer.kv_connector import AscendHcclConnector

    config = SimpleNamespace(
        additional_config={"rlt_pd": True, "rlt_pd_device_type": "npu"},
        model_config=SimpleNamespace(hidden_size=16, model_type="ouro"),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(wavefront_chunked_prefill=False),
        speculative_config=None,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

    connector = AscendHcclConnector(config, KVConnectorRole.SCHEDULER)
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r", prompt_token_ids=[1, 2], block_ids=([0],))],
        finished_req_ids=set(),
    )
    metadata = connector.build_connector_meta(output)
    assert metadata.operations[0]["tid"] == "r"
    assert connector.request_finished(SimpleNamespace(request_id="other"), [0]) == (False, None)


def test_partition_preserves_order_and_limits():
    source = [(1000, 100, "npu"), (1100, 100, "npu"), (5000, 50, "npu")]
    target = [(7000, 100, "npu"), (7100, 100, "npu"), (9000, 50, "npu")]
    assert list(coalesce_segments(source, target)) == [
        (1000, 7000, 200, "npu", "npu"),
        (5000, 9000, 50, "npu", "npu"),
    ]
    parts = list(partition_segments(source, target, 120, 2))
    assert [size for _, _, size in parts] == [120, 120, 10]
    assert all(len(local) <= 2 for local, _, _ in parts)


@dataclass
class _FakeTransport:
    preserve_segments: bool = False
    serialize_transfers: bool = False
    inflight_bytes: int = 0
    bytes_sent: int = 0
    transfers: int = 0
    transfer_seconds: float = 0.0
    transfer_stats: dict = None
    pending: list = None

    def __post_init__(self):
        self.transfer_stats = {}
        self.pending = []
        self.submissions = []
        self.ack_sends = []
        self.ack_receives = {}
        self.start_sends = []
        self.start_receives = {}

    def poll(self):
        return [], []

    def submit(self, tid, sequence, peer, local, remote, size):
        self.submissions.append((tid, sequence, peer, size))
        return True

    def busy(self, tid):
        return False

    def cancel(self, tid):
        return None

    def start_ack_receive(self, tid, peer):
        return None

    def send_ack(self, tid, peer):
        return None

    def signal_receive_start(self, tid, peer):
        return None

    def close(self):
        return None


def test_generation_requires_commit_and_ack_before_source_release():
    transport = _FakeTransport()
    events = []
    connector = PDTransferConnector(
        transport,
        object(),
        object(),
        PDConfig(device_type="cuda", backend="UCX"),
        role="prefill",
        max_slots=1,
        on_event=lambda kind, **fields: events.append((kind, fields)),
    )
    from vllm_rlt.kv_transfer.connector import TransferGeneration

    transfer = TransferGeneration("tid", "peer", True, connector.free_slots.pop())
    transfer.chunks.append((None, 0, [(1, 1, "cpu")], [(2, 1, "cpu")], 1))
    transfer.compute_done = False
    connector.transfers["tid"] = transfer
    connector.progress()
    assert not transfer.committed
    connector.acknowledge("tid")
    connector.progress()
    assert "tid" in connector.transfers
    transfer.compute_done = True
    connector.progress()
    assert transfer.committed
    assert "tid" not in connector.transfers
    assert any(kind == "released" for kind, _ in events)


def test_destination_stays_reserved_until_consumer_release():
    transport = _FakeTransport()
    transport.poll = lambda: ([], [("peer", "tid", 0)])
    connector = PDTransferConnector(
        transport,
        object(),
        object(),
        PDConfig(device_type="cuda", backend="UCX"),
        role="decode",
        max_slots=1,
    )
    from vllm_rlt.kv_transfer.connector import TransferGeneration

    transfer = TransferGeneration("tid", "peer", False, connector.free_slots.pop())
    transfer.expected = 1
    connector.transfers["tid"] = transfer
    connector.progress()
    assert transfer.ready
    assert "tid" in connector.transfers
    connector.finish_destination("tid")
    assert "tid" not in connector.transfers


def test_cancelled_source_releases_after_inflight_work_drains():
    transport = _FakeTransport()
    transport.inflight = True
    transport.busy = lambda tid: transport.inflight
    connector = PDTransferConnector(
        transport,
        object(),
        object(),
        PDConfig(device_type="cuda", backend="UCX"),
        role="prefill",
        max_slots=1,
    )
    from vllm_rlt.kv_transfer.connector import TransferGeneration

    transfer = TransferGeneration("tid", "peer", True, connector.free_slots.pop())
    transfer.committed = False
    transfer.acknowledged = False
    connector.transfers["tid"] = transfer
    connector.cancel("tid")
    assert "tid" in connector.transfers
    transport.inflight = False
    connector.progress()
    assert "tid" not in connector.transfers


def test_source_hidden_copy_uses_allocated_concurrent_slots():
    torch = pytest.importorskip("torch")
    hidden = torch.zeros((2, 4), dtype=torch.float32)
    info = {
        "block_size": 4,
        "num_blocks": 1,
        "num_layers": 1,
        "device": "cpu",
        "key_ptr": 100,
        "value_ptr": 200,
        "block_bytes": 16,
        "layer_bytes": 16,
        "token_bytes": 4,
        "scale_region": None,
        "hidden_ptr": hidden.data_ptr(),
        "hidden_bytes": hidden.stride(0) * hidden.element_size(),
        "hidden_rows": 2,
    }
    transport = _FakeTransport()
    transport.info = info
    transport.peers = {"peer": {**info, "device": "cpu"}}
    connector = PDTransferConnector(
        transport,
        object(),
        hidden,
        PDConfig(device_type="cuda", backend="UCX"),
        role="prefill",
        max_slots=2,
    )
    first = connector.queue_source(
        "first",
        peer="peer",
        source_tables=((0,),),
        target_tables=((0,),),
        target_slot=0,
        start=0,
        end=4,
        final=True,
    )
    second = connector.queue_source(
        "second",
        peer="peer",
        source_tables=((0,),),
        target_tables=((0,),),
        target_slot=0,
        start=0,
        end=4,
        final=True,
    )
    connector.copy_hidden("first", torch.full((4,), 3.0))
    connector.copy_hidden("second", torch.full((4,), 7.0))
    assert torch.all(hidden[first.slot] == 3)
    assert torch.all(hidden[second.slot] == 7)
    assert first.slot != second.slot
