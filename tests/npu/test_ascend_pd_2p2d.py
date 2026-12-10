"""Distributed HCCL 2P2D data-path test.

Run with ``torchrun --nproc_per_node=4`` on an Ascend host and pass
``--run-ascend-pd``. Each pair performs the one-byte warmup followed by a real
KV and hidden-state send, receive, device copy and equality check.
"""

import os
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.npu


def test_hccl_2p2d_pair_transfer():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    if "RANK" not in os.environ:
        pytest.skip("launch this test through torchrun")

    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    from vllm_rlt.kv_transfer.config import PDConfig
    from vllm_rlt.kv_transfer.connector import PDTransferConnector
    from vllm_rlt.kv_transfer.transport import HcclTransport

    dist.init_process_group("hccl")
    try:
        rank = dist.get_rank()
        sender = rank < 2
        peer_rank = rank + 2 if sender else rank - 2
        cache = SimpleNamespace(
            key_cache=torch.empty((4, 1, 8, 1), dtype=torch.bfloat16, device="npu"),
            value_cache=torch.empty((4, 1, 8, 1), dtype=torch.bfloat16, device="npu"),
            device=torch.device("npu"),
            num_blocks=4,
            block_size=8,
            num_layers=1,
            storage_depths=1,
            fp8_scale=None,
        )
        hidden = torch.empty((2, 8), dtype=torch.bfloat16, device="npu")
        if sender:
            cache.key_cache.fill_(rank + 1)
            cache.value_cache.fill_(rank + 11)
            hidden[0].fill_(rank + 21)
        else:
            cache.key_cache.zero_()
            cache.value_cache.zero_()
            hidden.zero_()
        config = PDConfig(
            prefill_devices=(0, 1),
            decode_devices=(2, 3),
            device_type="npu",
            backend="HCCL",
        )
        transport = HcclTransport(
            f"rank-{rank}",
            cache,
            hidden,
            config,
            rank=rank,
            world_size=dist.get_world_size(),
            prefill_world_size=2,
            dist=dist,
        )
        transport.connect(dict(transport.info, agent=f"rank-{peer_rank}", rank=peer_rank))
        connector = PDTransferConnector(
            transport,
            cache,
            hidden,
            config,
            role="prefill" if sender else "decode",
            max_slots=2,
        )
        dist.barrier()
        tid = f"connector-smoke-{min(rank, peer_rank)}"
        if sender:
            connector.queue_source(
                tid,
                peer=f"rank-{peer_rank}",
                source_tables=((0,),),
                target_tables=((0,),),
                target_slot=0,
                start=0,
                end=8,
                final=True,
            )
        else:
            connector.reserve_destination(
                tid,
                peer=f"rank-{peer_rank}",
                target_tables=((0,),),
                target_slot=0,
                start=0,
                end=8,
                final=True,
            )
            transport.arm_receive(tid, f"rank-{peer_rank}")
        for _ in range(3000):
            connector.progress()
            if sender and tid not in connector.transfers:
                break
            if not sender and tid in connector.transfers and connector.transfers[tid].ready:
                break
            time.sleep(0.001)
        dist.barrier()
        if not sender:
            transfer = connector.transfers[tid]
            assert transfer.ready
            connector.finish_destination(tid)
            assert torch.all(cache.key_cache[0] == peer_rank + 1)
            assert torch.all(cache.value_cache[0] == peer_rank + 11)
            assert torch.all(hidden[0] == peer_rank + 21)
        else:
            assert tid not in connector.transfers
    finally:
        dist.destroy_process_group()


def test_hnd_cache_view_on_npu():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    if "LOCAL_RANK" in os.environ:
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    pytest.importorskip("vllm")
    from vllm_rlt.kv_transfer.kv_connector import _CacheView

    raw_cache = torch.empty((2, 3, 2, 4, 2), dtype=torch.bfloat16, device="npu")
    cache_view = _CacheView({"layer.0": raw_cache}, layout="HND")
    assert cache_view.block_size == 4
    assert cache_view.layer_regions[0]["num_heads"] == 2
