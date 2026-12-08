"""Distributed HCCL subgroup smoke test.

Run with ``torchrun --nproc_per_node=4`` on an Ascend host and pass
``--run-ascend-pd``.  The test exercises the same constructor and warmup used
by the worker connector.
"""

import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.npu


def test_hccl_2p2d_pair_warmup_and_handshake():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    if "RANK" not in os.environ:
        pytest.skip("launch this test through torchrun")

    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)

    from vllm_rlt.kv_transfer.config import PDConfig
    from vllm_rlt.kv_transfer.transport import HcclTransport

    dist.init_process_group("hccl")
    try:
        cache = SimpleNamespace(
            key_cache=torch.empty((4, 1, 8), dtype=torch.bfloat16, device="npu"),
            value_cache=torch.empty((4, 1, 8), dtype=torch.bfloat16, device="npu"),
            device=torch.device("npu"),
            num_blocks=4,
            block_size=8,
            num_layers=1,
            storage_depths=1,
            fp8_scale=None,
        )
        config = PDConfig(
            prefill_devices=(0, 1),
            decode_devices=(2, 3),
            device_type="npu",
            backend="HCCL",
        )
        transport = HcclTransport(
            f"rank-{dist.get_rank()}",
            cache,
            torch.empty((2, 8), dtype=torch.bfloat16, device="npu"),
            config,
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            prefill_world_size=2,
            dist=dist,
        )
        assert transport.info["world_size"] == 4
        assert len(transport.pair_groups) == 1
    finally:
        dist.destroy_process_group()
