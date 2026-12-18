from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.pd import CacheHandoff, history_key
from vllm_rlt.worker import pd


def runner(page_count, initial):
    groups = [
        SimpleNamespace(
            layer_names=["pass0", "pass1", "pass2"], block_size=4, sliding_window_reach=0
        ),
        SimpleNamespace(layer_names=["conv"], block_size=4, sliding_window_reach=3),
    ]
    caches = {
        name: torch.full((page_count, 2, 4, 2), initial, dtype=torch.float32)
        for g in groups
        for name in g.layer_names
    }
    return SimpleNamespace(
        device=torch.device("cpu"),
        kv_caches_by_layer=caches,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
    )


def test_rank_local_logical_positions_and_conv_tail(monkeypatch, tmp_path):
    monkeypatch.setenv("RLT_PD_ROOT", str(tmp_path))
    monkeypatch.setattr(pd, "get_tensor_model_parallel_rank", lambda: 1)
    ticket = "b" * 32
    (tmp_path / ticket).mkdir()
    p, d = runner(6, -123), runner(7, -1)
    for layer, cache in enumerate(p.kv_caches_by_layer.values()):
        cache.copy_(torch.arange(cache.numel()).reshape_as(cache) + layer * 1000)
    key = history_key(list(range(9)))
    pd.exchange(p, CacheHandoff(ticket, key, 9, ([4, 1, 3], [0, 2, 4]), True))
    pd.exchange(d, CacheHandoff(ticket, key, 9, ([3, 4, 2], [0, 5, 6]), False))
    for name, dest in d.kv_caches_by_layer.items():
        full = name != "conv"
        a, b = ([4, 1, 3], [3, 4, 2]) if full else ([0, 2, 4], [0, 5, 6])
        expected = torch.full_like(dest, -1)
        for j in range(0 if full else 6, 9):
            expected[b[j // 4], :, j % 4] = p.kv_caches_by_layer[name][a[j // 4], :, j % 4]
        assert torch.equal(dest, expected)
    with pytest.raises(FileNotFoundError):
        pd.exchange(d, CacheHandoff(ticket, history_key([1]), 9, ([3, 4, 2], [0, 5, 6]), False))
    monkeypatch.setattr(pd, "get_tensor_model_parallel_rank", lambda: 0)
    with pytest.raises(FileNotFoundError):
        pd.exchange(d, CacheHandoff(ticket, key, 9, ([3, 4, 2], [0, 5, 6]), False))


def test_decode_ticket_requires_both_shards_and_the_sampled_history(monkeypatch, tmp_path):
    from uuid import uuid4

    from vllm.exceptions import VLLMValidationError

    from vllm_rlt.core.pd import InklingPDScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    monkeypatch.setattr(LoopScheduler, "_validate_request", lambda *args: None)
    scheduler = object.__new__(InklingPDScheduler)
    scheduler.root, scheduler.role, scheduler.tp_size = tmp_path, "decode", 2
    ticket = uuid4().hex
    lease = tmp_path / ticket
    lease.mkdir()
    req = SimpleNamespace(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SimpleNamespace(temperature=0, extra_args={"rlt_pd_ticket": ticket}),
        loop_params=SimpleNamespace(
            target_loops=None, min_loops=None, max_loops=None, exit_threshold=None
        ),
    )
    prefix = history_key([1, 2])
    for rank in (0, 1):
        (lease / f"{prefix}.{rank}.safetensors").touch()
    with pytest.raises(VLLMValidationError, match="incomplete"):
        scheduler._validate_request(req)
    (lease / f"sample-{history_key([1, 2, 3])}").touch()
    scheduler._validate_request(req)
    with pytest.raises(VLLMValidationError, match="already claimed"):
        scheduler._validate_request(req)
