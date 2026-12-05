"""Coverage and ownership of the pages completed during generation."""

import pytest
import torch

from tests.helpers import tiny_ouro_config
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroForCausalLM


def cache(blocks=40, enabled=True):
    return KVCacheManager(2, 1, 4, blocks, 16, 4, enable_prefix_caching=enabled)


@pytest.mark.parametrize("outputs", [1, 15, 16, 17, 31, 32, 33, 64])
@pytest.mark.parametrize("prompt_len", [16, 17, 31])
def test_generated_page_boundaries(prompt_len, outputs):
    kv = cache()
    ids = list(range(prompt_len + outputs))
    assert kv.allocate("r", len(ids))
    # Even artificially counting the final row as written must not publish its sampled ID.
    kv.mark_imported_prefix("r", len(ids))
    kv.publish_prefix("r", ids[:prompt_len], prompt_len)
    kv.publish_generated_prefix("r", ids[:prompt_len], ids[prompt_len:])
    pages = (len(ids) - 1) // 16
    found = kv.lookup_prefix(ids + [999])
    assert len(found) == pages
    counts = list(kv._refs)
    kv.publish_generated_prefix("r", ids[:prompt_len], ids[prompt_len:])
    assert counts == kv._refs and all(counts[b] == 2 for g in found for b in g)
    if pages:
        branch = list(ids)
        branch[pages * 16 - 1] = 999
        assert kv.lookup_prefix(branch + [999]) == found[:-1]
    kv.free("r")
    assert all(kv._refs[b] == 1 for g in found for b in g)


@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("layer", range(2))
def test_generated_page_gap_blocks_its_descendants(depth, layer):
    kv = cache()
    ids = list(range(65))
    assert kv.allocate("r", 65)
    for depth_id, plane in enumerate(kv._allocations["r"].written):
        for layer_id, w in enumerate(plane):
            if (depth_id, layer_id) == (depth, layer):
                w.add_range(0, 29)
                w.add_range(30, 64)
            else:
                w.add_range(0, 64)
    kv.publish_prefix("r", ids[:17], 17)
    kv.publish_generated_prefix("r", ids[:17], ids[17:])
    assert len(kv.lookup_prefix(ids)) == 1
    kv._allocations["r"].written[depth][layer].add(29)
    kv.publish_generated_prefix("r", ids[:17], ids[17:])
    assert len(kv.lookup_prefix(ids)) == 4


def test_shared_generated_pages_eviction_and_reallocation():
    kv = cache(12)
    ids = list(range(33))
    assert kv.allocate("donor", 33)
    kv.mark_imported_prefix("donor", 32)
    kv.publish_generated_prefix("donor", ids[:15], ids[15:])
    groups = kv.lookup_prefix(ids)
    assert len(groups) == 2
    kv.free("donor")
    assert kv.allocate("reader", 33, prefix=groups)
    assert not kv.allocate("pressure", 16)
    assert kv.lookup_prefix(ids) == groups
    assert all(kv._refs[b] == 2 for g in groups for b in g)
    kv.free("reader")
    assert kv.allocate("pressure", 48)
    assert kv.lookup_prefix(ids) == ()
    assert {b for group in groups for b in group} <= {
        b for d in range(4) for b in kv.get_block_table("pressure", d)
    }
    assert not kv.token_written("pressure", 0, 0)
    kv.free("pressure")
    assert all(n == 0 for n in kv._refs)


@pytest.mark.parametrize("finish", ["length", "stop", "abort", "cache_off", "cpu_default"])
@torch.inference_mode()
def test_finish_lifecycle(finish):
    torch.manual_seed(1)
    model = OuroForCausalLM(tiny_ouro_config()).eval()
    engine = StageEngine(
        model,
        cache_config=CacheConfig(
            block_size=16, num_blocks=64, enable_prefix_caching=finish != "cache_off"
        ),
        execution_config=ExecutionConfig(multi_stream=False, use_uva=False),
    )
    assert not engine._publish_generated_kv
    if finish in ("length", "stop", "abort"):
        # Run the gated Ascend completion policy through the real CPU engine.
        engine._publish_generated_kv = True
    prompt = [1, 2, 3] * 10
    try:
        params = SamplingParams(max_tokens=6, min_loops=4, max_loops=4)
        engine.scheduler.eos_token_ids = ()
        engine.add_request("r", prompt, params)
        req = engine.scheduler.requests["r"]
        while len(req.generated_token_ids) < 4:
            engine.step()
        if finish == "abort":
            engine.abort_request("r")
        else:
            if finish == "stop":
                engine.scheduler.eos_token_ids = tuple(range(model.config.vocab_size))
            while engine.has_unfinished_requests():
                engine.step()
        assert req.finish_reason.value == (
            {"cache_off": "length", "cpu_default": "length"}.get(finish, finish)
        )
        wanted = {"length": 2, "stop": 2, "abort": 1, "cpu_default": 1, "cache_off": 0}[finish]
        assert (
            len(engine.cache_manager.lookup_prefix(prompt + req.generated_token_ids + [7]))
            == wanted
        )
        assert engine.cache_manager.num_used_blocks == 0
    finally:
        engine.close()


@torch.inference_mode()
def test_three_turns_and_edited_history():
    torch.manual_seed(9)
    model = OuroForCausalLM(tiny_ouro_config()).eval()
    engine = StageEngine(
        model,
        cache_config=CacheConfig(block_size=16, num_blocks=96, enable_prefix_caching=True),
        execution_config=ExecutionConfig(multi_stream=False, use_uva=False),
    )
    engine._publish_generated_kv = True
    params = SamplingParams(max_tokens=6, min_loops=4, max_loops=4, ignore_eos=True)
    ids = [8, 9] * 15
    try:
        for expected in (0, 32, 48):
            before = engine.cache_manager.prefix_hits
            engine.add_request("recycled-id", ids, params)
            while engine.has_unfinished_requests():
                for out in engine.step():
                    if out.finished:
                        ids = ids + out.token_ids + [10] * 10
            assert engine.cache_manager.prefix_hits - before == expected
        edited = ids[:]
        edited[30] = (edited[30] + 1) % model.config.vocab_size
        assert len(engine.cache_manager.lookup_prefix(edited)) == 1
        assert engine.cache_manager.num_used_blocks == 0
    finally:
        engine.close()
