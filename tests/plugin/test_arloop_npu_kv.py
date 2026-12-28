"""CPU contracts for ARLoop's Ascend page aliases and dynamic routing."""

from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.models.arloop.npu_kv import AscendPackedKV, _bind_pages, route_indices


@pytest.mark.parametrize("page_dtype", [torch.int32, torch.int64])
def test_arloop_packed_reads_and_writes_use_the_same_pass(page_dtype):
    # Distinct logical owners, arbitrary physical order, negative padding and
    # one out-of-bounds index that must not address the following pass.
    table = torch.tensor([[0, 3, -1], [1, 4, -1], [0, 1, 2], [1, 3, 0]], dtype=page_dtype)
    slots = torch.tensor([3 * 128 + 1, 512, -1, 2 * 128], dtype=torch.long)
    saved = table.clone(), slots.clone()
    translated, writes = route_indices(torch.tensor([2, 0, 1, 0]), table, slots, 4, 128)
    assert translated.dtype == page_dtype and writes.dtype == slots.dtype
    assert translated.tolist() == [[8, 11, -1], [1, -1, -1], [4, 5, 6], [1, 3, 0]]
    assert writes.tolist() == [11 * 128 + 1, -1, -1, 256]
    torch.testing.assert_close((table, slots), saved)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_arloop_packed_pages_preserve_native_cache_references(interleaved, inference):
    with torch.inference_mode(inference):
        _check_pass_storage(interleaved, inference)


def _check_pass_storage(interleaved, inference):
    passes = []
    for depth in range(3):
        storage = torch.full((4, 2, 8, 2, 4), depth)
        cache = storage.unbind(1)
        if not interleaved:
            cache = tuple(t.contiguous() for t in cache)
        passes.append(SimpleNamespace(kv_cache=cache, impl=SimpleNamespace()))
    references = [layer.kv_cache for layer in passes]
    with torch.inference_mode(False):
        keys, values = _bind_pages(tuple(passes))
    assert keys.is_inference() == values.is_inference() == inference
    for depth, layer in enumerate(passes):
        old_k, old_v = references[depth]
        assert layer.impl.key_cache is old_k and layer.impl.value_cache is old_v
        assert torch.all(keys[4 * depth : 4 * (depth + 1)] == depth)
        old_k[1].fill_(10 + depth)
        values[4 * depth + 3].fill_(20 + depth)
    for depth, (k, v) in enumerate(references):
        assert torch.all(keys[4 * depth + 1] == 10 + depth)
        assert torch.all(v[3] == 20 + depth)
        assert torch.all(k[0] == depth) and torch.all(v[1] == depth)


def test_arloop_packed_checks_each_attention_group():
    backend = type("AscendAttentionBackend", (), {})
    group = SimpleNamespace(backend=backend, layer_names=["l0", "l1", "l2"])
    kv = object.__new__(AscendPackedKV)
    kv._names = frozenset(group.layer_names)
    kv._layers = []
    assert not kv.ready([[group]])
    kv._layers = [object()]
    groups = [[group]]
    assert kv.ready(groups)
    assert not kv.ready(None) and not kv.ready([])
    assert not kv.ready([[group, group]]) and not kv.ready([[group], [group]])
    group.layer_names.pop()
    assert not kv.ready(groups)
    group.layer_names.append("l2")
    group.backend = type("OtherBackend", (), {})
    assert not kv.ready(groups)
