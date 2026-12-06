"""Check the Ouro packed page, request ownership, and paged kernels."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopSpan


@pytest.fixture
def packed_config():
    pytest.importorskip("vllm")
    return SimpleNamespace(
        additional_config={"rlt_packed_kv": True},
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="ouro",
                total_ut_steps=4,
                num_key_value_heads=16,
                num_attention_heads=16,
                head_dim=128,
            ),
            dtype=torch.bfloat16,
            enforce_eager=True,
            enable_sleep_mode=False,
            original_max_model_len=1024,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            block_size=64,
            cache_dtype="auto",
            enable_extensible_kv_cache=False,
            kv_sharing_fast_prefill=False,
            kv_offloading_size=None,
            num_gpu_blocks_override=None,
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
            worker_cls="vllm_rlt.worker.gpu_worker.LoopWorker",
        ),
        device_config=SimpleNamespace(device_type="cuda"),
        attention_config=SimpleNamespace(backend=None),
        scheduler_config=SimpleNamespace(
            async_scheduling=False, scheduler_cls="vllm_rlt.core.scheduler.LoopScheduler"
        ),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=None,
    )


@pytest.fixture
def packed_validator(packed_config, monkeypatch):
    from vllm import envs
    from vllm.platforms import current_platform

    from vllm_rlt.config import LoopRuntimeConfig
    from vllm_rlt.models.ouro_kv import validate_packed_kv

    # Simulate a supported NVIDIA GPU regardless of the host environment.
    monkeypatch.setattr(current_platform, "has_device_capability", lambda *args: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    options = LoopRuntimeConfig.from_additional_config(packed_config.additional_config)
    return lambda: validate_packed_kv(packed_config, options)


@pytest.mark.parametrize(
    "section, name, value, error",
    [
        ("scheduler_config", "async_scheduling", True, "synchronous"),
        ("cache_config", "enable_prefix_caching", True, "prefix caching"),
        ("model_config", "enable_sleep_mode", True, "sleep mode disabled"),
        ("model_config", "original_max_model_len", -1, "fixed context length"),
        ("cache_config", "block_size", 32, "64-token"),
        ("cache_config", "kv_offloading_size", 1, "offloading"),
        ("cache_config", "num_gpu_blocks_override", 48, "num_gpu_blocks_override to be unset"),
        ("parallel_config", "world_size", 2, "one device"),
        ("device_config", "device_type", "cpu", "NVIDIA CUDA"),
        ("attention_config", "backend", "FLASH_ATTN", "TRITON_ATTN"),
        ("model_config", "enforce_eager", False, "CUDA graphs"),
        (None, "speculative_config", True, "speculative decoding"),
        (None, "kv_transfer_config", True, "KV transfer"),
        ("parallel_config", "worker_cls", "auto", "worker_cls="),
        ("scheduler_config", "scheduler_cls", "other.Scheduler", "scheduler_cls="),
    ],
)
def test_configuration_errors(packed_config, packed_validator, section, name, value, error):
    packed_validator()
    setattr(getattr(packed_config, section) if section else packed_config, name, value)
    with pytest.raises(ValueError, match=error):
        packed_validator()


@pytest.mark.parametrize(
    "attribute, value, error",
    [("VLLM_BATCH_INVARIANT", True, "batch-invariant"), ("is_cuda", False, "NVIDIA CUDA")],
)
def test_runtime_environment_errors(packed_validator, monkeypatch, attribute, value, error):
    from vllm import envs
    from vllm.platforms import current_platform

    packed_validator()
    if attribute == "is_cuda":
        monkeypatch.setattr(current_platform, "is_cuda", lambda: value)
    else:
        monkeypatch.setattr(envs, attribute, value)
    with pytest.raises(ValueError, match=error):
        packed_validator()


def test_page_size_and_budget():
    pytest.importorskip("vllm")
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_rlt.models.ouro_kv import PackedOuroBackend, available_packed_kv_bytes

    spec = AttentionSpec(block_size=64, num_kv_heads=16, head_size=128, dtype=torch.bfloat16)
    page = PackedOuroBackend.customize_spec(spec)
    assert page.dtype == torch.uint8
    assert page.page_size_bytes == 966_656
    assert page.num_kv_heads == 16
    budget = 4 * 1024**3
    usable = available_packed_kv_bytes(budget, 24, 13, 768)
    assert budget - usable == 654_311_424 + 1_297_920 + 6_291_456
    assert usable // (24 * page.page_size_bytes) == 156
    with pytest.raises(ValueError, match="null page and one usable page"):
        available_packed_kv_bytes(budget - usable, 24, 13, 768)


def test_generation_ownership():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro_kv import PackedOuroKV

    workspace = PackedOuroKV(1, 1, 256, torch.device("cpu"))
    initial = LoopSpan("same", 0, 129, 0, prefill=True, kv_generation=1)
    for depth in range(4):
        workspace.prepare((replace(initial, depth=depth),))
    workspace.release("same", 1)
    second = replace(initial, kv_generation=2)
    workspace.prepare((second,))
    workspace.release("same", 1)
    with pytest.raises(RuntimeError, match="generation mismatch"):
        workspace.prepare((replace(initial, depth=1),))
    workspace.prepare((replace(second, depth=1),))
    assert not workspace.free_slots


def _with_loop_params(req, **params):
    req.loop_params = replace(req.loop_params, **params)
    return req


def test_layout_rejects_packed_kv_for_other_models():
    from vllm_rlt.core.loop_types import LoopLayout

    text = SimpleNamespace(model_type="inkling", loop_config={"is_varloop": False})
    text.num_loop_passes = 2
    with pytest.raises(ValueError, match="does not support model type 'inkling'"):
        LoopLayout.from_model_config(SimpleNamespace(hf_text_config=text), packed_kv=True)


def test_unpacked_full_depth_cap_is_rejected(scheduler_factory):
    from vllm.exceptions import VLLMValidationError

    scheduler = scheduler_factory()
    full = scheduler.layout.num_loops
    with pytest.raises(VLLMValidationError, match="no adaptive exit gate"):
        scheduler._validate_request(_with_loop_params(request("capped"), max_loops=full))


def test_replay_generation_and_span_budget(scheduler_factory):
    scheduler = scheduler_factory(
        ouro=True,
        additional_config={"rlt_packed_kv": True},
        max_num_batched_tokens=128,
        max_model_len=320,
    )
    from vllm.exceptions import VLLMValidationError

    for illegal, error in (
        (request("short", loops=3), "configured fixed loop depth"),
        (request("adaptive", threshold=0.5), "no adaptive exit gate"),
        (_with_loop_params(request("capped"), max_loops=3), "no adaptive exit gate"),
    ):
        with pytest.raises(VLLMValidationError, match=error):
            scheduler._validate_request(illegal)
    scheduler._validate_request(_with_loop_params(request("full-cap"), max_loops=4))
    req = request("full", loops=4, prompt=[1] * 65, max_tokens=144)
    scheduler.add_request(req)
    plan = scheduler.schedule()
    assert plan.spans[0].token_count == 65
    original = plan.spans[0].kv_generation
    complete(scheduler, plan)
    while req.num_output_tokens < 136:
        complete(scheduler, scheduler.schedule())
    assert scheduler._can_replay(req)
    scheduler._preempt_request(scheduler._request_states["full"])
    plan = scheduler.schedule()
    assert plan.released_kv_generations == {"full": original}
    assert plan.spans[0].token_start == 0
    generation = plan.spans[0].kv_generation
    assert generation != original
    history = list(req.output_token_ids)
    for start, count in ((0, 65), (65, 128), (193, 7), (200, 1)):
        for depth in range(4):
            (span,) = plan.spans
            assert (span.token_start, span.token_count, span.depth) == (start, count, depth)
            assert span.kv_generation == generation
            assert span.prefill == (start < 200)
            assert span.sample == (start == 200 and depth == 3)
            assert list(req.output_token_ids) == history
            complete(scheduler, plan)
            plan = scheduler.schedule()
    assert list(req.output_token_ids) == [*history, 42]
    assert plan.spans[0].token_count == 1


def reference_page(raw, mask):
    decoded = [raw[:, :, 0]]
    for depth in range(1, 4):
        predictor = 0 if mask & (1 << depth) else decoded[-1].float()
        delta = raw[:, :, depth].float() - predictor
        result = []
        for plane, values in enumerate(delta.unbind(0)):
            groups = values if plane == 0 else values.unflatten(-1, (2, 64))
            axis = -2 if plane == 0 else -1
            low = groups.amin(dim=axis, keepdim=True)
            scale = (groups.amax(dim=axis, keepdim=True) - low) / 15
            scale = torch.where(scale > 0, scale, 1.0)
            codes = ((groups - low) / scale).round().clip(0, 15)
            restored = codes * scale.half().float() + low.half().float()
            result.append(restored if plane == 0 else restored.flatten(-2))
        decoded.append((torch.stack(result) + predictor).bfloat16())
    return torch.stack(decoded, dim=2)


@pytest.mark.gpu
@pytest.mark.parametrize("mask", [0, 0b0010, 0b1110])
def test_paged_kernels_against_reference(mask):
    from vllm_rlt.models.ouro_kv import PackedOuroAttention
    from vllm_rlt.ops.ouro_paged_kv import (
        DIM,
        HEADS,
        PACKED_PAGE_BYTES,
        PASSES,
        TILE,
        paged_decode,
        paged_prefill,
        read_pages,
        write_pages,
    )

    torch.manual_seed(238)
    device = "cuda"
    shape = (2, HEADS, PASSES, TILE, DIM)
    table = torch.tensor([[4, 3], [2, 1], [6, 5], [1, 2]], device=device, dtype=torch.int32)
    pages = torch.empty((7, PACKED_PAGE_BYTES + 256), device=device, dtype=torch.uint8)[
        :, :PACKED_PAGE_BYTES
    ]
    decoded = []
    staged = torch.randn((6, *shape), device=device, dtype=torch.bfloat16)
    zero = torch.zeros(1, device=device, dtype=torch.int32)
    for page in range(6):
        pointers = torch.tensor([[page + 1]], device=device, dtype=torch.int32)
        slot = torch.tensor([page], device=device, dtype=torch.int32)
        write_pages(pages, pointers, zero, zero, staged, slot, mask)
        expected = reference_page(staged[page], mask)
        for depth in range(PASSES):
            actual = read_pages(pages, pointers[0], 1, depth, mask)
            torch.testing.assert_close(actual, expected[:, :, depth], rtol=0, atol=0)
        decoded.append(expected)
    # Sealing every page in one batched call writes the same bytes as one page at a time.
    batched = torch.zeros_like(pages)
    rows = torch.tensor([1, 0, 2, 3, 0, 2], device=device, dtype=torch.int32)
    blocks = torch.tensor([1, 0, 0, 1, 1, 1], device=device, dtype=torch.int32)
    slots = torch.tensor(
        [table[r, b] - 1 for r, b in zip(rows.tolist(), blocks.tolist())],
        device=device,
        dtype=torch.int32,
    )
    write_pages(batched, table, rows, blocks, staged, slots, mask)
    assert torch.equal(batched[1:], pages[1:])
    multi_table = torch.tensor([5, 3, 1, 4], device=device, dtype=torch.int32)
    multi_pages = torch.zeros_like(pages)
    multi_pages[5].copy_(pages[5])
    owner = SimpleNamespace(direct_mask=mask, packed_pages=multi_pages)
    workspace = torch.empty((2, HEADS, 256, DIM), device=device, dtype=torch.bfloat16)
    tail = staged[2].clone()
    start, end = 71, 205
    count = end - start
    for depth in range(PASSES):
        q = torch.randn((count, HEADS * DIM), device=device, dtype=torch.bfloat16)
        new_kv = torch.cat(
            (staged[2, :, :, depth, 7:], staged[0, :, :, depth], staged[3, :, :, depth, :13]),
            dim=2,
        )
        k, v = (x.transpose(0, 1).reshape_as(q) for x in new_kv)
        span = LoopSpan("multi", start, count, depth, prefill=True)
        actual = PackedOuroAttention._prefill(
            owner, span, multi_table, tail[:, :, depth], workspace, q, k, v
        )
        kv = torch.cat((decoded[4][:, :, depth], staged[2, :, :, depth, :7], new_kv), dim=2)
        tokens = torch.arange(end, device=device)
        expected = F.scaled_dot_product_attention(
            q.reshape(count, HEADS, DIM).transpose(0, 1).float(),
            kv[0].float(),
            kv[1].float(),
            attn_mask=tokens <= tokens[start:, None],
        )
        torch.testing.assert_close(
            actual, expected.transpose(0, 1).reshape_as(q).bfloat16(), rtol=0.015, atol=0.008
        )
        torch.testing.assert_close(tail[:, :, depth, :13], new_kv[:, :, -13:], rtol=0, atol=0)
    assert torch.equal(multi_pages[1], pages[1])
    assert torch.equal(multi_pages[3], pages[3])
    assert torch.count_nonzero(multi_pages[4]) == 0

    positions = torch.tensor([62, 63, 64, 127], device=device, dtype=torch.int32)
    table_rows = torch.tensor([2, 0, 3, 1], device=device)
    slots = torch.tensor([3, 0, 2, 1], device=device, dtype=torch.int32)
    partial = torch.empty((4, HEADS, 2, DIM + 2), device=device)
    for depth in range(PASSES):
        q, k, v = torch.randn((4, 3, HEADS * DIM), device=device, dtype=torch.bfloat16).unbind(1)
        tails = torch.randn((4, *shape), device=device, dtype=torch.bfloat16)
        expected_tails = tails.clone()
        actual = paged_decode(
            q,
            k,
            v,
            pages,
            table,
            tails,
            partial,
            slots,
            positions,
            2,
            depth,
            mask,
            table_rows=table_rows,
        )
        for index, (slot, position, table_row) in enumerate(
            zip(slots.tolist(), positions.tolist(), table_rows.tolist(), strict=True)
        ):
            blocks, offset = divmod(position, TILE)
            expected_tails[slot, 0, :, depth, offset] = k[index].reshape(HEADS, DIM)
            expected_tails[slot, 1, :, depth, offset] = v[index].reshape(HEADS, DIM)
            tail = expected_tails[slot, :, :, depth, : offset + 1]
            history = [decoded[int(i) - 1][:, :, depth] for i in table[table_row, :blocks]]
            keys, values = torch.cat([*history, tail], dim=2)
            expected = F.scaled_dot_product_attention(
                q[index].reshape(HEADS, 1, DIM).float(),
                keys.float(),
                values.float(),
            )
            torch.testing.assert_close(
                actual[index], expected.flatten().bfloat16(), rtol=0.015, atol=0.008
            )
        torch.testing.assert_close(tails, expected_tails, rtol=0, atol=0)

        for blocks, start, count in ((0, 0, 63), (0, 60, 4), (1, 0, 1), (2, 7, 31)):
            q, k, v = torch.randn(
                (count, 3, HEADS * DIM), device=device, dtype=torch.bfloat16
            ).unbind(1)
            tail = torch.randn(shape, device=device, dtype=torch.bfloat16)
            expected_tail = tail.clone()
            for plane, chunk in enumerate((k, v)):
                expected_tail[plane, :, depth, start : start + count] = chunk.reshape(
                    count, HEADS, DIM
                ).transpose(0, 1)
            actual = paged_prefill(q, k, v, pages, table[0], tail, blocks, start, depth, mask)
            history = [decoded[int(i) - 1][:, :, depth] for i in table[0, :blocks]]
            keys, values = torch.cat([*history, expected_tail[:, :, depth, : start + count]], dim=2)
            tokens = torch.arange(keys.shape[1], device=device)
            expected = F.scaled_dot_product_attention(
                q.reshape(count, HEADS, DIM).transpose(0, 1).float(),
                keys.float(),
                values.float(),
                attn_mask=tokens <= tokens[-count:, None],
            )
            torch.testing.assert_close(
                actual, expected.transpose(0, 1).reshape_as(q).bfloat16(), rtol=0.015, atol=0.008
            )
            torch.testing.assert_close(tail, expected_tail, rtol=0, atol=0)


@pytest.mark.gpu
def test_paged_decode_workspace_offsets_past_int32():
    from vllm_rlt.ops.ouro_paged_kv import (
        DIM,
        HEADS,
        PACKED_PAGE_BYTES,
        PASSES,
        TILE,
        paged_decode,
        write_pages,
    )

    if torch.cuda.mem_get_info()[0] < 10 << 30:
        pytest.skip("needs 10 GiB of free GPU memory")
    torch.manual_seed(238)
    device = "cuda"
    requests = 3
    staged = torch.randn(
        (requests, 2, HEADS, PASSES, TILE, DIM), device=device, dtype=torch.bfloat16
    )
    pages = torch.zeros((requests + 1, PACKED_PAGE_BYTES), device=device, dtype=torch.uint8)
    table = torch.arange(1, requests + 1, device=device, dtype=torch.int32)[:, None]
    table = table.repeat(1, 2).contiguous()
    rows = torch.arange(requests, device=device, dtype=torch.int32)
    write_pages(pages, table, rows, torch.zeros_like(rows), staged, rows, 0)
    positions = torch.full((requests,), 70, device=device, dtype=torch.int32)
    q, k, v = torch.randn((3, requests, HEADS * DIM), device=device, dtype=torch.bfloat16)
    shape = (requests, HEADS, 2, DIM + 2)
    near = torch.empty(shape, device=device, dtype=torch.float32)
    expected = paged_decode(q, k, v, pages, table, staged.clone(), near, rows, positions, 2, 1, 0)

    inner = HEADS * 2 * (DIM + 2)
    # The last request's workspace row starts past 2**31 elements.
    row_stride = (1 << 30) + inner
    storage = torch.empty(row_stride * (requests - 1) + inner, device=device, dtype=torch.float32)
    far = storage.as_strided(shape, (row_stride, 2 * (DIM + 2), DIM + 2, 1))
    try:
        actual = paged_decode(q, k, v, pages, table, staged.clone(), far, rows, positions, 2, 1, 0)
        assert torch.equal(actual, expected)
    finally:
        # The replay test checks driver-visible free memory at engine startup.
        del far, storage
        torch.cuda.empty_cache()
