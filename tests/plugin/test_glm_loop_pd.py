"""Unit tests for GLM-5.4 native NIXL PD disaggregation adapter."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.utils import allocate_kv_cache

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopLayout
from vllm_rlt.core.output import LoopSchedulerOutput, can_run_transfer_only
from vllm_rlt.models.glm_loop import pd as glm_pd
from vllm_rlt.models.glm_loop.pd import (
    GlmLoopNixlScheduler,
    validate_glm_loop_pages,
    validate_glm_loop_pd_model,
)


def _mini_layout(
    *,
    prelude_layers: int = 2,
    loop_layers: int = 2,
    cycles: int = 2,
    coda_layers: int = 2,
) -> SimpleNamespace:
    cycle_starts = tuple(prelude_layers + k * loop_layers for k in range(cycles))
    first_coda_slot = prelude_layers + cycles * loop_layers
    return SimpleNamespace(
        prelude_layers=prelude_layers,
        loop_layers=loop_layers,
        cycles=cycles,
        coda_layers=coda_layers,
        physical_layers=prelude_layers + loop_layers + coda_layers,
        effective_layers=first_coda_slot + coda_layers,
        first_cycle_start=prelude_layers,
        first_loop_end=prelude_layers + loop_layers,
        cycle_starts=cycle_starts,
        first_coda_slot=first_coda_slot,
        alias_pairs=tuple(
            (cycle_starts[c] + off, prelude_layers + off)
            for c in range(1, cycles)
            for off in range(loop_layers)
        ),
    )


def _mini_pattern() -> str:
    # P=2 (F,S), C0=2 (F,S), C1=2 (S,S), Coda=2 (F,S) -> 8 attn + 3 indexer = 11 owners.
    return "FSFSSSFS"


def _patch_glm_layout(monkeypatch: pytest.MonkeyPatch, layout: SimpleNamespace) -> None:
    monkeypatch.setattr(
        "vllm_rlt.models.glm_loop.config.resolve_rlt_glm_loop_layout", lambda _cfg: layout
    )
    monkeypatch.setattr(glm_pd, "resolve_rlt_glm_loop_layout", lambda _cfg: layout)


def _glm_text_config(
    *,
    kv_sharding: bool = False,
    pattern: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=2,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=2,
        loop_swa_window=128,
        loop_kv_cache_layer_sharding=kv_sharding,
        index_topk_pattern=_mini_pattern() if pattern is None else pattern,
    )


def _glm_pd_pair_config(
    scheduler_config_factory,
    role: str,
    *,
    block_size: int = 64,
    num_blocks: int = 128,
    swa_window: int = 128,
    tp: int = 4,
    ep: bool = True,
    kv_sharding: bool = False,
    additional_kv_sharding: bool = False,
    cache_dtype: str = "auto",
    supports_mm: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[SimpleNamespace, KVCacheConfig]:
    config, _ = scheduler_config_factory(
        num_kv_blocks=num_blocks,
        block_size=block_size,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        max_model_len=8192,
    )
    config.model_config.hf_text_config = _glm_text_config(kv_sharding=kv_sharding)
    config.model_config.enforce_eager = True
    config.model_config.enable_sleep_mode = False
    config.model_config.dtype = dtype
    config.model_config.supports_multimodal_inputs = supports_mm
    config.model_config.multimodal_config = SimpleNamespace(
        limit_per_prompt={"image": 1 if supports_mm else 0, "video": 0}
    )
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.scheduler_config.max_num_inflight_kv_loads = None
    config.scheduler_config.max_async_kv_loads_per_step = None
    config.scheduler_config.max_num_batched_tokens = 2048
    config.scheduler_config.max_num_seqs = 8
    config.scheduler_config.max_model_len = 8192
    config.scheduler_config.async_scheduling = False
    config.cache_config.block_size = block_size
    config.cache_config.cache_dtype = cache_dtype
    config.cache_config.enable_prefix_caching = False
    config.cache_config.enable_extensible_kv_cache = False
    if additional_kv_sharding:
        config.additional_config = {
            **(config.additional_config or {}),
            "loop_kv_cache_layer_sharding": True,
        }
    parallel = config.parallel_config
    parallel.tensor_parallel_size = parallel.world_size = tp
    parallel.enable_expert_parallel = ep
    parallel.data_parallel_size = parallel.pipeline_parallel_size = 1
    parallel.data_parallel_index = 0
    config.num_hash_lookahead_tokens = config.num_reprefillable_tokens = 0
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_buffer_device="cuda",
        kv_role=role,
    )

    full_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    swa_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=132, dtype=torch.uint8
    )
    full_names = [f"model.layers.{i}.self_attn" for i in (0, 1, 2, 3, 6, 7)]
    swa_names = [f"model.layers.{i}.self_attn" for i in (4, 5)]
    idx_names = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in (0, 2, 6)]

    full_group = KVCacheGroup(
        dict.fromkeys(full_names, full_spec),
        FullAttentionManager.layer_config(full_spec).manager_config,
        block_size,
    )
    swa_group = KVCacheGroup(
        dict.fromkeys(swa_names, swa_spec),
        SlidingWindowManager.layer_config(swa_spec, sliding_window=swa_window).manager_config,
        block_size,
    )
    idx_group = KVCacheGroup(
        dict.fromkeys(idx_names, idx_spec),
        FullAttentionManager.layer_config(idx_spec).manager_config,
        block_size,
    )
    groups = [full_group, swa_group, idx_group]
    tensors = [
        KVCacheTensor(
            num_blocks * full_spec.page_size_bytes * len(full_names),
            full_names,
            full_spec.page_size_bytes,
            full_spec.page_size_bytes,
        ),
        KVCacheTensor(
            num_blocks * swa_spec.page_size_bytes * len(swa_names),
            swa_names,
            swa_spec.page_size_bytes,
            swa_spec.page_size_bytes,
        ),
        KVCacheTensor(
            num_blocks * idx_spec.page_size_bytes * len(idx_names),
            idx_names,
            idx_spec.page_size_bytes,
            idx_spec.page_size_bytes,
        ),
    ]
    kv_cache_config = KVCacheConfig(num_blocks, tensors, groups, kv_cache_layout="BLHNC")
    return config, kv_cache_config


def _ack(scheduler: GlmLoopNixlScheduler, **fields):
    return scheduler.update_from_output(
        LoopSchedulerOutput.make_empty(),
        ModelRunnerOutput(
            req_ids=[], sampled_token_ids=[], kv_connector_output=KVConnectorOutput(**fields)
        ),
    )


def _export(p: GlmLoopNixlScheduler, rid: str, length: int) -> tuple[list[int], dict]:
    prompt = [(i % 97) + 1 for i in range(length)]
    req = request(rid, prompt=prompt, max_tokens=1)
    req.kv_transfer_params = {"do_remote_decode": True}
    p.add_request(req)
    out = None
    for _ in range(120):
        out = complete(p, p.schedule(), 77)
        if req.is_finished():
            break
    assert req.is_finished() and out
    result = out[0].outputs[0]
    assert result.new_token_ids == [77]
    send_step = p.schedule()
    assert send_step.kv_connector_metadata.reqs_to_send
    params = json.loads(json.dumps(result.kv_transfer_params))
    assert params["remote_num_tokens"] == length
    return prompt + [77], params


@pytest.mark.parametrize("length", [63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 2050])
def test_glm54_pd_boundary_handoff_across_full_swa_and_indexer(
    scheduler_config_factory, monkeypatch, length
):
    """Verify P->D page alignment across MLA full, SWA-128, and uint8 indexer groups."""
    _patch_glm_layout(monkeypatch, _mini_layout())
    p_cfg, p_cache = _glm_pd_pair_config(scheduler_config_factory, "kv_producer")
    d_cfg, d_cache = _glm_pd_pair_config(scheduler_config_factory, "kv_consumer")
    p = GlmLoopNixlScheduler(p_cfg, p_cache, None, 64, 8)
    d = GlmLoopNixlScheduler(d_cfg, d_cache, None, 64, 8)
    try:
        tokens, params = _export(p, f"src-{length}", length)
        dest = request(f"dst-{length}", prompt=tokens, max_tokens=3)
        dest.kv_transfer_params = params
        d.add_request(dest)

        read_step = d.schedule()
        assert not read_step.spans and read_step.kv_connector_metadata is not None
        recv = read_step.kv_connector_metadata.reqs_to_recv[dest.request_id]

        full_expected_pages = (length - 1) // 64 + 1
        assert len(recv.local_block_ids[0]) == full_expected_pages
        assert len(recv.local_block_ids[2]) == full_expected_pages
        # SWA-128 clipped tail pages: 2 pages at L=2047/2048, 3 pages at L=2049/2050.
        if length in (2047, 2048):
            assert len(recv.local_block_ids[1]) == 2
        elif length in (2049, 2050):
            assert len(recv.local_block_ids[1]) == 3

        assert not d.schedule().spans
        _ack(d, finished_recving={dest.request_id})
        assert dest.status == RequestStatus.WAITING
        first = d.schedule()
        assert first.scheduled_new_reqs[0].req_id == dest.request_id
        assert first.spans[0].token_start == length
        assert first.spans[0].token_count == 1
        assert dest.prefill_stats.num_external_cached_tokens == length

        _ack(p, finished_sending={f"src-{length}"})
        assert not p.has_request(f"src-{length}")
    finally:
        p.shutdown()
        d.shutdown()


@pytest.mark.parametrize(
    "bad",
    [
        "non_glm",
        "kv_sharding",
        "additional_kv_sharding",
        "fp8_kv_dtype",
        "multimodal",
        "fp16_dtype",
        "dp_gt_1",
        "async",
        "prefix",
    ],
)
def test_glm54_pd_rejects_unsupported_configs(scheduler_config_factory, monkeypatch, bad):
    _patch_glm_layout(monkeypatch, _mini_layout())
    cfg, cache = _glm_pd_pair_config(
        scheduler_config_factory,
        "kv_producer",
        kv_sharding=bad == "kv_sharding",
        additional_kv_sharding=bad == "additional_kv_sharding",
        cache_dtype="fp8_ds_mla" if bad == "fp8_kv_dtype" else "auto",
        supports_mm=bad == "multimodal",
        dtype=torch.float16 if bad == "fp16_dtype" else torch.bfloat16,
    )
    if bad == "non_glm":
        cfg.model_config.hf_text_config.model_type = "ouro"
        cfg.model_config.hf_text_config.total_ut_steps = 2
    elif bad == "dp_gt_1":
        cfg.parallel_config.data_parallel_size = 2
    elif bad == "async":
        cfg.scheduler_config.async_scheduling = True
    elif bad == "prefix":
        cfg.cache_config.enable_prefix_caching = True

    with pytest.raises(ValueError, match="GLM-5.4|NIXL"):
        GlmLoopNixlScheduler(cfg, cache, None, 64, 8)


def test_validate_glm_loop_pd_model_allows_text_only_conditional_gen(monkeypatch):
    _patch_glm_layout(monkeypatch, _mini_layout())
    model_cfg = SimpleNamespace(
        hf_text_config=_glm_text_config(),
        dtype=torch.bfloat16,
        supports_multimodal_inputs=False,
        multimodal_config=SimpleNamespace(limit_per_prompt={"image": 0, "video": 0}),
    )
    vllm_cfg = SimpleNamespace(
        additional_config={"loop_kv_cache_swa": True, "loop_kv_cache_layer_sharding": False},
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
    )
    layout = LoopLayout(num_loops=2, has_prelude=True, has_coda=True, variable_depth=False)
    validate_glm_loop_pd_model(model_cfg, layout, vllm_cfg)


def _build_glm_pages_fixture(
    order: str,
    *,
    wrapped_mm: bool = False,
    block_major_mla: bool = False,
    mla_dtype: torch.dtype = torch.bfloat16,
):
    glm_layout = _mini_layout()
    pattern = _mini_pattern()
    later = {slot for slot, _ in glm_layout.alias_pairs}
    layers = []
    full_names = []
    swa_names = []
    idx_names = []
    for slot in range(glm_layout.effective_layers):
        attn_name = f"language_model.model.layers.{slot}.self_attn"
        indexer = None
        if slot not in later and pattern[slot] == "F":
            idx_name = f"{attn_name}.indexer.k_cache"
            indexer = SimpleNamespace(k_cache=SimpleNamespace(prefix=idx_name))
            idx_names.append(idx_name)
        if slot in later:
            swa_names.append(attn_name)
        else:
            full_names.append(attn_name)
        layers.append(
            SimpleNamespace(self_attn=SimpleNamespace(layer_name=attn_name, indexer=indexer))
        )

    inner = SimpleNamespace(
        config=_glm_text_config(pattern=pattern),
        layers=layers,
    )
    if wrapped_mm:
        model = SimpleNamespace(language_model=SimpleNamespace(model=inner))
    else:
        model = SimpleNamespace(model=inner)

    blocks = 3
    block_size = 4
    if block_major_mla:
        mla_spec = MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=16, dtype=mla_dtype
        )
        idx_spec = MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.uint8
        )
        swa_mgr = SlidingWindowManager.layer_config(mla_spec, sliding_window=8).manager_config
    else:
        mla_spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=mla_dtype
        )
        idx_spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.uint8
        )
        swa_mgr = FullAttentionManager.layer_config(mla_spec).manager_config

    groups = [
        KVCacheGroup(
            dict.fromkeys(full_names, mla_spec),
            FullAttentionManager.layer_config(mla_spec).manager_config,
            block_size,
        ),
        KVCacheGroup(
            dict.fromkeys(swa_names, mla_spec),
            swa_mgr,
            block_size,
        ),
        KVCacheGroup(
            dict.fromkeys(idx_names, idx_spec),
            FullAttentionManager.layer_config(idx_spec).manager_config,
            block_size,
        ),
    ]
    if block_major_mla:
        # Realistic BLHNC block-major layout: full MLA + indexer share a single
        # block-outermost allocation with non-zero byte offset for the indexer slice.
        full_block_stride = len(full_names) * mla_spec.page_size_bytes
        idx_block_stride = len(idx_names) * idx_spec.page_size_bytes
        swa_block_stride = len(swa_names) * mla_spec.page_size_bytes
        idx_offset = blocks * full_block_stride
        total_bytes = max(idx_offset + blocks * idx_block_stride, blocks * swa_block_stride)
        tensors = [
            KVCacheTensor(
                total_bytes, full_names, mla_spec.page_size_bytes, full_block_stride, offset=0
            ),
            KVCacheTensor(
                total_bytes, swa_names, mla_spec.page_size_bytes, swa_block_stride, offset=0
            ),
            KVCacheTensor(
                total_bytes,
                idx_names,
                idx_spec.page_size_bytes,
                idx_block_stride,
                offset=idx_offset,
            ),
        ]
    else:
        total_bytes = max(
            len(full_names) * blocks * mla_spec.page_size_bytes,
            len(swa_names) * blocks * mla_spec.page_size_bytes,
            len(idx_names) * blocks * idx_spec.page_size_bytes,
        )
        tensors = [
            KVCacheTensor(
                total_bytes, full_names, blocks * mla_spec.page_size_bytes, mla_spec.page_size_bytes
            ),
            KVCacheTensor(
                total_bytes, swa_names, blocks * mla_spec.page_size_bytes, mla_spec.page_size_bytes
            ),
            KVCacheTensor(
                total_bytes, idx_names, blocks * idx_spec.page_size_bytes, idx_spec.page_size_bytes
            ),
        ]

    plan = KVCacheConfig(blocks, tensors, groups, kv_cache_layout=order)
    device = torch.device("cpu")
    kernel_sizes = [block_size, block_size, block_size]
    pages = allocate_kv_cache(plan, device, KVCacheLayout[order], kernel_sizes)
    layout = LoopLayout(num_loops=2, has_prelude=True, has_coda=True, variable_depth=False)
    return glm_layout, model, layout, plan, pages, device, kernel_sizes, idx_names, full_names


@pytest.mark.parametrize("order", ["BLHNC", "BLNHC", "LBHNC"])
@pytest.mark.parametrize("wrapped_mm", [False, True])
def test_validate_glm_loop_pages_accepts_mla_and_uint8_indexer(monkeypatch, order, wrapped_mm):
    glm_layout, model, layout, plan, pages, device, ks, _, _ = _build_glm_pages_fixture(
        order, wrapped_mm=wrapped_mm
    )
    _patch_glm_layout(monkeypatch, glm_layout)
    validate_glm_loop_pages(model, layout, plan, pages, device, ks)


def test_validate_glm_loop_pages_accepts_block_major_blhnc_with_nonzero_indexer_offset(monkeypatch):
    glm_layout, model, layout, plan, pages, device, ks, idx_names, _ = _build_glm_pages_fixture(
        "BLHNC", wrapped_mm=True, block_major_mla=True
    )
    _patch_glm_layout(monkeypatch, glm_layout)
    assert pages[idx_names[0]].storage_offset() > 0
    validate_glm_loop_pages(model, layout, plan, pages, device, ks)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_indexer_in_plan",
        "missing_indexer_module",
        "aliased_indexer_name",
        "noncompact_layout",
        "tp_sharded_tensor",
        "uint8_main_mla",
        "wrong_dtype",
        "separate_storage",
        "stride",
        "offset",
        "bounds",
    ],
)
def test_validate_glm_loop_pages_fails_closed(monkeypatch, fault):
    mla_dtype = torch.uint8 if fault == "uint8_main_mla" else torch.bfloat16
    glm_layout, model, layout, plan, pages, device, ks, idx_names, full_names = (
        _build_glm_pages_fixture("BLHNC", block_major_mla=True, mla_dtype=mla_dtype)
    )
    _patch_glm_layout(monkeypatch, glm_layout)

    if fault == "missing_indexer_in_plan":
        del pages[idx_names[0]]
    elif fault == "missing_indexer_module":
        model.model.layers[0].self_attn.indexer = None
    elif fault == "aliased_indexer_name":
        model.model.layers[0].self_attn.indexer.k_cache.prefix = full_names[0]
    elif fault == "noncompact_layout":
        plan.kv_cache_layout = "LHBNC"
    elif fault == "tp_sharded_tensor":
        plan.kv_cache_tensors[0] = SimpleNamespace(
            size=plan.kv_cache_tensors[0].size,
            layers=plan.kv_cache_tensors[0].layers,
            layer_stride=plan.kv_cache_tensors[0].layer_stride,
            block_stride=plan.kv_cache_tensors[0].block_stride,
            offset=0,
            host_resident=False,
            tp_owner_rank=0,
        )
    elif fault == "wrong_dtype":
        pages[full_names[0]] = pages[full_names[0]].view(torch.float16)
    elif fault == "separate_storage":
        pages[idx_names[0]] = pages[idx_names[0]].clone()
    elif fault == "stride":
        v = pages[full_names[0]]
        pages[full_names[0]] = v.as_strided(v.shape, (1, *v.stride()[1:]))
    elif fault == "offset":
        v = pages[full_names[0]]
        pages[full_names[0]] = v.as_strided(v.shape, v.stride(), 1)
    elif fault == "bounds":
        g = plan.transfer_groups[2]
        spec = g.kv_cache_specs[idx_names[0]]
        g.kv_cache_specs.update(
            dict.fromkeys(g.layer_names, replace(spec, page_size_padded=spec.page_size_bytes + 64))
        )

    with pytest.raises(
        ValueError,
        match="incomplete|missing|duplicate|page layout|TP-sharded|geometry|backing plan",
    ):
        validate_glm_loop_pages(model, layout, plan, pages, device, ks)


def test_can_run_transfer_only_tolerates_missing_has_pending_attr():
    out = LoopSchedulerOutput.make_empty()
    out.kv_connector_metadata = object()
    assert can_run_transfer_only(out) is True


@pytest.mark.parametrize("graph_enabled,supported", [(False, True), (True, True), (True, False)])
def test_glm_model_state_validate_kv_transfer_checks_graph_padding(
    monkeypatch, graph_enabled, supported
):
    from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState

    glm_layout, model, _, plan, pages, device, ks, _, _ = _build_glm_pages_fixture(
        "BLHNC", block_major_mla=True
    )
    _patch_glm_layout(monkeypatch, glm_layout)

    state = object.__new__(LoopGlmModelState)
    state.model = model
    state.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=_glm_text_config())
    )
    state.supports_mm_inputs = False
    state.supports_graph_padding = Mock(return_value=supported)
    runner = SimpleNamespace(
        _loop_cudagraph_manager=object() if graph_enabled else None,
        kv_cache_config=plan,
        kv_caches_by_layer=pages,
        device=device,
        kernel_block_sizes=ks,
    )
    if graph_enabled and not supported:
        with pytest.raises(ValueError, match="GLM-5.4 transfer graphs"):
            state.validate_kv_transfer(runner)
    else:
        state.validate_kv_transfer(runner)
        if graph_enabled:
            state.supports_graph_padding.assert_called_once_with(runner)
