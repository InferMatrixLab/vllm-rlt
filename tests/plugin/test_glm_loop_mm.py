"""CPU contract tests for GLM-5.4 multimodal encoder scheduling and worker execution."""

from __future__ import annotations

from collections import deque
from dataclasses import fields
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from tests.plugin._scheduler_helpers import aborted, complete, request
from vllm_rlt.core.loop_types import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.models.glm_loop.config import is_glm_loop_multimodal_model_config


def _mm_feature(
    identifier: str,
    offset: int,
    length: int,
    *,
    modality: str = "image",
    is_embed: list[bool] | None = None,
    has_data: bool = True,
    keep_on_cpu_meta: bool = False,
) -> Any:
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFeatureSpec,
        MultiModalKwargsItem,
        PlaceholderRange,
    )

    if not has_data:
        data = None
    elif keep_on_cpu_meta:
        field_cpu = MultiModalBatchedField(keep_on_cpu=True)
        field_gpu = MultiModalBatchedField(keep_on_cpu=False)
        data = MultiModalKwargsItem(
            {
                "image_grid_thw": field_cpu.build_elems(
                    modality, "image_grid_thw", [torch.tensor([[1, 2, 2]])]
                )[0],
                "pixel_values": field_gpu.build_elems(
                    modality, "pixel_values", [torch.zeros((4, 3))]
                )[0],
            }
        )
    else:
        data = MultiModalKwargsItem({})
    mask = torch.tensor(is_embed, dtype=torch.bool) if is_embed is not None else None
    return MultiModalFeatureSpec(
        data=data,
        modality=modality,
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length, is_embed=mask),
    )


def _mm_request(
    req_id: str,
    prompt_len: int,
    features: list[Any],
    *,
    max_tokens: int = 2,
    block_hasher: Any = None,
) -> Any:
    from vllm import SamplingParams

    from vllm_rlt.core.request import LoopRequest

    return LoopRequest(
        request_id=req_id,
        prompt_token_ids=list(range(1, prompt_len + 1)),
        mm_features=features,
        sampling_params=SamplingParams(temperature=0, max_tokens=max_tokens),
        pooling_params=None,
        block_hasher=block_hasher,
    )


def _make_mm_scheduler(
    scheduler_config_factory: Any,
    *,
    async_scheduling: bool = False,
    prefill_lookahead: bool = False,
    prefix: bool = False,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 16,
    long_prefill_token_threshold: int = 0,
    num_kv_blocks: int = 64,
    block_size: int = 4,
    compute_budget: int = 16,
    cache_size: int = 16,
    disable_chunked_mm_input: bool = False,
    enable_chunked_prefill: bool = True,
    allowed_modalities: frozenset[str] = frozenset({"image"}),
    uses_mrope: bool = True,
    collect_stats: bool = False,
) -> Any:
    from vllm_rlt.config import LoopRuntimeConfig
    from vllm_rlt.core import encoder as encoder_mod
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    text_cfg = SimpleNamespace(
        model_type="glm_loop_text",
        loop_prelude_layers=2,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=2,
    )
    config, kv_cache_config = scheduler_config_factory(
        async_scheduling=async_scheduling,
        prefix=prefix,
        text_config=text_cfg,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        long_prefill_token_threshold=long_prefill_token_threshold,
        num_kv_blocks=num_kv_blocks,
        block_size=block_size,
    )
    config.model_config.supports_multimodal_inputs = True
    config.model_config.uses_mrope = uses_mrope
    config.model_config.hf_config = SimpleNamespace(
        architectures=["GlmLoopForConditionalGeneration"]
    )
    config.scheduler_config.disable_chunked_mm_input = disable_chunked_mm_input
    config.scheduler_config.enable_chunked_prefill = enable_chunked_prefill
    config.ec_events_config = None
    config.ec_manager_config = None

    layout = LoopLayout(
        num_loops=2,
        has_prelude=True,
        has_coda=True,
        variable_depth=False,
        supports_multimodal=True,
    )
    options = LoopRuntimeConfig(async_prefill_lookahead=prefill_lookahead)
    scheduler_cls = LoopAsyncScheduler if async_scheduling else LoopScheduler

    with (
        patch.object(LoopLayout, "from_model_config", return_value=layout),
        patch.object(LoopRuntimeConfig, "from_additional_config", return_value=options),
        patch.object(
            encoder_mod,
            "_resolve_multimodal_budget",
            return_value=(compute_budget, cache_size, allowed_modalities),
        ),
    ):
        return scheduler_cls(
            config,
            kv_cache_config,
            None,
            block_size,
            block_size,
            collect_stats=collect_stats,
        )


def test_glm_multimodal_config_gate_is_model_and_architecture_scoped() -> None:
    text_glm = SimpleNamespace(model_type="glm_loop_text")
    text_other = SimpleNamespace(model_type="inkling2_model")

    assert is_glm_loop_multimodal_model_config(
        SimpleNamespace(
            supports_multimodal_inputs=True,
            hf_text_config=text_glm,
            hf_config=SimpleNamespace(architectures=["GlmLoopForConditionalGeneration"]),
        )
    )
    assert not is_glm_loop_multimodal_model_config(
        SimpleNamespace(
            supports_multimodal_inputs=False,
            hf_text_config=text_glm,
            hf_config=SimpleNamespace(architectures=["GlmLoopForConditionalGeneration"]),
        )
    )
    assert not is_glm_loop_multimodal_model_config(
        SimpleNamespace(
            supports_multimodal_inputs=True,
            hf_text_config=text_glm,
            hf_config=SimpleNamespace(architectures=["GlmLoopForCausalLM"]),
        )
    )
    assert not is_glm_loop_multimodal_model_config(
        SimpleNamespace(
            supports_multimodal_inputs=True,
            hf_text_config=text_other,
            hf_config=SimpleNamespace(architectures=["InklingForConditionalGeneration"]),
        )
    )


def test_mm_validation_rejects_invalid_requests_and_keeps_non_mm_models_closed(
    scheduler_factory: Any, scheduler_config_factory: Any
) -> None:
    pytest.importorskip("vllm")
    from vllm.v1.engine import FinishReason

    # Non-MM Inkling scheduler must still reject mm_features cleanly.
    text_scheduler = scheduler_factory()
    text_scheduler.add_request(_mm_request("bad-non-mm", 8, [_mm_feature("img-0", 1, 3)]))
    assert not text_scheduler.has_request("bad-non-mm")
    outs = complete(text_scheduler, text_scheduler.schedule())
    assert outs[0].outputs[0].finish_reason == FinishReason.ERROR

    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=8,
        compute_budget=8,
        cache_size=6,
        disable_chunked_mm_input=True,
        allowed_modalities=frozenset({"image"}),
    )
    assert sched.max_num_encoder_input_tokens == 8
    assert sched.encoder_cache_manager is not None
    assert sched.max_mm_embeds_per_request is None

    invalid_cases = [
        # Unsupported modality (video disabled)
        _mm_request("bad-video", 8, [_mm_feature("v0", 0, 2, modality="video")]),
        # Out-of-bounds placeholder
        _mm_request("bad-oob", 6, [_mm_feature("i0", 4, 4)]),
        # Overlapping / unsorted placeholders
        _mm_request("bad-overlap", 10, [_mm_feature("i1", 2, 4), _mm_feature("i2", 4, 2)]),
        # Missing payload data
        _mm_request("bad-nodata", 8, [_mm_feature("i3", 1, 3, has_data=False)]),
        # Exceeds encoder cache size (7 > 6)
        _mm_request("bad-big", 10, [_mm_feature("i4", 0, 7)]),
        # Exceeds prefill_chunk_size when disable_chunked_mm_input=True
        _mm_request(
            "bad-nosplit",
            12,
            [_mm_feature("i5", 0, 9, is_embed=[True] * 4 + [False] * 5)],
        ),
        # Conflicting embed counts for same identifier within one request
        _mm_request("bad-dup-mismatch", 10, [_mm_feature("same", 0, 2), _mm_feature("same", 4, 3)]),
    ]
    for req in invalid_cases:
        sched.add_request(req)
        assert not sched.has_request(req.request_id), f"{req.request_id} should be rejected"

    # Prompt embeds remain rejected even when MM is enabled.
    prompt_embed_req = request("bad-embeds", prompt=[1, 2, 3, 4])
    prompt_embed_req.prompt_embeds = torch.zeros((4, 8))
    sched.add_request(prompt_embed_req)
    assert not sched.has_request("bad-embeds")

    rejected = complete(sched, sched.schedule())
    assert len(rejected[0].outputs) == len(invalid_cases) + 1
    assert all(out.finish_reason == FinishReason.ERROR for out in rejected[0].outputs)


def test_mm_schedule_time_hash_mismatch_fails_only_offending_request(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    from vllm.v1.engine import FinishReason

    sched = _make_mm_scheduler(scheduler_config_factory, compute_budget=16, cache_size=16)
    # Two requests arrive before either is cached, sharing a colliding hash with different counts.
    sched.add_request(_mm_request("good", 8, [_mm_feature("collide", 1, 3)], max_tokens=1))
    sched.add_request(_mm_request("bad", 8, [_mm_feature("collide", 1, 4)], max_tokens=1))
    assert sched.has_request("good") and sched.has_request("bad")

    plan = sched.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == {"good": 8}
    assert plan.scheduled_encoder_inputs == {"good": [0]}
    assert not sched.has_request("bad")

    outs = complete(sched, plan)
    assert any(
        o.request_id == "bad" and o.finish_reason == FinishReason.ERROR for o in outs[0].outputs
    )
    # "good" continues to completion cleanly.
    for _ in range(3):
        complete(sched, sched.schedule())
    assert not sched.has_request("good")


def test_mm_chunked_prefill_pins_item_until_final_covering_coda(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=8,
        compute_budget=16,
        cache_size=16,
    )
    # Prompt length 16 with image spanning [4, 12) across chunk 0 [0, 8) and chunk 1 [8, 16).
    req = _mm_request("r0", 16, [_mm_feature("img-span", 4, 8)], max_tokens=1)
    sched.add_request(req)
    mgr = sched.encoder_cache_manager

    # Chunk 0: PRELUDE encodes once; CORE[0], CORE[1], CODA carry no encoder inputs.
    p0 = sched.schedule()
    assert p0.op is LoopOp.PRELUDE
    assert p0.spans[0].token_start == 0 and p0.spans[0].token_count == 8
    assert p0.scheduled_encoder_inputs == {"r0": [0]}
    assert mgr.get_cached_input_ids(req) == {0}
    assert "img-span" not in mgr.freeable
    complete(sched, p0)

    for expected_op in (LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        step = sched.schedule()
        assert step.op is expected_op
        assert step.scheduled_encoder_inputs == {}
        complete(sched, step)

    # Chunk 0 CODA committed 8 tokens (< 12), so image MUST remain pinned!
    assert req.num_computed_tokens == 8
    assert mgr.get_cached_input_ids(req) == {0}
    assert "img-span" not in mgr.freeable

    # Chunk 1: PRELUDE reuses cached image without re-encoding.
    p1 = sched.schedule()
    assert p1.op is LoopOp.PRELUDE
    assert p1.spans[0].token_start == 8 and p1.spans[0].token_count == 8
    assert p1.scheduled_encoder_inputs == {}
    complete(sched, p1)

    for expected_op in (LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        step = sched.schedule()
        assert step.op is expected_op
        assert step.scheduled_encoder_inputs == {}
        complete(sched, step)

    # Chunk 1 CODA committed 16 >= 12 -> reference released, entry becomes freeable.
    assert req.num_computed_tokens == 16
    assert mgr.get_cached_input_ids(req) == set()
    assert "img-span" in mgr.freeable


def test_mm_dedup_within_and_across_requests_and_masked_positions(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=32,
        compute_budget=8,
        cache_size=8,
    )
    # Two identical images inside req A + one identical image inside req B -> charge only 4 once!
    req_a = _mm_request(
        "a",
        12,
        [_mm_feature("shared", 1, 4), _mm_feature("shared", 6, 4)],
        max_tokens=1,
    )
    req_b = _mm_request("b", 10, [_mm_feature("shared", 2, 4)], max_tokens=1)
    sched.add_request(req_a)
    sched.add_request(req_b)

    plan = sched.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == {"a": 12, "b": 10}
    # Only the first owner occurrence is sent to the vision encoder.
    assert plan.scheduled_encoder_inputs == {"a": [0]}
    mgr = sched.encoder_cache_manager
    assert mgr.num_free_slots == 4
    assert mgr.get_cached_input_ids(req_a) == {0, 1}
    assert mgr.get_cached_input_ids(req_b) == {0}
    complete(sched, plan)
    for _ in range(3):
        complete(sched, sched.schedule())
    assert "shared" in mgr.freeable

    # Masked placeholder: [False, False, True, True] at [4, 8). Chunk [0, 6) has zero embeds.
    sched_masked = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=6,
        compute_budget=4,
        cache_size=4,
    )
    masked = _mm_request(
        "m",
        10,
        [_mm_feature("masked-img", 4, 4, is_embed=[False, False, True, True])],
        max_tokens=1,
    )
    sched_masked.add_request(masked)
    c0 = sched_masked.schedule()
    assert c0.op is LoopOp.PRELUDE and c0.spans[0].token_count == 6
    assert c0.scheduled_encoder_inputs == {}
    complete(sched_masked, c0)
    for _ in range(3):
        complete(sched_masked, sched_masked.schedule())
    c1 = sched_masked.schedule()
    assert c1.op is LoopOp.PRELUDE and c1.spans[0].token_start == 6
    assert c1.scheduled_encoder_inputs == {"m": [0]}
    assert sched_masked.encoder_cache_manager.num_free_slots == 2
    complete(sched_masked, c1)
    for _ in range(3):
        complete(sched_masked, sched_masked.schedule())
    assert "masked-img" in sched_masked.encoder_cache_manager.freeable


def test_mm_disable_chunked_mm_input_clips_before_and_defers_inside(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=6,
        compute_budget=8,
        cache_size=8,
        disable_chunked_mm_input=True,
    )
    # Image occupies [4, 8) (length 4 <= chunk 6), so [0, 6) partially overlaps -> clips to [0, 4).
    req = _mm_request("r", 10, [_mm_feature("no-split", 4, 4)], max_tokens=1)
    sched.add_request(req)
    p0 = sched.schedule()
    assert p0.op is LoopOp.PRELUDE
    assert (p0.spans[0].token_start, p0.spans[0].token_count) == (0, 4)
    assert p0.scheduled_encoder_inputs == {}
    complete(sched, p0)
    for _ in range(3):
        complete(sched, sched.schedule())
    # Next chunk [4, 10) fits the entire [4, 8) image.
    p1 = sched.schedule()
    assert p1.op is LoopOp.PRELUDE
    assert (p1.spans[0].token_start, p1.spans[0].token_count) == (4, 6)
    assert p1.scheduled_encoder_inputs == {"r": [0]}


def test_mm_rollback_on_kv_failure_and_conditional_candidate_leaves_zero_leaks(
    scheduler_config_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("vllm")
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=16,
        compute_budget=16,
        cache_size=8,
    )
    mgr = sched.encoder_cache_manager

    # Seed one freeable entry so speculative eviction bugs would immediately surface.
    warm = _mm_request("warm", 6, [_mm_feature("warm-img", 0, 4)], max_tokens=1)
    sched.add_request(warm)
    for _ in range(4):
        complete(sched, sched.schedule())
    assert list(mgr.freeable) == ["warm-img"]
    assert mgr.num_free_slots == 4 and mgr.num_freeable_slots == 8

    # 1. KV reservation fails for an MM request that would otherwise evict warm-img.
    blocked = _mm_request("blocked", 8, [_mm_feature("new-img", 0, 6)], max_tokens=1)
    sched.add_request(blocked)
    orig_alloc = sched._kv_cache_manager.allocate_slots
    monkeypatch.setattr(sched._kv_cache_manager, "allocate_slots", lambda *a, **kw: None)
    empty = sched.schedule()
    assert not empty.spans
    assert not empty.scheduled_encoder_inputs
    assert not empty.free_encoder_mm_hashes
    assert list(mgr.freeable) == ["warm-img"]
    assert "new-img" not in mgr.cached
    assert mgr.num_free_slots == 4 and mgr.num_freeable_slots == 8
    monkeypatch.setattr(sched._kv_cache_manager, "allocate_slots", orig_alloc)

    # 2. Conditional candidate reserves req A (with image), fails req B, rolls back A cleanly.
    sched.finish_requests("blocked", aborted())
    req_a = _mm_request("cond-a", 6, [_mm_feature("img-a", 0, 5)], max_tokens=1)
    req_b = _mm_request("cond-b", 6, [_mm_feature("img-b", 0, 3)], max_tokens=1)
    sched.add_request(req_a)
    sched.add_request(req_b)

    # Force PRELUDE_FOR_CORE_REFILL-style conditional rollback by wrapping _reserve_batch.
    from vllm_rlt.core.batch_builder import BatchCandidate, LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    sched._encoder.begin_dispatch()
    try:
        ready = sched._collect_ready_work(False, sched._prefill_capacity())
        builder = LoopBatchBuilder(sched, ReadyQueueView(sched, ready), sched._prefill_capacity())
        cand = BatchCandidate(tuple(ready), require_prefill=True)
        monkeypatch.setattr(
            sched._kv_cache_manager,
            "allocate_slots",
            lambda r, *a, **kw: None if r.request_id == "cond-b" else orig_alloc(r, *a, **kw),
        )
        monkeypatch.setattr(builder, "is_candidate_valid", lambda *a, **kw: False)
        sel, admitted = sched._reserve_batch(
            builder, ScheduleOp.PRELUDE_FOR_CORE_REFILL, cand, {}, set()
        )
        assert not sel and not admitted
        assert sched._encoder._dispatch is not None
        assert sched._encoder._dispatch.accepted_spans == []
        assert list(mgr.freeable) == ["warm-img"]
        assert "img-a" not in mgr.cached and "img-b" not in mgr.cached
        assert mgr.num_free_slots == 4 and mgr.num_freeable_slots == 8
    finally:
        sched._encoder.end_dispatch()


def test_mm_cache_pressure_eviction_shared_holders_no_false_kv_preemption_and_reset(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    # Capacity fits exactly one 4-embed image at a time.
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_seqs=4,
        max_num_batched_tokens=16,
        compute_budget=4,
        cache_size=4,
        collect_stats=True,
    )
    mgr = sched.encoder_cache_manager

    # Shared hash holders: A (8 toks) and A2 (12 toks, chunked at 8+4) both pin img-A;
    # A2's img-A placeholder [6, 10) spans its chunk boundary so A2 keeps img-A pinned after A ends!
    req_a = _mm_request("a", 8, [_mm_feature("img-A", 0, 4)], max_tokens=1)
    req_a2 = _mm_request("a2", 12, [_mm_feature("img-A", 6, 4)], max_tokens=1)
    req_b = _mm_request("b", 8, [_mm_feature("img-B", 0, 4)], max_tokens=1)
    sched.add_request(req_a)
    sched.add_request(req_a2)
    sched.add_request(req_b)

    # Dispatch 1: A (8) and A2 chunk 0 (8) share img-A; B deferred by encoder capacity (not KV).
    p0 = sched.schedule()
    assert p0.op is LoopOp.PRELUDE
    assert p0.num_scheduled_tokens == {"a": 8, "a2": 8}
    assert p0.scheduled_encoder_inputs == {"a": [0]}
    assert sched._num_preempted_reqs == 0
    complete(sched, p0)

    # Drive A and A2 chunk 0 through CORE[0], CORE[1], CODA; B stays waiting without preempting KV.
    for _ in range(3):
        step = sched.schedule()
        assert step.op in (LoopOp.CORE, LoopOp.CODA)
        assert sched._num_preempted_reqs == 0
        complete(sched, step)

    # A finished, but A2 still pins img-A across [6, 10) (committed=8 < 10) -> NOT freeable yet!
    assert not sched.has_request("a") and sched.has_request("a2")
    assert "img-A" not in mgr.freeable

    # A2 chunk 1 [8, 12) hits cached img-A, finishes CODA, and ONLY THEN frees img-A!
    p_a2_c1 = sched.schedule()
    assert p_a2_c1.op is LoopOp.PRELUDE and p_a2_c1.num_scheduled_tokens == {"a2": 4}
    assert p_a2_c1.scheduled_encoder_inputs == {}
    complete(sched, p_a2_c1)
    for _ in range(3):
        complete(sched, sched.schedule())
    assert not sched.has_request("a2")
    assert "img-A" in mgr.freeable

    # Now B evicts img-A, emits free_encoder_mm_hashes=["img-A"], and encodes img-B.
    pb = sched.schedule()
    assert pb.op is LoopOp.PRELUDE
    assert pb.num_scheduled_tokens == {"b": 8}
    assert pb.scheduled_encoder_inputs == {"b": [0]}
    assert pb.free_encoder_mm_hashes == ["img-A"]
    assert sched._num_preempted_reqs == 0
    complete(sched, pb)
    for _ in range(3):
        complete(sched, sched.schedule())
    assert not sched.has_request("b")
    assert "img-B" in mgr.freeable

    # reset_encoder_cache clears logical cache and restores full capacity.
    sched.reset_encoder_cache()
    assert mgr.cached == {}
    assert mgr.num_free_slots == 4 and mgr.num_freeable_slots == 4


def test_mm_preemption_releases_refs_and_replays_cleanly_after_eviction(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    from vllm.v1.request import RequestStatus

    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        compute_budget=8,
        cache_size=4,
    )
    mgr = sched.encoder_cache_manager
    victim = _mm_request("victim", 12, [_mm_feature("img-v", 0, 4)], max_tokens=1)
    sched.add_request(victim)
    # Run PRELUDE for chunk 0 [0, 8), then preempt victim while sitting at CORE[0].
    p0 = sched.schedule()
    assert p0.scheduled_encoder_inputs == {"victim": [0]}
    complete(sched, p0)
    assert "img-v" not in mgr.freeable

    sched._preempt_request(sched._request_states["victim"])
    assert victim.status == RequestStatus.PREEMPTED
    assert victim.num_computed_tokens == 0
    assert len(victim.mm_features) == 1 and victim.mm_features[0].data is not None
    assert "img-v" in mgr.freeable

    # Another request evicts img-v from encoder cache.
    other = _mm_request("other", 6, [_mm_feature("img-o", 0, 4)], max_tokens=1)
    other.arrival_time = -1.0  # Admitted ahead of preempted victim.
    sched.add_request(other)
    p_other = sched.schedule()
    assert p_other.num_scheduled_tokens == {"other": 6}
    assert p_other.free_encoder_mm_hashes == ["img-v"]
    assert p_other.scheduled_encoder_inputs == {"other": [0]}
    complete(sched, p_other)
    for _ in range(3):
        complete(sched, sched.schedule())

    # Victim readmits, re-encodes img-v from preserved payload, and completes both chunks.
    p_replay = sched.schedule()
    assert p_replay.op is LoopOp.PRELUDE
    assert p_replay.num_scheduled_tokens == {"victim": 8}
    assert p_replay.free_encoder_mm_hashes == ["img-o"]
    assert p_replay.scheduled_encoder_inputs == {"victim": [0]}
    assert [r.req_id for r in p_replay.scheduled_new_reqs] == ["victim"]
    complete(sched, p_replay)
    while sched.has_request("victim"):
        complete(sched, sched.schedule())
    assert "img-v" in mgr.freeable


def test_mm_async_prefill_lookahead_and_inflight_abort_cleanup(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        async_scheduling=True,
        prefill_lookahead=True,
        max_num_batched_tokens=8,
        compute_budget=16,
        cache_size=16,
    )
    mgr = sched.encoder_cache_manager
    # Image 0 spans [4, 12) across chunks [0, 8) and [8, 16); Image 1 is [12, 16).
    req = _mm_request(
        "async-r",
        16,
        [_mm_feature("img-0", 4, 8), _mm_feature("img-1", 12, 4)],
        max_tokens=1,
    )
    sched.add_request(req)

    inflight: deque[LoopSchedulerOutput] = deque()
    # Dispatch Chunk 0: PRELUDE, CORE[0], CORE[1], CODA without completing yet!
    for expected_op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        out = sched.schedule()
        assert out.op is expected_op
        if expected_op is LoopOp.PRELUDE:
            assert out.scheduled_encoder_inputs == {"async-r": [0]}
        else:
            assert out.scheduled_encoder_inputs == {}
        inflight.append(out)

    # Lookahead dispatches Chunk 1 PRELUDE [8, 16) BEFORE Chunk 0 CODA receipt arrives.
    lookahead = sched.schedule()
    assert lookahead.op is LoopOp.PRELUDE
    assert (lookahead.spans[0].token_start, lookahead.spans[0].token_count) == (8, 8)
    # img-0 is still pinned (cache hit!), only img-1 is scheduled to encode.
    assert lookahead.scheduled_encoder_inputs == {"async-r": [1]}
    assert lookahead.scheduled_cached_reqs.num_computed_tokens == [8]
    inflight.append(lookahead)

    # Abort while all 5 submissions are in flight: encoder refs stay held until receipts drain.
    sched.finish_requests("async-r", aborted())
    assert mgr.get_cached_input_ids(req) == {0, 1}
    while len(inflight) > 1:
        complete(sched, inflight.popleft())
        assert mgr.get_cached_input_ids(req) == {0, 1}
    complete(sched, inflight.popleft())
    assert not sched.has_request("async-r")
    assert mgr.get_cached_input_ids(req) == set()
    assert set(mgr.freeable) == {"img-0", "img-1"}


def test_mm_prefix_hit_passes_uses_mrope_to_new_request_data(
    scheduler_config_factory: Any,
) -> None:
    pytest.importorskip("vllm")
    import inspect

    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.output import NewRequestData

    if "uses_mrope" not in inspect.signature(NewRequestData.from_request).parameters:
        pytest.skip("installed vLLM NewRequestData.from_request lacks uses_mrope")

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    sched = _make_mm_scheduler(
        scheduler_config_factory,
        prefix=True,
        max_num_batched_tokens=16,
        block_size=4,
        uses_mrope=True,
    )
    # Warm prefix cache for tokens [1..8] with image at [0, 4).
    warm = _mm_request(
        "warm",
        8,
        [_mm_feature("img-prefix", 0, 4, keep_on_cpu_meta=True)],
        max_tokens=1,
        block_hasher=hasher,
    )
    sched.add_request(warm)
    for _ in range(4):
        complete(sched, sched.schedule())

    # Second request hits prefix [0, 4); MRoPE metadata (image_grid_thw) must survive stripping!
    hit_req = _mm_request(
        "hit",
        8,
        [_mm_feature("img-prefix", 0, 4, keep_on_cpu_meta=True)],
        max_tokens=1,
        block_hasher=hasher,
    )
    sched.add_request(hit_req)
    plan = sched.schedule()
    assert plan.spans[0].token_start == 4 and plan.spans[0].token_count == 4
    assert plan.scheduled_encoder_inputs == {}
    new_req = plan.scheduled_new_reqs[0]
    assert new_req.num_computed_tokens == 4
    assert new_req.mm_features[0].data is not None
    assert "image_grid_thw" in new_req.mm_features[0].data
    assert "pixel_values" not in new_req.mm_features[0].data


def test_worker_group_scheduler_output_owns_encoder_lifecycle_and_guards_non_prelude() -> None:
    pytest.importorskip("vllm")
    from vllm_rlt.worker.model_runner import LoopModelRunner

    output = LoopSchedulerOutput.for_step(
        LoopOp.PRELUDE,
        (
            LoopSpan("req-a", 0, 4, 0, prefill=True),
            LoopSpan("req-b", 0, 6, 0, prefill=True),
        ),
    )
    output.scheduled_encoder_inputs = {"req-a": [0], "req-b": [0, 1]}
    output.free_encoder_mm_hashes = ["old-hash"]
    output.finished_req_ids = {"done-0"}
    output_field_names = {f.name for f in fields(LoopSchedulerOutput)}
    if "encoder_input_updates" in output_field_names:
        output.encoder_input_updates = {"req-a": {0: None}}
    if "preempted_req_ids" in output_field_names:
        output.preempted_req_ids = {"preempt-0"}

    g0 = LoopModelRunner._build_group_scheduler_output(output, (output.spans[0],), first=True)
    g1 = LoopModelRunner._build_group_scheduler_output(output, (output.spans[1],), first=False)

    assert g0.scheduled_encoder_inputs == {"req-a": [0]}
    assert g1.scheduled_encoder_inputs == {"req-b": [0, 1]}
    assert g0.free_encoder_mm_hashes == ["old-hash"] and g1.free_encoder_mm_hashes == []
    assert g0.finished_req_ids == {"done-0"} and g1.finished_req_ids == set()
    if "encoder_input_updates" in output_field_names:
        assert g0.encoder_input_updates == {"req-a": {0: None}}
        assert g1.encoder_input_updates == {}
    if "preempted_req_ids" in output_field_names:
        assert g0.preempted_req_ids == {"preempt-0"}
        assert g1.preempted_req_ids is None

    # Non-PRELUDE group split always clears scheduled_encoder_inputs.
    core_out = LoopSchedulerOutput.for_step(
        LoopOp.CORE,
        (LoopSpan("req-a", 0, 4, 0, prefill=True),),
    )
    core_out.scheduled_encoder_inputs = {"req-a": [0]}
    g_core = LoopModelRunner._build_group_scheduler_output(core_out, core_out.spans, first=True)
    assert g_core.scheduled_encoder_inputs == {}

    # Single-group execute_model rejects non-PRELUDE scheduled_encoder_inputs before dispatch.
    runner = object.__new__(LoopModelRunner)
    runner.kv_connector = object()
    runner.model = SimpleNamespace(rlt_loop_ops=True)
    runner._loop_input_builder = SimpleNamespace(clear_prepared_batch=lambda: None)
    runner._loop_states = {}
    runner._draft_states = {}
    runner._trace_steps = False
    runner._pending_loop_output = None
    runner._packed_cross_depth_decode = False
    runner._prefill_pipeline = False
    runner._piggyback_draft_coda = False
    runner._async_scheduling = False
    runner._loop_cudagraph_manager = None
    runner.fast_prefill = None
    runner._decode_pipeline = False
    runner.pcp_manager = None
    runner.dcp_size = 1
    runner.ubatch_runner = None
    runner.speculator = None
    with pytest.raises(RuntimeError, match="core dispatch must not carry scheduled_encoder_inputs"):
        runner.execute_model(core_out)


@torch.inference_mode()
def test_glm54_mrope_2d_positions_and_poisoned_non_prelude_dummy_embeds() -> None:
    """Verify non-contiguous (3, T) MRoPE positions, row permutation, and poisoned dummy embeds."""
    from tests.plugin.test_glm_loop import _MockGlmBackbone
    from vllm_rlt.worker.loop_execution import LoopExecution, LoopStateStore

    torch.manual_seed(123)
    model = _MockGlmBackbone(hidden_size=16, cycles=2, mlp_reduced=True)

    # Simulate an image request A (3 tokens with distinct T/H/W coords) + text request B (2 tokens).
    embeds_a = torch.randn(3, 16)
    pos_a_3d = torch.tensor([[0, 1, 1], [0, 2, 3], [0, 4, 5]], dtype=torch.long)
    embeds_b = torch.randn(2, 16)
    pos_b_3d = torch.tensor([[10, 11], [10, 11], [10, 11]], dtype=torch.long)

    # Monolithic reference using pre-merged embeddings and (3, T) positions.
    ref_a = model.forward_native(torch.zeros(3, dtype=torch.long), pos_a_3d, inputs_embeds=embeds_a)
    ref_b = model.forward_native(torch.zeros(2, dtype=torch.long), pos_b_3d, inputs_embeds=embeds_b)

    store: LoopStateStore = {}
    sa = LoopSpan("req-mm", 0, 3, 0, prefill=True)
    sb = LoopSpan("req-txt", 10, 2, 0, prefill=False)

    # Non-contiguous (3, T) views like MRv2 RopeState.get_positions().
    def _non_contig_3d(p: torch.Tensor) -> torch.Tensor:
        buf = torch.full((3, p.shape[1] + 4), -999, dtype=torch.long)
        buf[:, : p.shape[1]] = p
        view = buf[:, : p.shape[1]]
        assert not view.is_contiguous()
        return view

    # 1. PRELUDE with [A, B] receives actual merged embeddings + non-contiguous (3, T) MRoPE.
    step_pre = LoopExecution(LoopOp.PRELUDE, (sa, sb), store, {})
    step_pre.ordered_spans = (sa, sb)
    model.run_stage(
        step_pre,
        None,
        _non_contig_3d(torch.cat([pos_a_3d, pos_b_3d], dim=1)),
        inputs_embeds=torch.cat([embeds_a, embeds_b], dim=0),
    )

    # 2. CORE[0] & CORE[1] with permuted [B, A], padded tail, and NaN-poisoned dummy embeds!
    poison = torch.full((8, 16), float("nan"))
    for depth in range(2):
        sa_c = LoopSpan("req-mm", 0, 3, depth, prefill=True, last_core=(depth == 1))
        sb_c = LoopSpan("req-txt", 10, 2, depth, prefill=False, last_core=(depth == 1))
        order = (sb_c, sa_c) if depth == 1 else (sa_c, sb_c)
        live_pos = torch.cat([pos_b_3d, pos_a_3d] if depth == 1 else [pos_a_3d, pos_b_3d], dim=1)
        padded_pos = _non_contig_3d(torch.cat([live_pos, torch.zeros((3, 3), dtype=torch.long)], 1))
        step_core = LoopExecution(LoopOp.CORE, order, store, {})
        step_core.ordered_spans = order
        model.run_stage(step_core, None, padded_pos, inputs_embeds=poison)

    # 3. CODA with [B, A] and NaN-poisoned dummy embeds -> exact parity with monolithic reference!
    sa_d = LoopSpan("req-mm", 0, 3, 0, prefill=True, sample=True)
    sb_d = LoopSpan("req-txt", 10, 2, 0, prefill=False, sample=True)
    step_coda = LoopExecution(LoopOp.CODA, (sb_d, sa_d), store, {})
    step_coda.ordered_spans = (sb_d, sa_d)
    out_ba = model.run_stage(
        step_coda,
        None,
        _non_contig_3d(torch.cat([pos_b_3d, pos_a_3d], dim=1)),
        inputs_embeds=poison[:5],
    )

    assert store == {}
    torch.testing.assert_close(out_ba[:2], ref_b, atol=1e-6, rtol=0)
    torch.testing.assert_close(out_ba[2:5], ref_a, atol=1e-6, rtol=0)


def test_glm_loop_model_state_prepare_inputs_embeds_stage_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PRELUDE delegates to super() even on cache hits; CORE/CODA reject encoder inputs."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.glm_loop.model_state import LoopGlmModelState
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    state = object.__new__(LoopGlmModelState)
    state.supports_mm_inputs = True
    super_calls: list[dict[str, list[int]]] = []
    dummy_calls: list[int] = []

    def _fake_super(
        self: Any,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: Any,
        req_states: Any,
    ) -> torch.Tensor:
        del self, input_batch, req_states
        super_calls.append(dict(scheduled_encoder_inputs))
        return torch.ones((4, 8))

    monkeypatch.setattr(DefaultModelState, "prepare_inputs_embeds", _fake_super)
    monkeypatch.setattr(
        state,
        "dummy_inputs_embeds",
        lambda n: (dummy_calls.append(n), torch.zeros((n, 8)))[1],
    )
    batch = SimpleNamespace(num_tokens_after_padding=4)

    # PRELUDE with empty scheduled_encoder_inputs (cache hit) MUST still call super().
    tok = loop_execution.set(LoopExecution(LoopOp.PRELUDE, (), {}, {}))
    try:
        out = state.prepare_inputs_embeds({}, batch, None)  # type: ignore[arg-type]
        assert out.shape == (4, 8) and super_calls == [{}]
    finally:
        loop_execution.reset(tok)

    # CORE with empty scheduled_encoder_inputs returns dummy buffer without calling super().
    tok = loop_execution.set(LoopExecution(LoopOp.CORE, (), {}, {}))
    try:
        out = state.prepare_inputs_embeds({}, batch, None)  # type: ignore[arg-type]
        assert out.shape == (4, 8) and dummy_calls == [4] and len(super_calls) == 1
        with pytest.raises(RuntimeError, match="core stage must not receive"):
            state.prepare_inputs_embeds({"req-a": [0]}, batch, None)  # type: ignore[arg-type]
    finally:
        loop_execution.reset(tok)


def test_glm_conditional_generation_forward_routes_2d_mrope_and_ignores_core_embeds() -> None:
    """Conditional wrapper forwards (3, T) positions and ignores non-PRELUDE embeds."""
    pytest.importorskip("vllm.models.glm_loop")
    from vllm_rlt.models.glm_loop.model import LoopGlmForConditionalGeneration, LoopGlmModel
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    seen: list[tuple[LoopOp, torch.Tensor | None, tuple[int, ...], torch.Tensor | None]] = []

    lm_model = object.__new__(LoopGlmModel)
    torch.nn.Module.__init__(lm_model)
    lm_model.aux_hidden_state_layers = ()
    lm_model._anchor_topk_buffers = {}
    lm_model._topk_plan = SimpleNamespace()
    lm_model._step_cache = None
    lm_model._next_norms = ()
    lm_model._next_norms_bound = True
    lm_model._bind_next_norms = lambda: None

    def _rec_prelude(step: Any, ids: Any, pos: Any, emb: Any, prepared: Any) -> torch.Tensor:
        del step, prepared
        seen.append((LoopOp.PRELUDE, ids, tuple(pos.shape), emb))
        return torch.ones((pos.shape[-1], 8))

    def _rec_core(step: Any, pos: Any, prepared: Any) -> torch.Tensor:
        del step, prepared
        seen.append((LoopOp.CORE, None, tuple(pos.shape), None))
        return torch.ones((pos.shape[-1], 8))

    def _rec_coda(step: Any, pos: Any, prepared: Any) -> torch.Tensor:
        del step, prepared
        seen.append((LoopOp.CODA, None, tuple(pos.shape), None))
        return torch.ones((pos.shape[-1], 8))

    lm_model._forward_prelude = _rec_prelude
    lm_model._forward_core = _rec_core
    lm_model._forward_coda = _rec_coda

    wrapper = object.__new__(LoopGlmForConditionalGeneration)
    wrapper.language_model = SimpleNamespace(model=lm_model)

    pos_3d = torch.zeros((3, 5), dtype=torch.long)
    merged_emb = torch.randn((5, 8))
    poison_emb = torch.full((5, 8), float("nan"))

    for op, emb in (
        (LoopOp.PRELUDE, merged_emb),
        (LoopOp.CORE, poison_emb),
        (LoopOp.CODA, poison_emb),
    ):
        tok = loop_execution.set(LoopExecution(op, (), {}, {}))
        try:
            out = wrapper.forward(None, pos_3d, inputs_embeds=emb)
            assert out.shape == (5, 8) and torch.isfinite(out).all()
        finally:
            loop_execution.reset(tok)

    assert seen[0][0] is LoopOp.PRELUDE and seen[0][2] == (3, 5) and seen[0][3] is merged_emb
    assert seen[1] == (LoopOp.CORE, None, (3, 5), None)
    assert seen[2] == (LoopOp.CODA, None, (3, 5), None)


def test_mm_prelude_extension_error_does_not_corrupt_selected_chunk_or_running_count(
    scheduler_config_factory: Any,
) -> None:
    """Schedule-time encoder error on a prelude extension defers rejection to next dispatch."""
    pytest.importorskip("vllm")
    from vllm.v1.engine import FinishReason

    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=8,
        compute_budget=16,
        cache_size=16,
    )
    # Enable prefill pipelining so LoopBatchBuilder.prelude_extensions() actually attempts chunk 1.
    sched._mixed_prefill_core = True
    mgr = sched.encoder_cache_manager
    # Req R has chunk 0 [0, 8) with img-ok (4 embeds) and chunk 1 [8, 16) with img-bad (3 embeds).
    req_r = _mm_request(
        "r-ext",
        16,
        [_mm_feature("img-ok", 0, 4), _mm_feature("img-bad", 8, 3)],
        max_tokens=1,
    )
    # Req C arrives first with conflicting embed count for img-bad (4 embeds).
    req_c = _mm_request("r-owner", 8, [_mm_feature("img-bad", 0, 4)], max_tokens=1)
    sched.add_request(req_c)
    sched.add_request(req_r)

    # Dispatch 1: r-owner claims img-bad (4 embeds); r-ext admits chunk 0 [0, 8) (img-ok);
    # prelude_extensions attempts chunk 1 [8, 16) for r-ext (remaining budget=8) and hits the
    # img-bad embed-count mismatch, which MUST defer rejection without corrupting chunk 0!
    p0 = sched.schedule()
    assert p0.op is LoopOp.PRELUDE
    assert p0.num_scheduled_tokens == {"r-owner": 8, "r-ext": 8}
    assert p0.scheduled_encoder_inputs == {"r-owner": [0], "r-ext": [0]}
    assert "r-ext" not in p0.finished_req_ids
    assert sched.has_request("r-ext")
    assert sched._kv_cache_manager.get_block_ids("r-ext")[0]
    complete(sched, p0)

    # Finish chunk 0 for both requests.
    for _ in range(3):
        complete(sched, sched.schedule())
    assert not sched.has_request("r-owner")
    assert sched.has_request("r-ext") and req_r.num_computed_tokens == 8

    # Direct check: rejecting a RUNNING request keeps _cached_num_running accurate.
    sched._refresh_num_running()
    assert sched._cached_num_running == 1
    sched._encoder.begin_dispatch()
    try:
        assert (
            sched._reserve_span(sched._request_states["r-ext"], 8, [], allow_preemption=False)
            is None
        )
        assert sched._cached_num_running == 0
        assert not sched.has_request("r-ext")
    finally:
        sched._encoder.end_dispatch()
        sched._cached_num_running = None

    p_err = sched.schedule()
    assert not p_err.spans
    outs = complete(sched, p_err)
    assert any(
        o.request_id == "r-ext" and o.finish_reason == FinishReason.ERROR for o in outs[0].outputs
    )
    assert mgr.get_cached_input_ids(req_r) == set()


def test_mm_conditional_rollback_unpoisons_encoder_blocked_and_failed_entries(
    scheduler_config_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rolling back a conditional candidate must clear tentative failed/encoder_blocked marks."""
    pytest.importorskip("vllm")
    from vllm_rlt.core.batch_builder import BatchCandidate, LoopBatchBuilder
    from vllm_rlt.core.ready_queue import ReadyQueueView
    from vllm_rlt.core.scheduling_policy import ScheduleOp

    sched = _make_mm_scheduler(
        scheduler_config_factory,
        max_num_batched_tokens=16,
        compute_budget=4,
        cache_size=4,
    )
    req_a = _mm_request("a", 6, [_mm_feature("img-a", 0, 4)], max_tokens=1)
    req_b = _mm_request("b", 6, [_mm_feature("img-b", 0, 4)], max_tokens=1)
    sched.add_request(req_a)
    sched.add_request(req_b)

    sched._encoder.begin_dispatch()
    try:
        ready = sched._collect_ready_work(False, sched._prefill_capacity())
        builder = LoopBatchBuilder(sched, ReadyQueueView(sched, ready), sched._prefill_capacity())
        cand = BatchCandidate(tuple(ready), require_prefill=True)
        monkeypatch.setattr(builder, "is_candidate_valid", lambda *a, **kw: False)
        failed: dict[str, Any] = {}
        encoder_blocked: set[str] = set()
        sel, admitted = sched._reserve_batch(
            builder, ScheduleOp.PRELUDE_FOR_CORE_REFILL, cand, failed, encoder_blocked
        )
        assert not sel and not admitted
        # B only failed because A tentatively consumed all 4 encoder slots; both maps must be clean!
        assert "b" not in failed
        assert "b" not in encoder_blocked
    finally:
        sched._encoder.end_dispatch()
