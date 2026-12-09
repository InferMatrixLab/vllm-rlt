"""Focused CPU tests for Ouro adaptive fast path and shared KV view."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._scheduler_helpers import CORE, request, seed
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


def _make_config(
    *,
    backend="TRITON_ATTN",
    backend_per_kind=None,
    cache_dtype="auto",
    block_outermost=False,
    extensible=False,
    sliding_window=None,
    world_size=1,
    lora=False,
):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    layout = SimpleNamespace(
        is_block_outermost=block_outermost, is_block_compact=not block_outermost
    )
    overrides = {k: getattr(AttentionBackendEnum, v) for k, v in (backend_per_kind or {}).items()}
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="ouro", total_ut_steps=4, sliding_window=sliding_window
            )
        ),
        attention_config=SimpleNamespace(
            backend=getattr(AttentionBackendEnum, backend), backend_per_kind=overrides
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            kv_cache_layout="LBNHC",
            enable_extensible_kv_cache=extensible,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        parallel_config=SimpleNamespace(
            world_size=world_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
        lora_config=object() if lora else None,
        speculative_config=None,
    )


def test_supports_ouro_packed_decode_gates_backend_dtype_layout_and_groups():
    pytest.importorskip("vllm")
    from vllm_rlt.config import supports_ouro_packed_decode

    assert supports_ouro_packed_decode(_make_config())
    assert supports_ouro_packed_decode(_make_config(cache_dtype="fp8_per_token_head"))
    assert not supports_ouro_packed_decode(_make_config(backend="FLASH_ATTN"))
    assert not supports_ouro_packed_decode(_make_config(cache_dtype="fp8"))
    assert not supports_ouro_packed_decode(_make_config(cache_dtype="fp8_e5m2"))
    assert not supports_ouro_packed_decode(_make_config(cache_dtype="nvfp4"))
    assert not supports_ouro_packed_decode(_make_config(block_outermost=True))
    assert not supports_ouro_packed_decode(_make_config(extensible=True))
    assert not supports_ouro_packed_decode(
        _make_config(), SimpleNamespace(kv_cache_groups=[object(), object()])
    )
    assert not supports_ouro_packed_decode(
        _make_config(),
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(distinct_specs=(object(), object()))]),
    )
    assert not supports_ouro_packed_decode(
        _make_config(
            backend="TRITON_ATTN",
            backend_per_kind={"sliding_window": "FLASH_ATTN"},
            sliding_window=1024,
        )
    )
    assert supports_ouro_packed_decode(
        _make_config(
            backend="FLASH_ATTN",
            backend_per_kind={"sliding_window": "TRITON_ATTN"},
            sliding_window=1024,
        )
    )
    assert not supports_ouro_packed_decode(_make_config(world_size=2))
    assert not supports_ouro_packed_decode(_make_config(lora=True))


def test_ouro_async_scheduler_holds_peer_adaptive_but_runs_independent_work(
    batch_scheduler_factory,
):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = batch_scheduler_factory(ouro=True, slots=8, tokens=16, async_scheduling=True)
    s._packed_ouro_decode = True
    seed(s, "a0", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    seed(s, "a1", CORE, 1, depth=0, decode=True, prompt=[1, 2], max_tokens=4, threshold=0.5)
    assert s.should_schedule() is True
    out = s.schedule()
    assert {sp.request_id for sp in out.spans} == {"a0", "a1"}

    # Peer adaptive work is held while the adaptive pass is in flight.
    s.add_request(request("a2", prompt=[1, 2], max_tokens=4, threshold=0.5))
    assert s.should_schedule() is False

    # Independent deterministic work immediately uses the free async slot.
    s.add_request(request("det", prompt=[1, 2], max_tokens=4))
    assert s.should_schedule() is True
    det_out = s.schedule()
    assert [sp.request_id for sp in det_out.spans] == ["det"]

    # Completing the adaptive pass re-enables peer adaptive scheduling.
    s.update_from_output(
        out, LoopModelRunnerOutput(req_ids=["a0", "a1"], sampled_token_ids=[[], []])
    )
    assert s.should_schedule() is True


def test_ouro_vectorized_adaptive_exits_and_final_loop_early_return():
    pytest.importorskip("vllm")
    from vllm_rlt.models import ouro

    hidden_size = 4

    class _FakeLayer:
        def __call__(self, positions, hidden_states, residual, depth):
            return hidden_states + (depth + 1) * 1.0, residual, hidden_states, hidden_states

    gate_calls = []

    def _gate(h):
        gate_calls.append(h.shape[0])
        return torch.zeros((h.shape[0], 1), dtype=h.dtype)

    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4, hidden_size=hidden_size)
    model._kv_layers_cache = None
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: (ids.float() + 1.0).unsqueeze(-1).expand(-1, hidden_size),
        layers=[_FakeLayer()],
        norm=lambda h, r: (h, r),
        early_exit_gate=_gate,
    )

    states: dict[str, dict[int, object]] = {}
    # Depth 0 with heterogeneous thresholds: r0 (thresh=0.4, min_loops=1) exits; r1 continues.
    s0 = LoopExecution(
        LoopOp.CORE,
        (
            LoopSpan("r0", 2, 1, 0, exit_threshold=0.4, min_loops=1),
            LoopSpan("r1", 2, 1, 0, exit_threshold=0.6, min_loops=1),
        ),
        states,
        {},
    )
    s0.ordered_spans = s0.spans
    ctx = loop_execution.set(s0)
    try:
        model._backfill = lambda *args, **kwargs: None
        model(torch.tensor([1, 2]), torch.tensor([2, 2]))
    finally:
        loop_execution.reset(ctx)
    assert s0.exit_depths == {"r0": 0}
    assert "r1" in states and "r0" not in states
    assert gate_calls == [2]

    # Final loop (d=3, last_core=True): records exit_depths without running early_exit_gate.
    s_last = LoopExecution(
        LoopOp.CORE,
        (LoopSpan("r1", 2, 1, 3, last_core=True, exit_threshold=0.6, min_loops=1),),
        states,
        {},
    )
    s_last.ordered_spans = s_last.spans
    ctx = loop_execution.set(s_last)
    try:
        model(torch.tensor([0]), torch.tensor([2]))
    finally:
        loop_execution.reset(ctx)
    assert s_last.exit_depths == {"r1": 3}
    assert gate_calls == [2]


def test_shared_kv_cache_view_route_clamp(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import kv_cache_view

    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *args: launched.append(grid)

    monkeypatch.setattr(kv_cache_view, "_route_pages", _FakeKernel())
    view = kv_cache_view._PagedView(torch.zeros((8, 1, 4, 2)), (0, 4))

    @dataclass
    class _Meta:
        block_table: torch.Tensor
        slot_mapping: torch.Tensor

    entries = tuple(
        _Meta(
            block_table=torch.zeros((2, 3), dtype=torch.int32),
            slot_mapping=torch.zeros(6, dtype=torch.int64),
        )
        for _ in range(2)
    )
    routed = kv_cache_view.route_kv_pages(
        view, entries, torch.zeros(6, dtype=torch.long), torch.arange(3), 6, 1, padded=True
    )
    assert launched == [(2, 1)]
    assert routed.block_table.shape == (2, 3)
    assert routed.slot_mapping.tolist() == [-1] * 6
