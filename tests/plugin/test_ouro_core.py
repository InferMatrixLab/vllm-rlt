from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution


@pytest.mark.parametrize("has_gate", [False, True])
def test_ouro_only_separates_prefill_when_a_decode_row_checks_the_gate(has_gate):
    pytest.importorskip("vllm")
    runner = _make_runner()
    prefill = LoopSpan("prompt", 0, 3, 1, prefill=True)
    decode = LoopSpan("decode", 8, 1, 1, exit_threshold=0.5 if has_gate else None)
    groups = runner._build_execution_groups(
        (prefill, decode),
        LoopOp.CORE,
        single_group=False,
        core_samples=True,
        block_l1=set(),
        merge_block_l1=False,
        merge_core=False,
    )
    assert list(groups.values()) == ([[prefill], [decode]] if has_gate else [[prefill, decode]])


@pytest.mark.parametrize(
    ("has_gate", "continues"),
    [(False, False), (False, True), (True, False)],
    ids=["fixed-terminal", "fixed-continuing", "learned-exit"],
)
def test_ouro_only_backfills_learned_exits(monkeypatch, has_gate, continues):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro

    hidden = torch.zeros(2, 3)
    kv = [(hidden, hidden)]
    run_pass = Mock(return_value=(hidden, kv if has_gate else []))
    backfill = Mock()
    model = ouro.LoopOuroForCausalLM.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.packed_decode = SimpleNamespace(try_same_depth_backfill=lambda *args: False)
    model.model = SimpleNamespace(
        embed_input_ids=Mock(return_value=hidden),
        early_exit_gate=Mock(return_value=torch.zeros(1, 1)),
    )
    monkeypatch.setattr(model, "_run_pass", run_pass)
    monkeypatch.setattr(model, "_backfill", backfill)
    spans = (
        LoopSpan("fixed", 4, 1, 0, last_core=True),
        LoopSpan(
            "other",
            4,
            1,
            0,
            last_core=not has_gate and not continues,
            exit_threshold=0.4 if has_gate else None,
            min_loops=1,
        ),
    )
    if not has_gate:
        monkeypatch.setattr(
            model, "_adaptive_exits", Mock(side_effect=AssertionError("No gate check is needed"))
        )
    if not has_gate and not continues:
        state_factory = Mock(side_effect=AssertionError("No intermediate state is needed"))
        monkeypatch.setattr(ouro, "_OuroState", state_factory)
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.ordered_spans = spans
    ctx = loop_execution.set(step)
    try:
        assert model(torch.arange(2), torch.arange(2)) is hidden
    finally:
        loop_execution.reset(ctx)
    assert run_pass.call_args.kwargs["capture_kv"] is has_gate
    if continues:
        assert list(step.states_by_request) == ["other"]
        torch.testing.assert_close(step.states_by_request["other"][4].hidden_states, hidden[1:])
    else:
        assert not step.states_by_request
    if has_gate:
        backfill.assert_called_once_with(0, kv, [False, True], [1, 1])
        assert step.exit_depths == {"other": 0}
    else:
        backfill.assert_not_called()
