"""The model state carries each request's latent seed to the rows of a PRELUDE."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.v1.worker.gpu.model_states.default import DefaultModelState  # noqa: E402

from vllm_rlt.core.loop_types import LoopOp  # noqa: E402
from vllm_rlt.models.huginn.latent import latent_seed  # noqa: E402
from vllm_rlt.models.huginn.model import HuginnForCausalLM  # noqa: E402
from vllm_rlt.models.huginn.model_state import HuginnModelState  # noqa: E402
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution  # noqa: E402


def _batch(slots, lengths, padding=0):
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    return SimpleNamespace(
        idx_mapping=torch.tensor(slots, dtype=torch.int32),
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        num_reqs=len(slots),
        num_tokens=starts[-1],
        num_tokens_after_padding=starts[-1] + padding,
    )


class _StagedSeeds:
    """``StagedWriteTensor`` on CPU: its apply kernel needs a GPU."""

    def __init__(self, size):
        self.gpu = torch.zeros(size, dtype=torch.int64)
        self.staged = []

    def stage_write_elem(self, index, value):
        self.staged.append((index, value))

    def apply_write(self):
        for index, value in self.staged:
            self.gpu[index] = value
        self.staged.clear()


def _state():
    state = object.__new__(HuginnModelState)
    state.seeds = _StagedSeeds(4)
    state._rows = torch.full((16,), -99, dtype=torch.int64)
    return state


def test_row_seeds_follow_slots_in_a_fixed_buffer():
    state = _state()
    state.seeds.gpu[:] = torch.tensor([5, 0, -7, 3])

    chunked = state._row_seeds(_batch([2, 0], [2, 3], padding=2))
    assert chunked.tolist() == [-7, -7, 5, 5, 5, 0, 0]
    one_each = state._row_seeds(_batch([0, 2, 3], [1, 1, 1], padding=1))
    assert one_each.tolist() == [5, -7, 3, 0]
    assert one_each.data_ptr() == chunked.data_ptr()


def test_model_state_seeds_prelude_rows_only(monkeypatch):
    for name in ("add_request", "apply_staged_writes"):
        monkeypatch.setattr(DefaultModelState, name, lambda self, *args: None)
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda self, *args: {})
    state = _state()
    assert HuginnForCausalLM.get_model_state_cls() is HuginnModelState

    def inputs(op):
        token = loop_execution.set(LoopExecution(op, (), {}, {}))
        try:
            return state.prepare_inputs(_batch([1, 0], [1, 2]), None)
        finally:
            loop_execution.reset(token)

    def add(slot, name, seed):
        params = SimpleNamespace(seed=seed)
        state.add_request(slot, SimpleNamespace(req_id=name, sampling_params=params))
        state.apply_staged_writes()

    add(0, "a", 11)
    add(1, "b", None)
    expected = [latent_seed("b", None), latent_seed("a", 11), latent_seed("a", 11)]
    assert inputs(LoopOp.PRELUDE)["latent_seeds"].tolist() == expected
    assert "latent_seeds" not in inputs(LoopOp.CORE)
    # A preempted or finished request's slot is reused by the next one.
    add(0, "c", 4)
    assert inputs(LoopOp.PRELUDE)["latent_seeds"].tolist()[1:] == [latent_seed("c", 4)] * 2
