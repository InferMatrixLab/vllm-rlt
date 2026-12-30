"""The model state carries each request's latent seed to the rows of a PRELUDE."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.v1.worker.gpu.model_states.default import DefaultModelState  # noqa: E402

from vllm_rlt.core.loop_types import LoopOp  # noqa: E402
from vllm_rlt.models.huginn.latent import latent_seed  # noqa: E402
from vllm_rlt.models.huginn.model import HuginnForCausalLM  # noqa: E402
from vllm_rlt.models.huginn.model_state import HuginnModelState, SlotSeeds  # noqa: E402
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


def _gather(seeds, batch):
    return seeds.gather(
        batch.idx_mapping, batch.query_start_loc, batch.num_tokens, batch.num_tokens_after_padding
    )


def test_staged_seeds_reach_rows_by_slot_in_a_fixed_buffer():
    seeds = SlotSeeds(4, 16, torch.device("cpu"))
    seeds.stage(2, -7)
    seeds.stage(0, 5)
    assert not _gather(seeds, _batch([2], [2])).any()  # nothing before apply
    seeds.apply()

    first = _gather(seeds, _batch([2, 0], [2, 3], padding=2))
    assert first.tolist() == [-7, -7, 5, 5, 5, 0, 0]
    second = _gather(seeds, _batch([0, 2], [1, 1]))
    assert second.tolist() == [5, -7]
    assert second.data_ptr() == first.data_ptr()


def test_model_state_seeds_prelude_rows_only(monkeypatch):
    for name in ("add_request", "apply_staged_writes"):
        monkeypatch.setattr(DefaultModelState, name, lambda self, *args: None)
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda self, *args: {})
    state = object.__new__(HuginnModelState)
    state.seeds = SlotSeeds(4, 16, torch.device("cpu"))
    assert HuginnForCausalLM.get_model_state_cls() is HuginnModelState

    for slot, (name, seed) in enumerate([("a", 11), ("b", None)]):
        params = SimpleNamespace(seed=seed)
        state.add_request(slot, SimpleNamespace(req_id=name, sampling_params=params))
    state.apply_staged_writes()

    def inputs(op):
        token = loop_execution.set(LoopExecution(op, (), {}, {}))
        try:
            return state.prepare_inputs(_batch([1, 0], [1, 2]), None)
        finally:
            loop_execution.reset(token)

    expected = [latent_seed("b", None), latent_seed("a", 11), latent_seed("a", 11)]
    assert inputs(LoopOp.PRELUDE)["latent_seeds"].tolist() == expected
    assert "latent_seeds" not in inputs(LoopOp.CORE)
