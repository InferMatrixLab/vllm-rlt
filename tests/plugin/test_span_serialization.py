"""Preserve all wire fields including optional draft state."""

import pytest

from vllm_rlt.core.loop_types import LoopOp, LoopSpan


def test_loop_plan_roundtrips_all_span_fields():
    import pickle

    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput

    plan = LoopSchedulerOutput.for_step(
        LoopOp.CORE,
        [
            LoopSpan(
                "a", 9, 3, 1, prefill=True, coda_remainder=2, explicit_position=True, chunk_id=3
            ),
            LoopSpan("b", 17, 1, 2, last_core=True, sample=True, min_loops=2, exit_threshold=0.7),
            LoopSpan("c", 13, 1, 0, input_token=42, propose_draft=True),
            LoopSpan("d", 4, 1, 0, draft_coda=True, block_start=3),
        ],
    )
    for proto in (4, pickle.HIGHEST_PROTOCOL):
        assert pickle.loads(pickle.dumps(plan, protocol=proto)) == plan
