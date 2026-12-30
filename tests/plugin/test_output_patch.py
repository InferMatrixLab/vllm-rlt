"""Exercise committed depths through the offline vLLM output path without a worker."""

from copy import copy
from itertools import permutations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def patched_client():
    pytest.importorskip("vllm")
    from vllm.v1.engine import core_client
    from vllm.v1.engine.output_processor import OutputProcessor, RequestState

    from vllm_rlt.compat.output_patch import patch_output_processor

    # Registration changes process-wide bindings. Restore them for the other plugin tests.
    with pytest.MonkeyPatch.context() as restore:
        for owner, name in (
            (core_client, "EngineCoreOutputs"),
            (OutputProcessor, "_update_stats_from_output"),
            (RequestState, "_new_completion_output"),
        ):
            restore.setattr(owner, name, getattr(owner, name))
        patch_output_processor()
        patch_output_processor()
        yield core_client


def _add_requests(processor, n, trace, *, request_id="internal", stop_token_ids=None):
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.parallel_sampling import ParentRequest

    from vllm_rlt.core.request import LoopRequest

    request = EngineCoreRequest(
        request_id=request_id,
        external_req_id="prompt",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(
            n=n,
            max_tokens=2,
            stop_token_ids=stop_token_ids,
            logprobs=0,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            extra_args={"rlt_return_exit_depths": trace},
        ),
        mm_features=None,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    parent = ParentRequest(request) if n > 1 else None
    children = []
    for i in range(n):
        child = copy(request)
        if parent is not None:
            child.request_id, child.sampling_params = parent.get_child_info(i)
        processor.add_request(child, None, parent, i)
        children.append(LoopRequest.from_engine_core_request(child, block_hasher=None))
    return children


def _commit(scheduler, request, tokens, depth):
    from vllm.v1.outputs import LogprobsLists

    ids = np.array(tokens, dtype=np.int32)[:, None]
    scores = LogprobsLists(ids, -ids.astype(np.float32), np.ones(len(tokens), dtype=np.int32))
    grouped = {0: []}
    assert scheduler._commit_tokens(request, tokens, grouped, depth=depth, logprobs=scores) == 1
    (output,) = grouped[0]
    assert output.kv_transfer_params is None
    return output


@pytest.mark.parametrize(
    "order",
    [p for n in (1, 2, 3) for p in permutations(range(n))],
    ids=lambda p: "".join(map(str, p)),
)
@pytest.mark.parametrize("separate", [False, True], ids=["same-step", "separate-steps"])
@pytest.mark.parametrize("trace", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("wire", [False, True], ids=["direct", "msgpack"])
def test_exit_depths_follow_completion_index(
    patched_client, scheduler_factory, order, separate, trace, wire
):
    from vllm.outputs import CompletionOutput, WeightVersionSpan
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from vllm_rlt.core.output import LoopCompletionOutput

    scheduler = scheduler_factory(ouro=True)
    processor = OutputProcessor(tokenizer=None, collect_stats=False)
    children = _add_requests(processor, len(order), trace)

    def process(outputs):
        batch = EngineCoreOutputs(outputs=outputs, weight_version="v1")
        if wire:
            # Use the type bound by the client. The stock decoder drops trailing fields.
            decoder = MsgpackDecoder(patched_client.EngineCoreOutputs)
            batch = decoder.decode(MsgpackEncoder().encode(batch))
        return processor.process_outputs(
            batch.outputs, weight_version=batch.weight_version
        ).request_outputs

    first = [_commit(scheduler, child, [10 + i], 4) for i, child in enumerate(children)]
    assert not process(first)
    # All traces have the same length. The last candidate exceeds max_tokens.
    final = [_commit(scheduler, children[i], [20 + i, 99], 2 + i) for i in order]
    for output in final:
        output.kv_transfer_params = {"connector": "preserved"}
    steps = [[output] for output in final] if separate else [final]
    for step in steps[:-1]:
        assert not process(step)
    (result,) = process(steps[-1])
    assert result.finished and result.request_id == "prompt"
    assert result.kv_transfer_params == {"connector": "preserved"}
    assert len(result.outputs) == len(order)
    for i, row in enumerate(result.outputs):
        assert row.index == i and row.finish_reason == "length"
        assert row.token_ids == [10 + i, 20 + i]
        assert len(row.logprobs) == len(row.token_ids)
        for token, choices in zip(row.token_ids, row.logprobs, strict=True):
            assert choices[token].logprob == -token
        assert row.weight_versions == [WeightVersionSpan("v1", 0, 2)]
        if trace:
            assert isinstance(row, LoopCompletionOutput)
            assert row.exit_depths == [4, 2 + i]
        else:
            assert type(row) is CompletionOutput
            assert getattr(row, "exit_depths", None) is None


def test_mixed_wire_batch_keeps_traces_local_to_internal_id(patched_client, scheduler_factory):
    from vllm.outputs import CompletionOutput
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    scheduler = scheduler_factory(ouro=True)
    processor = OutputProcessor(tokenizer=None, collect_stats=False)
    # Same external ID, two independent requests. The stop token drops the last candidate.
    (traced,) = _add_requests(processor, 1, True, request_id="a", stop_token_ids=[17])
    (plain,) = _add_requests(processor, 1, False, request_id="b", stop_token_ids=[18])
    rows = [_commit(scheduler, traced, [17, 99], 4), _commit(scheduler, plain, [18], 4)]
    assert type(rows[1]) is EngineCoreOutput
    frames = MsgpackEncoder().encode(EngineCoreOutputs(outputs=rows))
    batch = MsgpackDecoder(patched_client.EngineCoreOutputs).decode(frames)
    first, second = processor.process_outputs(batch.outputs).request_outputs
    assert first.outputs[0].exit_depths == [4]
    assert first.outputs[0].token_ids == [17]
    assert len(first.outputs[0].logprobs) == 1 and 17 in first.outputs[0].logprobs[0]
    assert type(second.outputs[0]) is CompletionOutput
    assert second.outputs[0].token_ids == [18]
