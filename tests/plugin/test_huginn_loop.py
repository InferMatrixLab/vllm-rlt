"""Huginn loop forward and recurrent state routing against the dense oracle, on CPU.

Attention is a dense reference with one KV history per physical block and pass, so
these tests say nothing about paged KV or FlashAttention. The starting latent is
supplied by the tests; the serving generator is not part of the model yet.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._huginn_helpers import HistoryAttention, cpu_vllm, prepare_for_forward
from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import complete, request
from tests.reference.huginn_depths import dense_huginn_depths
from tests.reference.raven_literal import precompute_freqs_cis
from tests.test_huginn_depths import TINY, VOCAB, _randomized_literal
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

ATOL = 1e-5  # FP32 tolerance against the dense oracle
WIDTH = TINY["n_embd"]


@pytest.fixture(scope="module")
def weights():
    """Raven-named tensors with random norm weights and non-zero Q/K bias."""
    return dict(_randomized_literal().state_dict())


@contextmanager
def _huginn(monkeypatch, weights, passes=4, **options):
    """A tiny adapter with the oracle's weights and test-supplied starting latents.

    ``model.latents[request][position]`` is the latent; ``None`` keys the dense path.
    """
    pytest.importorskip("vllm")
    from vllm_rlt.models.huginn_config import HuginnRavenConfig

    config = HuginnRavenConfig(
        n_embd=WIDTH,
        intermediate_size=TINY["intermediate_size"],
        vocab_size=VOCAB,
        n_heads=2,
        num_key_value_heads=2,
        mean_recurrence=passes,
    )
    model_config = SimpleNamespace(
        hf_config=config, max_model_len=4096, head_dtype=None, dtype=torch.float32
    )
    with cpu_vllm(
        monkeypatch,
        model_config=model_config,
        additional_config=options,
        attention=HistoryAttention,
    ) as vllm_config:
        from vllm_rlt.models.huginn import HuginnForCausalLM

        model = HuginnForCausalLM(vllm_config=vllm_config)
        freqs_cis = precompute_freqs_cis(96, 4096, 50_000.0)
        model.load_weights([*weights.items(), ("freqs_cis", freqs_cis)])
        prepare_for_forward(model)
        model.latents = {}

        def initial_latent(spans, positions):
            if not spans:
                return model.latents[None][positions]
            rows, offset = [], 0
            for span in spans:
                end = offset + span.token_count
                assert positions[offset:end].tolist() == list(
                    range(span.token_start, span.token_end)
                )
                rows.append(model.latents[span.request_id][positions[offset:end]])
                offset = end
            return torch.cat(rows)

        monkeypatch.setattr(model, "_initial_latent", initial_latent)
        yield model


def _latent_bank(seed, length=16):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(length, WIDTH, generator=generator) * 0.3


def _tokens(seed, length):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(VOCAB, (length,), generator=generator).tolist()


def _run(model, op, spans, states, tokens):
    """Run one forward as the runner does; ``spans`` are in physical row order."""
    step = LoopExecution(op, tuple(spans), states, {})
    step.ordered_spans = tuple(spans)
    positions = torch.cat([torch.arange(s.token_start, s.token_end) for s in spans])
    input_ids = None
    if op is LoopOp.PRELUDE:
        input_ids = torch.tensor(
            [token for s in spans for token in tokens[s.request_id][s.token_start : s.token_end]]
        )
    HistoryAttention.rows = [(s.request_id, s.token_start, s.token_count) for s in spans]
    context = loop_execution.set(step)
    try:
        return model(input_ids, positions)
    finally:
        loop_execution.reset(context)


def _span(model, chunk, depth=0):
    request_id, start, count = chunk
    return LoopSpan(
        request_id,
        start,
        count,
        depth,
        last_core=depth + 1 == model.config.mean_recurrence,
    )


def _split(output, spans):
    return dict(
        zip(
            (s.request_id for s in spans),
            output.split([s.token_count for s in spans]),
            strict=True,
        )
    )


def _run_batch(model, states, tokens, chunks, orders=None):
    """PRELUDE, every CORE pass and CODA for ``(request, start, count)`` chunks.

    ``orders(step)`` permutes the physical rows of each forward. Returns each
    request's latent after every pass and its CODA output.
    """
    passes = model.config.mean_recurrence
    orders = orders or (lambda step: range(len(chunks)))

    def spans(step, depth=0):
        return [_span(model, chunks[index], depth) for index in orders(step)]

    _run(model, LoopOp.PRELUDE, spans(0), states, tokens)
    latents = {request_id: {} for request_id, _, _ in chunks}
    for depth in range(passes):
        ordered = spans(depth + 1, depth)
        output = _run(model, LoopOp.CORE, ordered, states, tokens)
        for request_id, part in _split(output, ordered).items():
            latents[request_id][depth + 1] = part.clone()
    ordered = spans(passes + 1, passes - 1)
    coda = _split(_run(model, LoopOp.CODA, ordered, states, tokens), ordered)
    return latents, coda


def _oracle(weights, tokens, latents, passes, depths):
    return dense_huginn_depths(
        torch.tensor(tokens),
        latents[: len(tokens)],
        weights,
        **TINY,
        mean_recurrence=passes,
        depths=depths,
    )


def _depths(passes):
    return tuple(depth for depth in (1, 4, 32) if depth <= passes)


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("passes", [1, 4, 32])
@torch.inference_mode()
def test_loop_matches_dense_oracle(monkeypatch, weights, passes, reuse):
    tokens = {"a": [3, 14, 15, 9, 2]}
    depths = _depths(passes)
    with _huginn(monkeypatch, weights, passes, huginn_state_reuse=reuse) as model:
        model.latents["a"] = _latent_bank(7)
        latents, coda = _run_batch(model, {}, tokens, [("a", 0, 5)])
        logits = model.compute_logits(coda["a"])

    expected = _oracle(weights, tokens["a"], _latent_bank(7), passes, depths)
    for depth in depths:
        _close(latents["a"][depth], expected[depth][0])
    _close(logits, expected[passes][1])
    # The tolerance is far below what tells the latent from the injection.
    assert (expected[passes][0] - _latent_bank(7)[:5]).abs().max() > 100 * ATOL


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("passes", [1, 4, 32])
@torch.inference_mode()
def test_chunked_prefill_then_decode_matches_dense(monkeypatch, weights, passes, reuse):
    tokens = {"a": [3, 14, 15, 9, 2, 6, 5]}
    depths = _depths(passes)
    states = {}
    states_at = {depth: [] for depth in depths}
    logits = []
    with _huginn(monkeypatch, weights, passes, huginn_state_reuse=reuse) as model:
        model.latents["a"] = _latent_bank(7)
        for chunk in (("a", 0, 3), ("a", 3, 2), ("a", 5, 1), ("a", 6, 1)):
            latents, coda = _run_batch(model, states, tokens, [chunk])
            for depth in depths:
                states_at[depth].append(latents["a"][depth])
            logits.append(model.compute_logits(coda["a"]))

    assert states == {"a": {}}
    expected = _oracle(weights, tokens["a"], _latent_bank(7), passes, depths)
    for depth in depths:
        _close(torch.cat(states_at[depth]), expected[depth][0])
    _close(torch.cat(logits), expected[passes][1])


@torch.inference_mode()
def test_dense_forward_matches_oracle(monkeypatch, weights):
    tokens = [3, 14, 15, 9, 2]
    with _huginn(monkeypatch, weights, passes=32) as model:
        model.latents[None] = _latent_bank(7)
        HistoryAttention.rows = [("dense", 0, 5)]
        logits = model.compute_logits(model(torch.tensor(tokens), torch.arange(5)))

    _close(logits, _oracle(weights, tokens, _latent_bank(7), 32, (32,))[32][1])


@torch.inference_mode()
def test_prelude_fails_without_a_starting_latent(monkeypatch, weights):
    states = {}
    with _huginn(monkeypatch, weights) as model:
        monkeypatch.delattr(model, "_initial_latent")  # back to the model's own hook
        with pytest.raises(NotImplementedError, match="starting latent"):
            _run(model, LoopOp.PRELUDE, [LoopSpan("a", 0, 2, 0)], states, {"a": [1, 2]})

    assert states == {}


CHUNKS = [("a", 0, 2), ("b", 0, 3), ("c", 0, 4)]


def _batch_inputs(model):
    tokens = {name: _tokens(seed, 8) for seed, (name, _, _) in enumerate(CHUNKS)}
    for seed, (name, _, _) in enumerate(CHUNKS):
        model.latents[name] = _latent_bank(seed + 20)
    return tokens


def _rotate(step):
    order = [0, 1, 2]
    return order[step % 3 :] + order[: step % 3]


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize(
    "orders",
    [lambda step: (2, 0, 1), _rotate, lambda step: (2, 1, 0) if step % 2 else (0, 1, 2)],
    ids=["fixed", "rotating", "alternating"],
)
@torch.inference_mode()
def test_reordered_batch_equals_requests_run_alone(monkeypatch, weights, reuse, orders):
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
        tokens = _batch_inputs(model)
        together = _run_batch(model, {}, tokens, CHUNKS, orders)
        alone = [_run_batch(model, {}, tokens, [chunk]) for chunk in CHUNKS]

    for (name, _, count), (latents, coda) in zip(CHUNKS, alone, strict=True):
        assert coda[name].shape == (count, WIDTH)
        for depth in range(1, 5):
            _close(together[0][name][depth], latents[name][depth])
        _close(together[1][name], coda[name])


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
@torch.inference_mode()
def test_injection_is_unchanged_and_no_state_remains(monkeypatch, weights, reuse, fused):
    states = {}
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse, huginn_fused_norm=fused) as model:
        tokens = _batch_inputs(model)
        seen = []
        core_pass = model._core_pass

        def record(positions, latent, injection, depth):
            seen.append(injection.clone())
            return core_pass(positions, latent, injection, depth)

        monkeypatch.setattr(model, "_core_pass", record)
        spans = [_span(model, chunk) for chunk in CHUNKS]
        prelude = _run(model, LoopOp.PRELUDE, spans, states, tokens).clone()
        for name, _, _ in CHUNKS:
            state = states[name][0]
            assert state.latent is not state.injection
            assert torch.equal(state.latent, model.latents[name][: state.latent.shape[0]])
        for depth in range(4):
            spans = [_span(model, chunk, depth) for chunk in CHUNKS]
            _run(model, LoopOp.CORE, spans, states, tokens)

        assert len(seen) == 4
        for injection in seen:
            assert torch.equal(injection, prelude)
        for name, _, _ in CHUNKS:
            state = states[name][0]
            assert state.injection is None and state.batch is None
            assert state.latent._base is None  # owns its rows, not a view of the batch

        _run(model, LoopOp.CODA, spans, states, tokens)

    assert states == {"a": {}, "b": {}, "c": {}}


@pytest.mark.parametrize("reuse", [False, True])
@torch.inference_mode()
def test_mixed_depth_group_raises_and_keeps_state(monkeypatch, weights, reuse):
    states = {}
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
        tokens = _batch_inputs(model)
        _run(model, LoopOp.PRELUDE, [_span(model, c) for c in CHUNKS[:2]], states, tokens)
        mixed = [_span(model, CHUNKS[0], 0), _span(model, CHUNKS[1], 1)]
        with pytest.raises(RuntimeError, match="mixes depths"):
            _run(model, LoopOp.CORE, mixed, states, tokens)

    assert list(states["a"]) == list(states["b"]) == [0]


@torch.inference_mode()
def test_state_reuse_is_bitwise_identical_and_skips_copies(monkeypatch, weights):
    """One request leaves and one joins, and the row order changes once."""

    def schedule(model, tokens):
        states, outputs, inputs, results = {}, [], [], []
        core_pass = model._core_pass

        def record(positions, latent, injection, depth):
            inputs.append((latent, injection))
            results.append(core_pass(positions, latent, injection, depth))
            return results[-1]

        monkeypatch.setattr(model, "_core_pass", record)

        def run(op, chunks_and_depths):
            spans = [_span(model, chunk, depth) for chunk, depth in chunks_and_depths]
            outputs.append(_run(model, op, spans, states, tokens).clone())

        a, b, c = CHUNKS
        run(LoopOp.PRELUDE, [(a, 0), (b, 0)])
        run(LoopOp.CORE, [(a, 0), (b, 0)])  # 0: the PRELUDE batch, same order
        run(LoopOp.CORE, [(a, 1), (b, 1)])  # 1: same order
        run(LoopOp.CORE, [(b, 2), (a, 2)])  # 2: reordered
        run(LoopOp.PRELUDE, [(c, 0)])
        run(LoopOp.CORE, [(c, 0)])  # 3: c alone
        run(LoopOp.CORE, [(c, 1)])  # 4
        run(LoopOp.CORE, [(c, 2)])  # 5
        run(LoopOp.CORE, [(b, 3), (a, 3)])  # 6: last pass of a and b
        run(LoopOp.CODA, [(b, 3)])  # b leaves
        run(LoopOp.PRELUDE, [(("b", 3, 1), 0)])  # its next token arrives
        run(LoopOp.CORE, [(c, 3)])
        run(LoopOp.CODA, [(c, 3), (a, 3)])
        for depth in range(4):
            run(LoopOp.CORE, [(("b", 3, 1), depth)])
        run(LoopOp.CODA, [(("b", 3, 1), 3)])
        assert states == {"a": {}, "b": {}, "c": {}}
        return outputs, inputs, results

    runs = []
    for reuse in (False, True):
        with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
            runs.append(schedule(model, _batch_inputs(model)))

    (copied, copied_inputs, copied_results), (reused, inputs, results) = runs
    assert len(copied) == len(reused) == 18
    for index, (left, right) in enumerate(zip(copied, reused, strict=True)):
        assert torch.equal(left, right), index

    # An unchanged group receives the previous forward's tensors themselves.
    for later, earlier in ((1, 0), (4, 3), (5, 4)):
        assert inputs[later][0] is results[earlier]
        assert inputs[later][1] is inputs[earlier][1]
    for later, earlier in ((2, 1), (6, 2)):  # reordered, then the same order again
        assert (inputs[later][0] is results[earlier]) == (later == 6)
    # With the switch off every pass gets fresh tensors.
    for later, (latent, injection) in enumerate(copied_inputs[1:], start=1):
        assert all(latent is not result for result in copied_results)
        assert injection is not copied_inputs[later - 1][1]


def _engine(monkeypatch, scheduler, model):
    """The real scheduler and runner grouping and cleanup around the CPU model.

    The runner's forward submission is replaced: each group runs the model with its
    rows in reverse scheduling order.
    """
    runner = _make_runner()
    runner.model = model
    runner._loop_states = {}
    runner._draft_states = {}
    runner._loop_cudagraph_manager = runner.fast_prefill = None
    runner._coda_tail_moe = False
    runner._pending_loop_output = None
    runner._trace_steps = runner._prefill_pipeline = runner._decode_pipeline = False
    requests, outputs, forwards = {}, {}, []

    def submit(output):
        step = loop_execution.get()
        if step is None:
            return None  # an update with no work
        spans = step.ordered_spans = tuple(reversed(step.spans))  # physical rows
        tokens = {s.request_id: requests[s.request_id].all_token_ids for s in spans}
        result = _run(model, step.op, spans, step.states_by_request, tokens)
        forwards.append((step.op, spans))
        if step.op is LoopOp.CODA:
            for span, part in zip(spans, result.split([s.token_count for s in spans]), strict=True):
                for offset, row in enumerate(part):
                    outputs[span.request_id, span.token_start + offset] = row.clone()
        return None

    monkeypatch.setattr(runner, "_submit_forward", submit)

    def add(name, prompt, seed, **kwargs):
        model.latents[name] = _latent_bank(seed, 32)
        requests[name] = request(name, prompt=prompt, **kwargs)
        scheduler.add_request(requests[name])

    def plan():
        return scheduler.schedule()

    def execute(plan):
        runner.execute_model(plan)
        runner._pending_loop_output = None

    def step():
        current = plan()
        execute(current)
        complete(scheduler, current)
        return current

    return SimpleNamespace(
        runner=runner,
        add=add,
        plan=plan,
        execute=execute,
        step=step,
        requests=requests,
        outputs=outputs,
        forwards=forwards,
    )


def _assert_request_matches_oracle(engine, model, weights, name, seed):
    """Every CODA output of the request against one dense pass over its tokens."""
    positions = sorted(position for owner, position in engine.outputs if owner == name)
    count = positions[-1] + 1
    assert positions == list(range(count))
    tokens = engine.requests[name].all_token_ids[:count]
    expected = _oracle(weights, tokens, _latent_bank(seed, 32), 4, (4,))[4][1]
    actual = model.compute_logits(
        torch.stack([engine.outputs[name, position] for position in positions])
    )
    _close(actual, expected)


@pytest.fixture
def huginn_scheduler(scheduler_factory):
    return scheduler_factory(
        text_config=SimpleNamespace(model_type="huginn_raven", mean_recurrence=4)
    )


def _drain(engine, scheduler):
    for _ in range(200):
        if not (scheduler.get_num_unfinished_requests() or scheduler.has_finished_requests()):
            return
        engine.step()
    pytest.fail("the scheduler did not drain")


@pytest.mark.parametrize("reuse", [False, True])
@torch.inference_mode()
def test_runner_finish_leaves_no_state(monkeypatch, weights, huginn_scheduler, reuse):
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
        engine = _engine(monkeypatch, huginn_scheduler, model)
        engine.add("a", [1, 2, 3], 1)
        engine.step()
        engine.step()
        engine.add("b", [4, 5, 6, 7, 8], 2)  # joins at a different depth
        _drain(engine, huginn_scheduler)

        assert engine.runner._loop_states == {}
        _assert_request_matches_oracle(engine, model, weights, "a", 1)
        _assert_request_matches_oracle(engine, model, weights, "b", 2)
        cores = [spans for op, spans in engine.forwards if op is LoopOp.CORE]
        assert any(len(spans) > 1 for spans in cores)


@pytest.mark.parametrize("reuse", [False, True])
@torch.inference_mode()
def test_runner_abort_with_spans_in_flight_and_reused_id(
    monkeypatch, weights, huginn_scheduler, reuse
):
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
        engine = _engine(monkeypatch, huginn_scheduler, model)
        from vllm.v1.request import RequestStatus

        engine.add("a", [1, 2, 3], 1)
        engine.add("b", [4, 5], 2)
        engine.step()
        engine.step()
        current = engine.plan()
        assert "a" in {span.request_id for span in current.spans}
        huginn_scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        engine.execute(current)  # the worker still runs what it was sent
        assert engine.runner._loop_states["a"]
        complete(huginn_scheduler, current)
        following = engine.step()
        assert "a" in following.finished_req_ids
        assert "a" not in engine.runner._loop_states

        # The same ID again, with other tokens and latents, then abort and re-add it
        # before the worker hears about the abort.
        engine.outputs.clear()
        engine.add("a", [9, 10, 11, 12], 3)
        for _ in range(20):  # until the new request is between CORE passes
            current = engine.step()
            if current.op is LoopOp.CORE and "a" in {s.request_id for s in current.spans}:
                break
        assert current.op is LoopOp.CORE and engine.runner._loop_states["a"]
        huginn_scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        assert engine.runner._loop_states["a"]
        engine.outputs.clear()
        engine.add("a", [13, 14], 4)
        replaced = engine.step()
        assert "a" in replaced.finished_req_ids
        _drain(engine, huginn_scheduler)

        assert engine.runner._loop_states == {}
        _assert_request_matches_oracle(engine, model, weights, "a", 4)


@pytest.mark.parametrize("reuse", [False, True])
@torch.inference_mode()
def test_runner_preemption_drops_state_before_replay(monkeypatch, weights, huginn_scheduler, reuse):
    with _huginn(monkeypatch, weights, huginn_state_reuse=reuse) as model:
        engine = _engine(monkeypatch, huginn_scheduler, model)
        engine.add("a", [1, 2, 3], 1, max_tokens=4)
        # Stop while the first decode token, position 3, is between CORE passes.
        for _ in range(40):
            engine.step()
            if 3 in engine.runner._loop_states.get("a", {}):
                engine.step()
                break
        assert list(engine.runner._loop_states["a"]) == [3]

        assert huginn_scheduler.reset_prefix_cache(reset_running_requests=True)
        replay = engine.plan()
        assert replay.op is LoopOp.PRELUDE and "a" in replay.finished_req_ids
        engine.execute(replay)
        # Only the replayed spans remain: position 3 of the old run is gone.
        assert set(engine.runner._loop_states["a"]) == {s.token_start for s in replay.spans}
        assert 3 not in engine.runner._loop_states["a"]
        complete(huginn_scheduler, replay)
        _drain(engine, huginn_scheduler)

        assert engine.runner._loop_states == {}
        _assert_request_matches_oracle(engine, model, weights, "a", 1)


@pytest.mark.parametrize("field", ["finished_req_ids", "preempted_req_ids"])
def test_runner_drops_every_state_of_a_removed_request(field):
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput

    runner = _make_runner()
    runner._loop_states = {"a": {0: object(), 3: object()}, "b": {0: object()}}
    runner._draft_states = {}
    output = LoopSchedulerOutput.make_empty()
    setattr(output, field, {"a"})

    runner._update_loop_requests(output)

    assert list(runner._loop_states) == ["b"]


@pytest.mark.parametrize("value", ["true", 1, None])
def test_state_reuse_switch_must_be_a_boolean(monkeypatch, weights, value):
    message = pytest.raises(ValueError, match="huginn_state_reuse must be a boolean")
    with message, _huginn(monkeypatch, weights, huginn_state_reuse=value):
        pass


def test_state_reuse_is_off_by_default(monkeypatch, weights):
    with _huginn(monkeypatch, weights) as model:
        assert model.state_reuse is False
