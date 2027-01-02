"""Huginn loop forward and recurrent state routing against one dense sequence, on CPU.

Attention is a dense reference with one KV history per physical block and pass, so
these tests say nothing about paged KV or FlashAttention, and the reference runs the
adapter's own layers, so they do not check Raven's equations. Most tests supply their own
starting latents; ``seeded=True`` keeps the model's generator.
"""

from collections import defaultdict, deque
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.plugin._huginn_helpers import (
    HistoryAttention,
    cpu_vllm,
    huginn_request,
    make_huginn_scheduler,
    prepare_for_forward,
    raven_checkpoint,
)
from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.huginn.latent import initial_latent, latent_seed
from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

ATOL = 1e-5  # FP32 tolerance against the dense reference
WIDTH, VOCAB = 192, 64


@pytest.fixture(scope="module")
def weights():
    """Raven-named tensors with random norm weights and non-zero Q/K bias."""
    return raven_checkpoint()


class _Prepared:
    """A PreparedBatch as the runner keeps it: unpacked when the rows change."""

    keep_model_state = True
    packed_state = None
    rows = None

    def unpack_state(self):
        if self.packed_state is not None:
            self.packed_state.unpack()
            self.packed_state = None

    def bind(self, spans):
        rows = [(s.request_id, s.token_start) for s in spans]
        if rows != self.rows:
            self.unpack_state()
            self.rows = rows


@contextmanager
def _huginn(monkeypatch, weights, passes=4, *, seeded=False, packed=False):
    """A tiny adapter with the oracle's weights and test-supplied starting latents.

    ``model.latents[request][position]`` is the latent; ``None`` keys the dense path.
    With ``seeded`` the model keeps its own generator and ``model.latents`` is unused.
    """
    pytest.importorskip("vllm")
    from vllm_rlt.models.huginn.config import HuginnRavenConfig

    config = HuginnRavenConfig(
        n_embd=WIDTH,
        intermediate_size=64,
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
        attention=HistoryAttention,
    ) as vllm_config:
        from vllm_rlt.models.huginn.model import HuginnForCausalLM

        model = HuginnForCausalLM(vllm_config=vllm_config)
        model.load_weights(weights.items())
        prepare_for_forward(model)
        model.latents = {}
        model.seed_of = {}
        model.prepared = _Prepared() if packed else None

        def supplied_latent(positions, seeds):
            step = loop_execution.get()
            if step is None:
                return model.latents[None][positions]
            spans = step.ordered_spans
            rows, offset = [], 0
            for span in spans:
                end = offset + span.token_count
                assert positions[offset:end].tolist() == list(
                    range(span.token_start, span.token_end)
                )
                rows.append(model.latents[span.request_id][positions[offset:end]])
                offset = end
            return torch.cat(rows)

        if not seeded:
            monkeypatch.setattr(model, "_initial_latent", supplied_latent)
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
    if model.prepared is not None:
        model.prepared.bind(spans)
        step.prepared_batch = model.prepared
    input_ids = seeds = None
    if op is LoopOp.PRELUDE:
        input_ids = torch.tensor(
            [token for s in spans for token in tokens[s.request_id][s.token_start : s.token_end]]
        )
        seeds = torch.cat(
            [torch.full((s.token_count,), model.seed_of.get(s.request_id, 0)) for s in spans]
        )
    HistoryAttention.rows = [(s.request_id, s.token_start, s.token_count) for s in spans]
    context = loop_execution.set(step)
    try:
        return model(input_ids, positions, latent_seeds=seeds)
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


@contextmanager
def _one_sequence(length):
    """Point the attention stand-in at a dense sequence of its own."""
    rows, HistoryAttention.rows = HistoryAttention.rows, [("dense", 0, length)]
    try:
        yield
    finally:
        HistoryAttention.rows = rows


@torch.inference_mode()
def _oracle(model, tokens, latents, passes, depths):
    """``depth -> (latent, logits)`` of one sequence run densely through the layers.

    Calls the class's methods, which tests may have wrapped on the instance.
    """
    adapter = type(model)
    tokens = torch.tensor(tokens)
    positions = torch.arange(tokens.numel())
    outputs = {}
    with _one_sequence(tokens.numel()):
        injection = adapter._prelude(model, positions, model.embed_input_ids(tokens))
        latent = latents[: tokens.numel()].clone()
        for depth in range(1, passes + 1):
            latent = adapter._core_pass(model, positions, latent, injection, depth - 1)
            if depth in depths:
                coda = adapter._coda(model, positions, latent.clone())
                outputs[depth] = latent.clone(), model.compute_logits(coda)
    return outputs


@torch.inference_mode()
def _dense_coda(model, states):
    """Logits from the last recurrent state of every position of one sequence."""
    with _one_sequence(states.shape[0]):
        coda = type(model)._coda(model, torch.arange(states.shape[0]), states.clone())
        return model.compute_logits(coda)


def _depths(passes):
    return tuple(depth for depth in (1, 4, 32) if depth <= passes)


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=ATOL)


# The first logits of the last row, printed once by an independent dense forward written
# after Raven, on the same weights, tokens and starting latents. The other tests here
# compare the adapter with its own layers, so only this one notices a wrong equation.
RAVEN_LOGITS = {
    1: [-0.575648, 0.563122, 0.118337, 1.371032, 0.970412, -0.615256, -0.585199, -0.64124],
    4: [0.271614, 0.234007, -0.446719, 1.142566, 0.572897, -1.517652, -0.74188, -0.389601],
}


@pytest.mark.parametrize("passes", sorted(RAVEN_LOGITS))
@torch.inference_mode()
def test_logits_match_raven(monkeypatch, weights, passes):
    tokens = {"a": [3, 14, 15, 9, 2]}
    with _huginn(monkeypatch, weights, passes) as model:
        model.latents["a"] = _latent_bank(7)
        _, coda = _run_batch(model, {}, tokens, [("a", 0, 5)])
        logits = model.compute_logits(coda["a"])

    torch.testing.assert_close(
        logits[-1, :8], torch.tensor(RAVEN_LOGITS[passes]), rtol=0, atol=10 * ATOL
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("passes", [1, 4, 32])
@torch.inference_mode()
def test_loop_matches_dense_oracle(monkeypatch, weights, passes, packed):
    tokens = {"a": [3, 14, 15, 9, 2]}
    depths = _depths(passes)
    with _huginn(monkeypatch, weights, passes, packed=packed) as model:
        model.latents["a"] = _latent_bank(7)
        latents, coda = _run_batch(model, {}, tokens, [("a", 0, 5)])
        logits = model.compute_logits(coda["a"])

    expected = _oracle(model, tokens["a"], _latent_bank(7), passes, depths)
    for depth in depths:
        _close(latents["a"][depth], expected[depth][0])
    _close(logits, expected[passes][1])
    # The tolerance is far below what tells the latent from the injection.
    assert (expected[passes][0] - _latent_bank(7)[:5]).abs().max() > 100 * ATOL


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("passes", [1, 4, 32])
@torch.inference_mode()
def test_chunked_prefill_then_decode_matches_dense(monkeypatch, weights, passes, packed):
    tokens = {"a": [3, 14, 15, 9, 2, 6, 5]}
    depths = _depths(passes)
    states = {}
    states_at = {depth: [] for depth in depths}
    logits = []
    with _huginn(monkeypatch, weights, passes, packed=packed) as model:
        model.latents["a"] = _latent_bank(7)
        for chunk in (("a", 0, 3), ("a", 3, 2), ("a", 5, 1), ("a", 6, 1)):
            latents, coda = _run_batch(model, states, tokens, [chunk])
            for depth in depths:
                states_at[depth].append(latents["a"][depth])
            logits.append(model.compute_logits(coda["a"]))

    assert not any(states.values())  # a batch that stayed packed made no entry
    expected = _oracle(model, tokens["a"], _latent_bank(7), passes, depths)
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

    _close(logits, _oracle(model, tokens, _latent_bank(7), 32, (32,))[32][1])


def _seeded(seed, positions):
    positions = torch.as_tensor(positions, dtype=torch.int64)
    return initial_latent(torch.full_like(positions, seed), positions, WIDTH, dtype=torch.float32)


@torch.inference_mode()
def test_prelude_saves_the_latent_of_each_span_seed_and_position(monkeypatch, weights):
    states = {}
    spans = [LoopSpan("a", 0, 2, 0), LoopSpan("b", 0, 3, 0)]
    with _huginn(monkeypatch, weights, seeded=True) as model:
        model.seed_of = {"a": 5, "b": -7}
        _run(model, LoopOp.PRELUDE, spans, states, {"a": [1, 2], "b": [1, 2, 3]})

    assert torch.equal(states["a"][0].latent, _seeded(5, [0, 1]))
    assert torch.equal(states["b"][0].latent, _seeded(-7, [0, 1, 2]))
    assert not torch.equal(states["a"][0].latent, states["a"][0].injection)


@torch.inference_mode()
def test_dense_forward_uses_seed_zero(monkeypatch, weights):
    tokens = [3, 14, 15, 9, 2]
    with _huginn(monkeypatch, weights, passes=32, seeded=True) as model:
        HistoryAttention.rows = [("dense", 0, 5)]
        logits = model.compute_logits(model(torch.tensor(tokens), torch.arange(5)))

    _close(logits, _oracle(model, tokens, _seeded(0, range(5)), 32, (32,))[32][1])


CHUNKS = [("a", 0, 2), ("b", 0, 3), ("c", 0, 4)]


def _batch_inputs(model):
    tokens = {name: _tokens(seed, 8) for seed, (name, _, _) in enumerate(CHUNKS)}
    for seed, (name, _, _) in enumerate(CHUNKS):
        model.latents[name] = _latent_bank(seed + 20)
    return tokens


def _rotate(step):
    order = [0, 1, 2]
    return order[step % 3 :] + order[: step % 3]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "orders",
    [lambda step: (2, 0, 1), _rotate, lambda step: (2, 1, 0) if step % 2 else (0, 1, 2)],
    ids=["fixed", "rotating", "alternating"],
)
@torch.inference_mode()
def test_reordered_batch_equals_requests_run_alone(monkeypatch, weights, packed, orders):
    with _huginn(monkeypatch, weights, packed=packed) as model:
        tokens = _batch_inputs(model)
        together = _run_batch(model, {}, tokens, CHUNKS, orders)
        alone = [_run_batch(model, {}, tokens, [chunk]) for chunk in CHUNKS]

    for (name, _, count), (latents, coda) in zip(CHUNKS, alone, strict=True):
        assert coda[name].shape == (count, WIDTH)
        for depth in range(1, 5):
            _close(together[0][name][depth], latents[name][depth])
        _close(together[1][name], coda[name])


@torch.inference_mode()
def test_injection_is_unchanged_and_no_state_remains(monkeypatch, weights):
    states = {}
    with _huginn(monkeypatch, weights) as model:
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
            assert state.injection is None
            assert state.latent._base is None  # owns its rows, not a view of the batch

        _run(model, LoopOp.CODA, spans, states, tokens)

    assert states == {"a": {}, "b": {}, "c": {}}


@torch.inference_mode()
def test_mixed_depth_group_raises_and_keeps_state(monkeypatch, weights):
    states = {}
    with _huginn(monkeypatch, weights) as model:
        tokens = _batch_inputs(model)
        _run(model, LoopOp.PRELUDE, [_span(model, c) for c in CHUNKS[:2]], states, tokens)
        mixed = [_span(model, CHUNKS[0], 0), _span(model, CHUNKS[1], 1)]
        with pytest.raises(RuntimeError, match="mixes depths"):
            _run(model, LoopOp.CORE, mixed, states, tokens)

    assert list(states["a"]) == list(states["b"]) == [0]


@torch.inference_mode()
def test_packed_state_is_bitwise_identical_and_skips_copies(monkeypatch, weights):
    """One request leaves and one joins, and the row order changes once."""

    def schedule(model, tokens):
        states, outputs, inputs, results = {}, [], [], []
        core_pass = model._core_pass

        def record(positions, latent, injection, depth):
            inputs.append((latent.data_ptr(), injection.data_ptr(), latent, injection))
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
    for packed in (False, True):
        with _huginn(monkeypatch, weights, packed=packed) as model:
            runs.append(schedule(model, _batch_inputs(model)))

    (plain, _, _), (kept, inputs, results) = runs
    assert len(plain) == len(kept) == 18
    for index, (left, right) in enumerate(zip(plain, kept, strict=True)):
        assert torch.equal(left, right), index

    # An unchanged group keeps working in the same stack.
    for later, earlier in ((1, 0), (4, 3), (5, 4)):
        assert inputs[later][:2] == inputs[earlier][:2]
    assert inputs[2][:2] != inputs[1][:2]  # reordered rows are cut apart and rejoined


def _engine(monkeypatch, scheduler, model, *, greedy=False):
    """The real scheduler and runner grouping and cleanup around the CPU model.

    The runner's forward submission is replaced: each group runs the model with its
    rows in reverse scheduling order. With ``greedy`` the sampled token is the argmax
    of the model's own logits, otherwise a fixed token.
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

    def add_seeded(name, prompt, seed, max_tokens):
        requests[name] = huginn_request(name, prompt=prompt, seed=seed, max_tokens=max_tokens)
        model.seed_of[name] = latent_seed(name, seed)
        scheduler.add_request(requests[name])

    def acknowledge(current):
        if not greedy:
            complete(scheduler, current)
            return
        from vllm.v1.outputs import ModelRunnerOutput

        sampled = []
        for span in current.spans:
            row = outputs[span.request_id, span.token_end - 1] if span.sample else None
            sampled.append([] if row is None else [int(model.compute_logits(row[None]).argmax())])
        req_ids = [span.request_id for span in current.spans]
        scheduler.update_from_output(
            current, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
        )

    def step():
        current = plan()
        execute(current)
        acknowledge(current)
        return current

    return SimpleNamespace(
        runner=runner,
        add=add,
        add_seeded=add_seeded,
        plan=plan,
        execute=execute,
        step=step,
        acknowledge=acknowledge,
        requests=requests,
        outputs=outputs,
        forwards=forwards,
    )


def _assert_request_matches_oracle(engine, model, name, seed):
    """Every CODA output of the request against one dense pass over its tokens."""
    positions = sorted(position for owner, position in engine.outputs if owner == name)
    count = positions[-1] + 1
    assert positions == list(range(count))
    tokens = engine.requests[name].all_token_ids[:count]
    expected = _oracle(model, tokens, _latent_bank(seed, 32), 4, (4,))[4][1]
    actual = model.compute_logits(
        torch.stack([engine.outputs[name, position] for position in positions])
    )
    _close(actual, expected)


@pytest.fixture
def huginn_scheduler(scheduler_config_factory):
    return make_huginn_scheduler(scheduler_config_factory, depth=4)


def _drain(engine, scheduler):
    for _ in range(200):
        if not (scheduler.get_num_unfinished_requests() or scheduler.has_finished_requests()):
            return
        engine.step()
    pytest.fail("the scheduler did not drain")


@torch.inference_mode()
def test_runner_finish_leaves_no_state(monkeypatch, weights, huginn_scheduler):
    with _huginn(monkeypatch, weights) as model:
        engine = _engine(monkeypatch, huginn_scheduler, model)
        engine.add("a", [1, 2, 3], 1)
        engine.step()
        engine.step()
        engine.add("b", [4, 5, 6, 7, 8], 2)  # joins at a different depth
        _drain(engine, huginn_scheduler)

        assert engine.runner._loop_states == {}
        _assert_request_matches_oracle(engine, model, "a", 1)
        _assert_request_matches_oracle(engine, model, "b", 2)
        cores = [spans for op, spans in engine.forwards if op is LoopOp.CORE]
        assert any(len(spans) > 1 for spans in cores)


@torch.inference_mode()
def test_runner_abort_with_spans_in_flight_and_reused_id(monkeypatch, weights, huginn_scheduler):
    with _huginn(monkeypatch, weights) as model:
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
        _assert_request_matches_oracle(engine, model, "a", 4)


@torch.inference_mode()
def test_runner_preemption_drops_state_before_replay(monkeypatch, weights, huginn_scheduler):
    with _huginn(monkeypatch, weights) as model:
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
        _assert_request_matches_oracle(engine, model, "a", 1)


@torch.inference_mode()
def test_runner_decodes_each_request_at_its_own_depth(monkeypatch, weights, huginn_scheduler):
    """A lower decode depth reads only the KV histories of the passes it runs."""
    targets = {"a": 2, "b": None, "c": 1}
    prompts = {"a": [1, 2, 3], "b": [4, 5, 6, 7], "c": [8, 9]}
    with _huginn(monkeypatch, weights) as model:
        engine = _engine(monkeypatch, huginn_scheduler, model)
        for seed, (name, target) in enumerate(targets.items()):
            model.latents[name] = _latent_bank(seed + 1, 32)
            extra = None if target is None else {"rlt_target_loops": target}
            engine.requests[name] = huginn_request(
                name, prompt=prompts[name], max_tokens=5, extra_args=extra
            )
            huginn_scheduler.add_request(engine.requests[name])
        _drain(engine, huginn_scheduler)
        assert engine.runner._loop_states == {}

        for seed, (name, target) in enumerate(targets.items()):
            count = len(engine.requests[name].all_token_ids) - 1
            tokens = engine.requests[name].all_token_ids[:count]
            depth = target or 4
            expected = _oracle(model, tokens, _latent_bank(seed + 1, 32), 4, (depth, 4))
            prompt = len(prompts[name])
            assert count > prompt
            # Each pass has a history of its own, so a state after `depth` passes is
            # the dense one. The Coda has one history: its prompt rows stay full depth.
            states = torch.cat((expected[4][0][:prompt], expected[depth][0][prompt:]))
            logits = _dense_coda(model, states)
            actual = model.compute_logits(
                torch.stack([engine.outputs[name, p] for p in range(count)])
            )
            _close(actual, logits)
            if depth != 4:  # the tolerance separates the two depths
                assert (logits[prompt:] - expected[4][1][prompt:]).abs().max() > 100 * ATOL


def _serve_ahead(engine, scheduler, *, abort=None, window=2):
    """Plan up to ``window`` steps before the oldest one runs, as async scheduling does."""
    from vllm.v1.request import RequestStatus

    queue, overlapped, steps = deque(), 0, 0
    while (
        scheduler.get_num_unfinished_requests()
        or scheduler.has_finished_requests()
        or any(plan.spans or plan.finished_req_ids for plan in queue)
    ):
        steps += 1
        assert steps < 1000, "the scheduler did not drain"
        if len(queue) < window:
            queue.append(engine.plan())
            overlapped += len(queue) > 1 and bool(queue[0].spans) and bool(queue[-1].spans)
            if len(queue) < window:
                continue
        current = queue.popleft()
        engine.execute(current)
        engine.acknowledge(current)
        if abort is not None and steps >= 6:
            scheduler.finish_requests(abort, RequestStatus.FINISHED_ABORTED)
            abort = None
    return overlapped


@pytest.mark.parametrize("abort, num_kv_blocks", [(None, 64), ("b", 64), (None, 5)])
@torch.inference_mode()
def test_async_scheduling_with_lookahead_matches_dense(
    monkeypatch, weights, scheduler_config_factory, abort, num_kv_blocks
):
    """Chunked prefill and decode planned ahead, with a cancel and with KV pressure."""
    scheduler = make_huginn_scheduler(
        scheduler_config_factory,
        depth=4,
        async_scheduling=True,
        num_kv_blocks=num_kv_blocks,
        long_prefill_token_threshold=3,
    )
    with _huginn(monkeypatch, weights, seeded=True) as model:
        engine = _engine(monkeypatch, scheduler, model, greedy=True)
        for name, prompt in PROMPTS.items():
            engine.add_seeded(name, prompt, SEEDS[name], MAX_TOKENS)
        overlapped = _serve_ahead(engine, scheduler, abort=abort)

        assert overlapped
        assert engine.runner._loop_states == {}
        for name, request_ in engine.requests.items():
            if name == abort:
                continue
            assert len(request_.output_token_ids) == MAX_TOKENS
            tokens = request_.all_token_ids[:-1]
            latents = _seeded(model.seed_of[name], range(len(tokens)))
            actual = model.compute_logits(
                torch.stack([engine.outputs[name, p] for p in range(len(tokens))])
            )
            _close(actual, _oracle(model, tokens, latents, 4, (4,))[4][1])
        if num_kv_blocks == 5:
            assert any(r.num_preemptions for r in engine.requests.values())


class _ReplayPool:
    """Stands in for FULL decode graphs on CPU.

    Like the real manager, graphs with the same stack shape share one input buffer,
    and one output buffer is reused. Whatever is dead is filled with NaN.
    """

    warming_up = False

    def __init__(self, width):
        self.full_decode_sizes = (width,)
        self.graphs, self.calls, self.stacks = {}, [], {}
        self.output = None

    def mode_for(self, step):
        from vllm.config.compilation import CUDAGraphMode

        return CUDAGraphMode.FULL

    def run(self, variant, step, function, stack, *inputs, mode, positions_index, **blocks):
        assert positions_index == len(inputs)
        stack_in, stack_out = blocks["stack_input_blocks"], blocks["stack_output_blocks"]
        if variant not in self.graphs:
            self.graphs[variant] = function, [tensor.clone() for tensor in inputs]
        function, buffers = self.graphs[variant]
        buffer = self.stacks.setdefault(stack.shape, torch.empty_like(stack))
        if stack is not buffer:
            buffer[:stack_in].copy_(stack[:stack_in])
        for target, source in zip(buffers, inputs, strict=True):
            target.copy_(source)
        if self.output is not None:
            self.output.fill_(float("nan"))
        result = function(buffer, *buffers)
        self.calls.append(variant)
        prepared = step.prepared_batch
        if stack_out:
            if prepared is not None and prepared.keep_model_state:
                step.graph_stack = buffer
                return result, True
            if stack is not buffer:
                stack[:stack_out].copy_(buffer[:stack_out])
            buffer.fill_(float("nan"))
            return result, True
        self.output = result.clone()
        buffer.fill_(float("nan"))
        return self.output, True


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_replayed_graphs_with_shared_buffers_match_dense(monkeypatch, weights, packed):
    """Two padded batches take turns, and each runs some passes in a row."""
    width = 4
    groups = [[("a", 0, 1), ("b", 0, 1)], [("c", 0, 1), ("d", 0, 1)]]
    tokens = {"a": [3], "b": [14], "c": [15], "d": [9]}
    seeds = {"a": 5, "b": -7, "c": 11, "d": 0}
    with _huginn(monkeypatch, weights, seeded=True) as model:
        pool = _ReplayPool(width)
        prepared = _Prepared() if packed else None  # the runner keeps one at a time
        states = {}

        def run(index, op, depth):
            spans = [_span(model, chunk, depth) for chunk in groups[index]]
            rows = len(spans)
            step = LoopExecution(op, tuple(spans), states, {}, pool)
            step.ordered_spans = tuple(spans)
            if prepared is not None:
                prepared.bind(spans)
                step.prepared_batch = prepared
            input_ids = row_seeds = None
            if op is LoopOp.PRELUDE:
                input_ids = torch.tensor(
                    [tokens[s.request_id][0] for s in spans] + [0] * (width - rows)
                )
                row_seeds = torch.tensor(
                    [seeds[s.request_id] for s in spans] + [0] * (width - rows)
                )
            HistoryAttention.rows = [(s.request_id, 0, 1) for s in spans] + [
                (f"pad{index}{row}", 0, 1) for row in range(width - rows)
            ]
            context = loop_execution.set(step)
            try:
                positions = torch.zeros(width, dtype=torch.int64)
                return model(input_ids, positions, latent_seeds=row_seeds)
            finally:
                loop_execution.reset(context)

        run(0, LoopOp.PRELUDE, 0)
        run(1, LoopOp.PRELUDE, 0)
        for index, depth in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)):
            run(index, LoopOp.CORE, depth)
        outputs = {}

        def coda(index):
            result = run(index, LoopOp.CODA, 3)
            for row, (name, _, _) in enumerate(groups[index]):
                outputs[name] = model.compute_logits(result[row : row + 1].clone())

        coda(0)
        for depth in (2, 3):
            run(1, LoopOp.CORE, depth)
        coda(1)

    assert set(pool.calls) == {("prelude",), ("coda",), *(("core", d) for d in range(4))}
    for name, token in tokens.items():
        expected = _oracle(model, token, _seeded(seeds[name], [0]), 4, (4,))[4][1]
        _close(outputs[name], expected)


PROMPTS = {"a": [1, 2, 3, 4, 5], "b": [6, 7, 8, 9, 10]}
SEEDS = {"a": 11, "b": None}  # a client seed, and one derived from the request ID
MAX_TOKENS = 7


def _keys(spans):
    return [(s.request_id, p) for s in spans for p in range(s.token_start, s.token_end)]


def _record(monkeypatch, model):
    """Every starting latent and every state the model computes, per position."""
    latents, states = defaultdict(list), defaultdict(list)
    initial, core_pass = model._initial_latent, model._core_pass

    def initial_latent_of(positions, seeds):
        out = initial(positions, seeds)
        for key, row in zip(_keys(loop_execution.get().ordered_spans), out, strict=True):
            latents[key].append(row.clone())
        return out

    def core_pass_of(positions, latent, injection, depth):
        out = core_pass(positions, latent, injection, depth)
        for key, row in zip(_keys(loop_execution.get().ordered_spans), out, strict=True):
            states[(*key, depth)].append(row.clone())
        return out

    monkeypatch.setattr(model, "_initial_latent", initial_latent_of)
    monkeypatch.setattr(model, "_core_pass", core_pass_of)
    return latents, states


def _serve(monkeypatch, weights, scheduler, *, reset_after=None, seeds=SEEDS):
    """Serve two requests greedily to completion with the model's own latents.

    ``reset_after`` calls ``reset_prefix_cache`` once, when every request has that
    many output tokens.
    """
    with _huginn(monkeypatch, weights, seeded=True) as model:
        latents, states = _record(monkeypatch, model)
        engine = _engine(monkeypatch, scheduler, model, greedy=True)
        for name, prompt in PROMPTS.items():
            engine.add_seeded(name, prompt, seeds[name], MAX_TOKENS)
        resets = 0
        for _ in range(600):
            if not (scheduler.get_num_unfinished_requests() or scheduler.has_finished_requests()):
                break
            engine.step()
            if (
                reset_after is not None
                and not resets
                and all(r.num_output_tokens >= reset_after for r in engine.requests.values())
            ):
                assert not any(r.is_finished() for r in engine.requests.values())
                assert scheduler.reset_prefix_cache(reset_running_requests=True)
                resets += 1
        else:
            pytest.fail("the scheduler did not drain")
        assert engine.runner._loop_states == {}
        assert resets == (reset_after is not None)
        logits = {
            name: model.compute_logits(
                torch.stack([engine.outputs[name, p] for p in range(len(r.all_token_ids) - 1)])
            )
            for name, r in engine.requests.items()
        }
    return SimpleNamespace(
        tokens={name: list(r.output_token_ids) for name, r in engine.requests.items()},
        all_tokens={name: list(r.all_token_ids) for name, r in engine.requests.items()},
        preemptions={name: r.num_preemptions for name, r in engine.requests.items()},
        model=model,
        latent_seeds=dict(model.seed_of),
        latents=latents,
        states=states,
        logits=logits,
    )


@pytest.mark.parametrize("interrupt", ["kv_pressure", "reset_prefix_cache"])
@torch.inference_mode()
def test_replay_gives_the_same_latents_states_and_tokens(
    monkeypatch, weights, scheduler_config_factory, interrupt
):
    def scheduler(blocks):
        return make_huginn_scheduler(scheduler_config_factory, depth=4, num_kv_blocks=blocks)

    base = _serve(monkeypatch, weights, scheduler(64))
    if interrupt == "kv_pressure":
        replayed = _serve(monkeypatch, weights, scheduler(5))
    else:
        replayed = _serve(monkeypatch, weights, scheduler(64), reset_after=3)

    assert base.preemptions == {"a": 0, "b": 0}
    assert sum(replayed.preemptions.values()) >= 1
    if interrupt == "reset_prefix_cache":
        assert replayed.preemptions == {"a": 1, "b": 1}
    # Generated positions, not only prompt positions, were computed a second time.
    again = {key for key, rows in replayed.latents.items() if len(rows) > 1}
    assert any(position >= len(PROMPTS[name]) for name, position in again)

    assert [len(tokens) for tokens in base.tokens.values()] == [MAX_TOKENS] * 2
    assert replayed.tokens == base.tokens
    assert replayed.latents.keys() == base.latents.keys()
    for key, rows in replayed.latents.items():
        for row in rows:
            assert torch.equal(row, base.latents[key][0]), key
    assert replayed.states.keys() == base.states.keys()
    worst = 0.0
    for key, rows in replayed.states.items():
        for row in rows:
            worst = max(worst, (row - base.states[key][0]).abs().max().item())
    assert worst <= ATOL


@torch.inference_mode()
def test_served_requests_match_the_oracle_with_their_seeds(
    monkeypatch, weights, scheduler_config_factory
):
    """The seed travels from the request through the span to every position."""

    def serve(seeds):
        scheduler = make_huginn_scheduler(scheduler_config_factory, depth=4)
        return _serve(monkeypatch, weights, scheduler, seeds=seeds)

    served, other = serve(SEEDS), serve({"a": 12, "b": None})

    assert served.latent_seeds == {"a": latent_seed("a", 11), "b": latent_seed("b", None)}
    for name, seed in served.latent_seeds.items():
        tokens = served.all_tokens[name][:-1]  # the last sampled token is never an input
        latents = _seeded(seed, range(len(tokens)))
        _close(served.logits[name], _oracle(served.model, tokens, latents, 4, (4,))[4][1])
    # The client seed changes request a and leaves the unseeded request b alone.
    assert (other.states["a", 0, 3][0] - served.states["a", 0, 3][0]).abs().max() > 100 * ATOL
    _close(other.states["b", 0, 3][0], served.states["b", 0, 3][0])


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
