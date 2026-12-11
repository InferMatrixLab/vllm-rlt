from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.plugin._runner_helpers import _make_runner


def test_block_probability_cache_is_allocated_in_memory_profiling(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = _make_runner()
    runner._block_draft_logits = None
    runner._block_draft_token_ids = torch.empty((2, 4), dtype=torch.long)
    runner.max_num_reqs = 2
    runner.vocab_size = 16
    runner.device = "cpu"

    def native_profile(self, randomize_inputs):
        assert randomize_inputs
        assert self._block_draft_logits.values.shape == (2, 4, 16)
        assert self._block_draft_logits.values.dtype == torch.float32

    monkeypatch.setattr(GPUModelRunner, "profile_run", native_profile)
    runner.profile_run(randomize_inputs=True)
    cache = runner._block_draft_logits
    runner.profile_run(randomize_inputs=True)
    assert runner._block_draft_logits is cache


def test_dummy_sampler_run_profiles_block_verify_logits_peak(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker import speculative

    runner = _make_runner()
    cache = torch.full((4, 3, 8), float("-inf"), dtype=torch.float32)
    runner._block_draft_logits = SimpleNamespace(values=cache)
    runner._block_draft_token_ids = torch.full((4, 3), 7, dtype=torch.long)
    runner.max_num_reqs = 4
    runner.max_num_tokens = 16
    runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=10)
    )
    added = []
    applied = []
    runner.sampler = SimpleNamespace(
        add_request=lambda req_idx, params: added.append((req_idx, params.temperature)),
        apply_staged_writes=lambda: applied.append(True),
    )
    runner.input_buffers = object()
    monkeypatch.setattr(GPUModelRunner, "_dummy_sampler_run", lambda self, h: None)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        speculative.InputBatch,
        "make_dummy",
        classmethod(
            lambda cls, num_reqs, rows, buffers: SimpleNamespace(
                num_reqs=num_reqs,
                num_tokens=rows,
                query_start_loc=torch.arange(0, rows + 1, rows // num_reqs, dtype=torch.int32),
            )
        ),
    )
    seen = []

    def fake_sample_targets(r, batch, hidden, offsets, width):
        seen.append((batch.num_reqs, tuple(hidden.shape), offsets.tolist(), width))
        assert (r._block_draft_token_ids[:2, :3] == 0).all()
        assert (r._block_draft_logits.values[:2, :3, 0] == 0.0).all()
        return torch.zeros((batch.num_reqs, width), dtype=torch.int32), torch.ones(
            batch.num_reqs, dtype=torch.int32
        )

    monkeypatch.setattr(speculative, "_sample_block_targets", fake_sample_targets)

    runner._dummy_sampler_run(torch.zeros((4, 16), dtype=torch.bfloat16))
    assert seen == [(2, (8, 16), [0, 4, 8], 4)]
    assert [req_idx for req_idx, _ in added] == [0, 1]
    assert all(temp > 0 for _, temp in added)
    assert applied == [True]
    assert torch.isneginf(cache).all()


@pytest.mark.gpu
def test_mixed_greedy_and_stochastic_uneven_block_verify_respects_padding(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.states import SamplingStates
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    from vllm_rlt.worker import speculative
    from vllm_rlt.worker.speculative import _sample_block_drafts, verify_speculative_block

    vocab = 4
    sampling = SamplingStates(2, vocab)
    sampling.add_request(0, SamplingParams(temperature=0.0, seed=11))
    sampling.add_request(
        1,
        SamplingParams(temperature=0.7, top_k=3, top_p=0.95, min_p=0.25, seed=29),
    )
    sampling.apply_staged_writes()

    draft_cache = DraftLogitsCache(
        2, 3, vocab, dtype=torch.float32, fill=float("-inf"), device="cuda"
    )
    updates = []
    runner = SimpleNamespace(
        sampler=SimpleNamespace(sampling_states=sampling, use_fp64_gumbel=False),
        model_state=SimpleNamespace(compute_sample_logits=lambda hidden: hidden.clone()),
        masked_token_ids=None,
        _block_draft_token_ids=torch.zeros((2, 3), dtype=torch.long, device="cuda"),
        _block_draft_logits=draft_cache,
        main_stream=None,
        output_copy_stream=None,
        check_ep_fault=False,
        postprocess_sampled=lambda *args: updates.append(args),
        execute_model_state=None,
    )
    # Request 0 (greedy, width 2 -> 1 draft) and request 1 (stochastic, width 4 -> 3 drafts).
    # For request 1, token 2 sits inside top_p=0.95 (p(1) ~ 0.865) but below min_p=0.25
    # (exp((2.7 - 4.0) / 0.7) ~ 0.156 < 0.25), so min_p alone prunes the support to token 1.
    slots = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    idx_np = np.array([0, 1], dtype=np.int32)
    draft_logits = torch.tensor([[5.0, 1.0, 0.0, 0.0], [-10.0, 4.0, 2.7, -10.0]], device="cuda")
    for col in range(3):
        draft_batch = SimpleNamespace(
            num_tokens=2,
            idx_mapping=slots,
            idx_mapping_np=idx_np,
            positions=torch.tensor([10 + col, 20 + col], dtype=torch.long, device="cuda"),
        )
        proposals = _sample_block_drafts(
            runner,
            draft_batch,
            draft_logits,
            torch.full((2,), col, dtype=torch.long, device="cuda"),
        )
        runner._block_draft_token_ids[:, col] = proposals
        assert proposals[1].item() == 1

    # Verify batch has lengths [2, 4] (num_tokens=6) with 2 trailing NaN padding rows in hidden.
    target_hidden = torch.cat(
        [
            torch.tensor([[5.0, 1.0, 0.0, 0.0], [1.0, 5.0, 0.0, 0.0]], device="cuda"),
            draft_logits[1:2].expand(4, vocab),
            torch.full((2, vocab), float("nan"), device="cuda"),
        ],
        dim=0,
    )
    verify_batch = SimpleNamespace(
        req_ids=["greedy", "stochastic"],
        num_reqs=2,
        num_tokens=6,
        num_scheduled_tokens=np.array([2, 4], dtype=np.int32),
        idx_mapping=slots,
        idx_mapping_np=idx_np,
        query_start_loc=torch.tensor([0, 2, 6], dtype=torch.int32, device="cuda"),
        positions=torch.tensor([10, 11, 20, 21, 22, 23, 0, 0], dtype=torch.long, device="cuda"),
    )
    runner.execute_model_state = SimpleNamespace(
        input_batch=verify_batch,
        hidden_states=target_hidden,
        cudagraph_stats=None,
    )
    monkeypatch.setattr(speculative, "AsyncOutput", lambda _, sampler, *args: sampler)
    output = verify_speculative_block(runner)
    assert output.num_sampled[0].item() == 2
    assert output.sampled_token_ids[0, :2].tolist() == [0, 1]
    assert output.num_sampled[1].item() == 4
    assert output.sampled_token_ids[1, :4].tolist() == [1, 1, 1, 1]
    assert len(updates) == 1
    assert runner.execute_model_state is None


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["partial", "disjoint", "equal"])
def test_stochastic_block_preserves_filtered_target_distribution(mode):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.sample.states import SamplingStates
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    from vllm_rlt.worker.speculative import _sample_block_drafts, _sample_block_targets

    count, vocab = 8192, 4
    temperature = 0.65
    target_weights = torch.tensor([0.55, 0.26, 0.12, 0.07], device="cuda")
    draft_weights = (
        target_weights if mode == "equal" else torch.tensor([0.15, 0.05, 0.60, 0.20], device="cuda")
    )

    sampling = SamplingStates(count, vocab)
    sampling.temperature.np.fill(temperature)
    sampling.top_k.np.fill(1 if mode == "disjoint" else 3)
    sampling.top_p.np.fill(0.90)
    sampling.seeds.np[:] = np.arange(123, count + 123, dtype=np.int64)
    sampling.apply_staged_writes()
    slots = torch.arange(count, dtype=torch.int32, device="cuda")
    idx_mapping_np = np.arange(count, dtype=np.int32)
    draft_batch = SimpleNamespace(
        num_tokens=count,
        idx_mapping=slots,
        idx_mapping_np=idx_mapping_np,
        positions=torch.full((count,), 12, dtype=torch.long, device="cuda"),
    )
    verify_batch = SimpleNamespace(
        num_tokens=2 * count,
        idx_mapping=slots,
        idx_mapping_np=idx_mapping_np,
        positions=torch.tensor([12, 13], device="cuda").repeat(count),
    )
    runner = SimpleNamespace(
        sampler=SimpleNamespace(sampling_states=sampling, use_fp64_gumbel=False),
        model_state=SimpleNamespace(compute_sample_logits=lambda hidden: hidden.clone()),
        masked_token_ids=None,
        _block_draft_token_ids=torch.empty((count, 1), dtype=torch.long, device="cuda"),
        _block_draft_logits=DraftLogitsCache(
            count, 1, vocab, dtype=torch.float32, fill=float("-inf"), device="cuda"
        ),
    )
    proposals = _sample_block_drafts(
        runner,
        draft_batch,
        (temperature * draft_weights.log()).expand(count, vocab),
        torch.zeros(count, dtype=torch.long, device="cuda"),
    )
    runner._block_draft_token_ids[:, 0] = proposals
    logits = (temperature * target_weights.log()).expand(count * 2, vocab)
    offsets = torch.arange(0, 2 * count + 1, 2, dtype=torch.int32, device="cuda")
    tokens, accepted = _sample_block_targets(runner, verify_batch, logits, offsets, 2)
    repeated_tokens, repeated_counts = _sample_block_targets(
        runner, verify_batch, logits, offsets, 2
    )
    torch.testing.assert_close(
        tokens[torch.arange(2, device="cuda") < accepted[:, None]],
        repeated_tokens[torch.arange(2, device="cuda") < repeated_counts[:, None]],
    )
    torch.testing.assert_close(accepted, repeated_counts)

    if mode == "disjoint":
        assert (proposals == 2).all() and (tokens[:, 0] == 0).all()
        assert (accepted == 1).all()
        return

    p = np.array([0.55, 0.26, 0.12, 0.0]) / 0.93
    q = p if mode == "equal" else np.array([0.15, 0.0, 0.60, 0.20]) / 0.95
    for observed, expected in ((tokens[:, 0], p), (proposals, q)):
        frequencies = torch.bincount(observed, minlength=vocab).cpu().numpy() / count
        assert np.all(
            np.abs(frequencies - expected) <= 6 * np.sqrt(expected * (1 - expected) / count)
        )
    if mode == "equal":
        assert (accepted == 2).all()
    else:
        expected = np.minimum(p, q).sum()
        frequency = (accepted == 2).float().mean().item()
        assert abs(frequency - expected) <= 6 * np.sqrt(expected * (1 - expected) / count)
