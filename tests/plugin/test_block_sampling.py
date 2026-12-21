from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _block_runner(sampling, count, vocab, updates=None):
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    slots = torch.arange(count, dtype=torch.int32, device="cuda")
    idx_np = np.arange(count, dtype=np.int32)
    runner = SimpleNamespace(
        sampler=SimpleNamespace(sampling_states=sampling, use_fp64_gumbel=False),
        model_state=SimpleNamespace(compute_sample_logits=lambda h: h.clone()),
        masked_token_ids=None,
        _block_draft_token_ids=torch.zeros((count, 1), dtype=torch.long, device="cuda"),
        _block_draft_logits=DraftLogitsCache(
            count, 1, vocab, dtype=torch.float32, fill=float("-inf"), device="cuda"
        ),
        main_stream=None,
        output_copy_stream=None,
        check_ep_fault=False,
        postprocess_sampled=lambda *args: updates.append(args) if updates is not None else None,
        execute_model_state=None,
    )
    return runner, slots, idx_np


@pytest.mark.gpu
def test_mixed_greedy_and_stochastic_block_verify_respects_padding(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    from vllm_rlt.worker import speculative
    from vllm_rlt.worker.speculative import _sample_block_drafts, verify_speculative_block

    sampling = SamplingStates(2, 4)
    sampling.add_request(0, SamplingParams(temperature=0.0, seed=11))
    # Token 2 sits inside top_p=0.95 (p(1)~0.865) but below min_p=0.25 -> pruned to token 1.
    sampling.add_request(
        1, SamplingParams(temperature=0.7, top_k=3, top_p=0.95, min_p=0.25, seed=29)
    )
    sampling.apply_staged_writes()

    updates = []
    runner, slots, idx_np = _block_runner(sampling, 2, 4, updates)
    draft_logits = torch.tensor([[5.0, 1.0, 0.0, 0.0], [-10.0, 4.0, 2.7, -10.0]], device="cuda")
    draft_pos = torch.tensor([10, 20], dtype=torch.long, device="cuda")
    draft_batch = SimpleNamespace(
        num_tokens=2, idx_mapping=slots, idx_mapping_np=idx_np, positions=draft_pos
    )
    proposals = _sample_block_drafts(
        runner, draft_batch, draft_logits, torch.zeros(2, dtype=torch.long, device="cuda")
    )
    runner._block_draft_token_ids[:, 0] = proposals
    assert proposals[1].item() == 1

    target_hidden = torch.cat(
        [
            torch.tensor([[5.0, 1.0, 0.0, 0.0], [1.0, 5.0, 0.0, 0.0]], device="cuda"),
            draft_logits[1:2].expand(2, 4),
            torch.full((2, 4), float("nan"), device="cuda"),
        ]
    )
    verify_batch = SimpleNamespace(
        req_ids=["greedy", "stochastic"],
        num_reqs=2,
        num_tokens=4,
        num_scheduled_tokens=np.array([2, 2], dtype=np.int32),
        idx_mapping=slots,
        idx_mapping_np=idx_np,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda"),
        positions=torch.tensor([10, 11, 20, 21, 0, 0], dtype=torch.long, device="cuda"),
    )
    runner.execute_model_state = SimpleNamespace(
        input_batch=verify_batch, hidden_states=target_hidden, cudagraph_stats=None
    )
    monkeypatch.setattr(speculative, "AsyncOutput", lambda _, sampler, *args: sampler)
    output = verify_speculative_block(runner)
    assert output.num_sampled.tolist() == [2, 2]
    assert output.sampled_token_ids[:, :2].tolist() == [[0, 1], [1, 1]]
    assert len(updates) == 1 and runner.execute_model_state is None


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["partial", "disjoint", "equal"])
def test_stochastic_block_preserves_filtered_target_distribution(mode):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    from vllm_rlt.worker.speculative import _sample_block_drafts, _sample_block_targets

    count, vocab, temp = 8192, 4, 0.65
    target_w = torch.tensor([0.55, 0.26, 0.12, 0.07], device="cuda")
    draft_w = target_w if mode == "equal" else torch.tensor([0.15, 0.05, 0.60, 0.20], device="cuda")
    sampling = SamplingStates(count, vocab)
    sampling.temperature.np.fill(temp)
    sampling.top_k.np.fill(1 if mode == "disjoint" else 3)
    sampling.top_p.np.fill(0.90)
    sampling.seeds.np[:] = np.arange(123, count + 123, dtype=np.int64)
    sampling.apply_staged_writes()

    runner, slots, idx_np = _block_runner(sampling, count, vocab)
    draft_pos = torch.full((count,), 12, dtype=torch.long, device="cuda")
    verify_pos = torch.tensor([12, 13], device="cuda").repeat(count)
    draft_batch = SimpleNamespace(
        num_tokens=count, idx_mapping=slots, idx_mapping_np=idx_np, positions=draft_pos
    )
    verify_batch = SimpleNamespace(
        num_tokens=2 * count, idx_mapping=slots, idx_mapping_np=idx_np, positions=verify_pos
    )
    proposals = _sample_block_drafts(
        runner,
        draft_batch,
        (temp * draft_w.log()).expand(count, vocab),
        torch.zeros(count, dtype=torch.long, device="cuda"),
    )
    runner._block_draft_token_ids[:, 0] = proposals
    logits = (temp * target_w.log()).expand(count * 2, vocab)
    offsets = torch.arange(0, 2 * count + 1, 2, dtype=torch.int32, device="cuda")
    tokens, accepted = _sample_block_targets(runner, verify_batch, logits, offsets, 2)
    rep_tokens, rep_counts = _sample_block_targets(runner, verify_batch, logits, offsets, 2)
    cols = torch.arange(2, device="cuda")
    torch.testing.assert_close(
        tokens[cols < accepted[:, None]], rep_tokens[cols < rep_counts[:, None]]
    )
    torch.testing.assert_close(accepted, rep_counts)
    if mode == "disjoint":
        assert (proposals == 2).all() and (tokens[:, 0] == 0).all() and (accepted == 1).all()
        return
    p = np.array([0.55, 0.26, 0.12, 0.0]) / 0.93
    q = p if mode == "equal" else np.array([0.15, 0.0, 0.60, 0.20]) / 0.95
    for observed, expected in ((tokens[:, 0], p), (proposals, q)):
        freq = torch.bincount(observed, minlength=vocab).cpu().numpy() / count
        assert np.all(np.abs(freq - expected) <= 6 * np.sqrt(expected * (1 - expected) / count))
    if mode == "equal":
        assert (accepted == 2).all()
    else:
        exp = np.minimum(p, q).sum()
        assert abs((accepted == 2).float().mean().item() - exp) <= 6 * np.sqrt(
            exp * (1 - exp) / count
        )
