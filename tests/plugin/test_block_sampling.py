from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _block_runner(sampling, count, vocab, updates=None):
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    slots = torch.arange(count, dtype=torch.int32, device="cuda")
    idx_np = np.arange(count, dtype=np.int32)
    runner = SimpleNamespace(
        sampler=SimpleNamespace(
            sampling_states=sampling,
            use_fp64_gumbel=False,
            compute_nans=False,
            may_mask_logits=np.array([sampling.masks_logits(i) for i in range(count)], dtype=bool),
        ),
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
    tokens, accepted = _sample_block_targets(runner, verify_batch, logits.clone(), offsets, 2)
    rep_tokens, rep_counts = _sample_block_targets(runner, verify_batch, logits.clone(), offsets, 2)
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


@pytest.mark.parametrize("stochastic", [False, True])
def test_block_verification_aggregates_raw_logit_nans_per_request(monkeypatch, stochastic):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import speculative

    events = []
    raw_logits = torch.tensor(
        [
            [float("nan"), 1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [float("nan"), float("nan"), 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
            [float("nan"), 5.0, 0.0, 0.0],
            [0.0, 0.0, 6.0, 0.0],
            [float("nan"), float("nan"), float("nan"), float("nan")],
        ]
    )

    def fake_get_num_nans(logits):
        events.append(("nans", logits.shape[0]))
        return logits.isnan().sum(dim=-1, dtype=torch.int32)

    def fake_sample_targets(runner, batch, logits, offsets, width):
        events.append(("sample", logits.shape[0]))
        logits.zero_()  # Mutate after NaN counting to prove raw logits were inspected first.
        return torch.zeros((2, width), dtype=torch.int32), torch.tensor([2, 3], dtype=torch.int32)

    monkeypatch.setattr(speculative, "get_num_nans", fake_get_num_nans)
    monkeypatch.setattr(speculative, "_sample_block_targets", fake_sample_targets)
    monkeypatch.setattr(speculative, "AsyncOutput", lambda _, sampler, *args: sampler)

    batch = SimpleNamespace(
        req_ids=["short", "long"],
        num_reqs=2,
        num_tokens=6,
        num_scheduled_tokens=np.array([2, 4], dtype=np.int32),
        idx_mapping=torch.tensor([1, 0], dtype=torch.int32),
        idx_mapping_np=np.array([1, 0], dtype=np.int32),
        query_start_loc=torch.tensor([0, 2, 6], dtype=torch.int32),
    )
    runner = SimpleNamespace(
        sampler=SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=np.array([0.7 if stochastic else 0.0, 0.0]))
            ),
            compute_nans=True,
        ),
        model_state=SimpleNamespace(compute_sample_logits=lambda h: h.clone()),
        masked_token_ids=None,
        _block_draft_token_ids=torch.tensor([[2, 3, 1], [0, 0, 0]]),
        main_stream=None,
        output_copy_stream=None,
        check_ep_fault=False,
        postprocess_sampled=lambda *args: None,
        execute_model_state=SimpleNamespace(
            input_batch=batch, hidden_states=raw_logits, cudagraph_stats=None
        ),
    )
    output = speculative.verify_speculative_block(runner)
    assert output.num_nans is not None
    assert output.num_nans.dtype is torch.int32 and output.num_nans.tolist() == [1, 3]
    if stochastic:
        assert events == [("nans", 6), ("sample", 6)]
    else:
        assert events == [("nans", 6)]


@pytest.mark.parametrize("may_mask", [False, True])
def test_block_sampling_fast_paths_and_profile_limits(monkeypatch, may_mask):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import speculative

    filtered_calls = []
    gumbel_calls = []
    reject_calls = []

    def fake_filter(sampling, logits, slots, idx_np):
        filtered_calls.append(logits.shape)
        return logits

    def fake_gumbel(logits, *args, **kwargs):
        gumbel_calls.append(kwargs)
        return torch.zeros(logits.shape[0], dtype=torch.long)

    def fake_reject(*args, **kwargs):
        reject_calls.append(kwargs)
        return torch.zeros((2, 2), dtype=torch.int32), torch.ones(2, dtype=torch.int32)

    monkeypatch.setattr(speculative, "_filter_block_logits", fake_filter)
    monkeypatch.setattr(speculative, "gumbel_sample", fake_gumbel)
    monkeypatch.setattr(speculative, "rejection_sample", fake_reject)
    monkeypatch.setattr(
        speculative,
        "expand_idx_mapping",
        lambda idx, n, offsets, w: (torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])),
    )

    sampling = SimpleNamespace(
        temperature=SimpleNamespace(gpu=torch.tensor([0.7, 0.7])),
        seeds=SimpleNamespace(gpu=torch.tensor([1, 2])),
    )
    runner = SimpleNamespace(
        sampler=SimpleNamespace(
            sampling_states=sampling,
            use_fp64_gumbel=False,
            compute_nans=False,
            may_mask_logits=np.array([may_mask, False], dtype=bool),
        ),
        model_state=SimpleNamespace(compute_sample_logits=lambda h: h.clone()),
        masked_token_ids=None,
        _block_draft_token_ids=torch.zeros((256, 8), dtype=torch.long),
        _block_draft_logits=SimpleNamespace(values=torch.full((256, 8, 4), float("-inf"))),
    )
    draft_batch = SimpleNamespace(
        num_tokens=2,
        idx_mapping=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1]),
        positions=torch.tensor([10, 20]),
    )
    speculative._sample_block_drafts(
        runner, draft_batch, torch.ones((2, 4)), torch.zeros(2, dtype=torch.long)
    )
    assert len(filtered_calls) == int(may_mask)
    assert gumbel_calls[0]["apply_temperature"] is (not may_mask)
    assert ("logits_cache_source" in gumbel_calls[0]) is may_mask

    verify_batch = SimpleNamespace(
        num_tokens=4,
        idx_mapping=torch.tensor([0, 1]),
        idx_mapping_np=np.array([0, 1]),
        positions=torch.tensor([10, 11, 20, 21]),
    )
    speculative._sample_block_targets(
        runner, verify_batch, torch.ones((4, 4)), torch.tensor([0, 2, 4]), 2
    )
    assert reject_calls[0]["skip_masked_vocab_blocks"] is may_mask

    # Profile batching respects max_num_active_seqs (32 * 9 = 288 rows, not 256 * 9 = 2304).
    profiled = []
    monkeypatch.setattr(
        speculative.InputBatch,
        "make_dummy",
        staticmethod(
            lambda reqs, rows, bufs: (
                profiled.append((reqs, rows))
                or SimpleNamespace(
                    query_start_loc=torch.arange(0, rows + 1, rows // reqs, dtype=torch.int32)
                )
            )
        ),
    )
    monkeypatch.setattr(
        speculative,
        "_sample_block_targets",
        lambda r, b, logits, o, w: (torch.zeros((1, w)), torch.ones(1)),
    )
    runner.max_num_reqs = 256
    runner.max_num_tokens = 4096
    runner.input_buffers = None
    runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_scheduled_tokens=4096, max_num_active_seqs=32)
    )
    speculative.profile_block_verification(runner, torch.ones((1, 4)))
    assert profiled == [(32, 288)]
