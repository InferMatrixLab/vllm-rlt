"""Numerical and CUDA Graph contracts for pooled one-token Ouro decode."""

import math

import pytest
import torch

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.models.ouro.sparse import OuroSparseReferencePool
from vllm_rlt.ops import ouro_sparse_attention as op


def _oracle(scores, values, length, ratio):
    """CPU binary64 reference over logical rows, including the current token."""
    scores, values = scores.double().cpu()[..., :length], values.double().cpu()[..., :length, :]
    retained = math.ceil(length * ratio)
    pos = scores[0].argsort(descending=True, stable=True)[..., :retained]
    probs = scores[0].softmax(-1)
    dense = (probs[..., None] * values[0]).sum(-2)
    selected = torch.zeros_like(probs).scatter_(-1, pos, 1).bool()
    mass = (probs * selected).sum(-1)
    bg = (probs[..., None] * values[0] * ~selected[..., None]).sum(-2)
    local = scores[1:].masked_fill(~selected, -torch.inf).softmax(-1)
    decoded = bg + mass[..., None] * (local[..., None] * values[1:]).sum(-2)
    return pos, scores[0].logsumexp(-1), dense, mass, bg, decoded


def test_oracle_causal_ties_and_background():
    scores = torch.tensor([[0, 0, 0, 99], [0, math.log(3), 99, 99]], dtype=torch.double)
    values = torch.tensor([[3, 6, 9, 999], [2, 6, 99, 99]]).unsqueeze(-1)
    pos, lse, dense, mass, bg, decoded = _oracle(scores, values, 3, 0.5)
    assert pos.tolist() == [0, 1]
    assert [lse, dense.item(), mass, bg.item(), decoded.item()] == pytest.approx(
        [math.log(3), 6, 2 / 3, 3, 3 + 10 / 3]
    )


@pytest.mark.parametrize("ratio", [0.1, 1.0])
def test_oracle_retention_and_stable_softmax(ratio):
    scores = torch.full((2, 11), 1000.0, dtype=torch.double)
    scores[0, -1] += math.log(2)
    scores[1].neg_()
    values = torch.ones(2, 11, 1)
    values[1, :-1], values[1, -1] = 0, 11
    pos, lse, _, mass, _, decoded = _oracle(scores, values, 11, ratio)
    assert pos.tolist() == [10, *range(math.ceil(11 * ratio) - 1)]
    assert lse == pytest.approx(1000 + math.log(12))
    assert mass == pytest.approx(1.0 if ratio == 1 else 3 / 12)
    assert decoded.item() == pytest.approx(1.0 if ratio == 1 else 0.75 + 0.25 * 5.5)


def _inputs(n, hkv, ratio, device="cuda"):
    torch.manual_seed(298)

    # Products sum exactly in FP32, including ties at the cutoff.
    def sample(*shape):
        return torch.randint(-8, 9, shape, device=device).bfloat16() / 8

    q = sample(3, 2, 16, 128)
    kv = sample(3, 9, n, hkv, 256).transpose(2, 3)
    table = torch.tensor([[7, -1, 0, -1, 4], [2, -1, 8, -1, 3]], device=device, dtype=torch.int32)[
        :, ::2
    ]
    lengths = torch.tensor([2 * n + 7, n - 3], device=device, dtype=torch.int32)
    options = LoopRuntimeConfig(ouro_sparse_mode="online", ouro_sparse_ratio=ratio)
    pool = OuroSparseReferencePool(4, 3, 16, 128, 2 * n + 7, device, options)
    pool.stage_slots([3, 1], 2)
    return q, kv, table, lengths, pool, pool.layer(1, 2)


def _check_row(inputs, row, slot, out, decoded):
    q, kv, table, lengths, pool, ref = inputs
    length = int(lengths[row])
    heads = torch.arange(16) // (16 // kv.shape[2])
    logical = kv.transpose(2, 3)[:, table[row].long()].flatten(1, 2).transpose(1, 2)
    keys, values = logical.cpu().double()[:, heads].chunk(2, -1)
    scores = (keys * q[:, row].cpu().double().unsqueeze(2)).sum(-1) / math.sqrt(128)
    pos, lse, dense, mass, bg, gold = _oracle(
        scores, values, length, pool.options.ouro_sparse_ratio
    )
    count = pos.size(-1)
    assert int(ref.counts[slot]) == count
    assert torch.equal(ref.positions[slot, :, :count].cpu().sort().values, pos.sort().values)
    assert out.dtype == decoded.dtype == torch.bfloat16

    def check(actual, expected, atol=2e-6, rtol=1e-6):
        torch.testing.assert_close(actual.cpu().double(), expected, atol=atol, rtol=rtol)

    check(pool.scores[row, :, :length], scores[0, :, :length])
    check(pool.lse[row], lse)
    check(out[row], dense, 1e-4, 0.004)
    check(ref.mass[slot], mass)
    # The device subtracts the selected contribution from the rounded BF16 output.
    rounding = out[row].cpu().double() - dense
    check(ref.background[slot], bg + rounding)
    check(decoded[:, row], gold + rounding, 2e-5, 0.004)


@pytest.mark.gpu
@pytest.mark.parametrize("n,hkv", [(16, 16), (64, 16), (16, 4), (64, 4), (48, 4)])
@pytest.mark.parametrize("ratio", [0.1, 1.0])
def test_paged_decode(n, hkv, ratio):
    inputs = _inputs(n, hkv, ratio)
    q, kv, table, lengths, pool, ref = inputs
    args = table, lengths, ref, pool.workspace
    pool.scores.fill_(1e9)
    out = op.pass2_capture_attention(q[0], kv[0], *args, ratio=ratio)
    decoded = torch.stack([op.sparse_paged_attention(q[i], kv[i], *args) for i in (1, 2)])
    for row, slot in enumerate([3, 1]):
        _check_row(inputs, row, slot, out, decoded)
    assert (pool.scores[1, :, n - 3 :] == 1e9).all()
    if ratio == 1.0:
        ref.mass.zero_()
        ref.background.fill_(1)
        assert (op.sparse_paged_attention(q[1], kv[1], *args) == 1).all()


@pytest.mark.gpu
def test_radix_threshold_across_tiles():
    width, device = 8201, "cuda"
    lens = torch.tensor([width, 4097, 10, 0], dtype=torch.int32, device=device)
    scores = torch.zeros(4, 3, width, device=device)
    scores[:, 0, ::2] = -0.0
    scores[:, 0, 4096::3] = 1
    scores[:, 1] = -torch.arange(width, device=device).float().remainder(7)
    scores[:, 2] = (torch.arange(width, device=device, dtype=torch.int32) + 0x3F800000).view(
        torch.float32
    )
    valid = torch.arange(width, device=device) < lens[:, None, None]
    scores.masked_fill_(~valid, 1e9)
    k = math.ceil(width * 0.1)
    pos = lens.new_full((4, 3, k), -1)
    counts = lens.new_full((4,), -1)
    slots = torch.arange(4, device=device, dtype=torch.int32)
    op._radix_select[(12,)](
        scores, lens, counts, pos, 3, width, k, 0.1, 4096, 1, slots, 4, num_warps=8
    )
    expected = scores.masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    for row, n in enumerate(lens.tolist()):
        count = math.ceil(n * 0.1)
        assert counts[row] == count
        assert torch.equal(
            pos[row, :, :count].sort().values, expected[row, :, :count].sort().values
        )
    assert (pos[-1] == -1).all()


@pytest.mark.gpu
def test_invalid_selected_positions_and_pages():
    q, kv, table, lengths, pool, ref = _inputs(16, 4, 1.0)
    table[0, 1], table[1, 0] = 999, -1
    args = table, lengths, ref, pool.workspace
    op.pass2_capture_attention(q[0], kv[0], *args, ratio=1.0)
    assert torch.isneginf(pool.lse[1]).all() and not ref.mass[1].any()
    assert not ref.background[1].any()
    ref.positions[[3, 1], :, :5] = lengths.new_tensor([0, -1, 16, 39, 2**31 - 1])
    ref.counts[[3, 1]] = 5
    ref.mass[[3, 1]], ref.background[[3, 1]] = 1, 0
    y = op.sparse_paged_attention(q[1], kv[1], *args)
    assert torch.equal(y[0], kv[1, 7, :, 0, 128:].repeat_interleave(4, dim=0))
    assert not y[1].any()


@pytest.mark.gpu
def test_graph_replay_dynamic_lengths_and_token_slots():
    inputs = _inputs(64, 4, 0.1)
    q, kv, table, lengths, pool, ref = inputs
    assert pool.splits == pool.workspace.splits == 32
    args = table, lengths, ref, pool.workspace

    def capture():
        return op.pass2_capture_attention(q[0], kv[0], *args, ratio=0.1)

    def consume():
        return torch.stack([op.sparse_paged_attention(q[i], kv[i], *args) for i in (1, 2)])

    def reverse_rows():
        q[1:].copy_(q[1:].flip(1))
        table.copy_(table.flip(0))
        lengths.copy_(lengths.flip(0))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pool.stage_slots([], 2)
        capture()
        consume()
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=stream):
            out = capture()
        with torch.cuda.graph(g2, stream=stream):
            decoded = consume()
        for slots, lens in (([2, 0], [135, 65]), ([1], [17, 99]), ([3, 1], [57, 127])):
            q.neg_()
            kv.neg_()
            table.copy_(table.flip(0))
            lengths.copy_(lengths.new_tensor(lens))
            pool.scores.fill_(1e9)
            old = [x.clone() for x in ref[1:]]
            pool.stage_slots(slots, 2)
            g1.replay()
            other = sorted(set(range(5)) - set(slots))
            for buf, prev in zip(ref[1:], old, strict=True):
                assert torch.equal(buf[other], prev[other])
            assert not pool.selected_count[:, 0].any() and not pool.selected_count[:, 2].any()
            assert (pool.scores[0, :, lens[0] :] == 1e9).all()
            # Replay later passes in reversed physical order, preserving token identity.
            pool.stage_slots(slots[::-1], 2)
            if len(slots) == 2:
                reverse_rows()
            g2.replay()
            if len(slots) == 2:
                reverse_rows()
            live = decoded[:, : len(slots)].flip(1)
            for row, slot in enumerate(slots):
                _check_row(inputs, row, slot, out, live)
            assert not out[len(slots) :].any() and not decoded[:, len(slots) :].any()
        lengths.zero_()
        g1.replay()
        g2.replay()
        assert not ref.counts[slots].any() and not out.any() and not decoded.any()
    torch.cuda.current_stream().wait_stream(stream)
