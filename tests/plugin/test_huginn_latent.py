"""The starting latent and its per-request seed, on CPU."""

import math
import statistics

import pytest
import torch

from vllm_rlt.core.latent_seed import latent_seed
from vllm_rlt.models.huginn_latent import initial_latent

WIDTH = 5280
TRUNCATED_STD = 0.986578  # of a standard normal truncated to +-3


def _latent(seed, positions, width=WIDTH, dtype=torch.float32):
    positions = torch.as_tensor(positions, dtype=torch.int64)
    return initial_latent(torch.full_like(positions, seed), positions, width, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_latent_does_not_depend_on_chunk_batch_or_order(dtype):
    full = _latent(11, range(5), dtype=dtype)

    chunks = [_latent(11, range(3), dtype=dtype), _latent(11, range(3, 5), dtype=dtype)]
    assert torch.equal(torch.cat(chunks), full)
    # Another request's rows come first and this request's rows are reversed.
    seeds = torch.tensor([-5] * 4 + [11] * 5)
    positions = torch.tensor([7, 8, 9, 10, 4, 3, 2, 1, 0])
    batched = initial_latent(seeds, positions, WIDTH, dtype=dtype)
    assert torch.equal(batched[4:], full.flip(0))
    assert full.dtype == dtype


def test_latent_does_not_depend_on_the_internal_chunk_boundary():
    seeds = torch.arange(3).repeat_interleave(300) * 17 - 1
    positions = torch.arange(300, dtype=torch.int32).repeat(3)
    batched = initial_latent(seeds, positions, 64, dtype=torch.float32)

    order = torch.randperm(900, generator=torch.Generator().manual_seed(0))
    shuffled = initial_latent(seeds[order], positions[order], 64, dtype=torch.float32)
    assert torch.equal(shuffled, batched[order])
    for row in (0, 255, 256, 511, 899):
        alone = initial_latent(
            seeds[row : row + 1], positions[row : row + 1], 64, dtype=torch.float32
        )
        assert torch.equal(alone[0], batched[row])


def test_latent_differs_between_seeds_and_positions():
    base = _latent(11, [0])

    assert not torch.equal(_latent(12, [0]), base)
    assert not torch.equal(_latent(11, [1]), base)
    assert (_latent(12, [0]) != base).float().mean() > 0.99


def test_latent_matches_a_big_integer_copy_of_the_hash():
    """Unsigned Python arithmetic and the standard library's inverse CDF."""
    mask = (1 << 64) - 1
    golden = 0x9E3779B97F4A7C15

    def splitmix64(value):
        value = (value + golden) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    normal = statistics.NormalDist()
    lower = normal.cdf(-3.0)
    std = math.sqrt(2.0 / (5.0 * WIDTH))
    for seed, position in ((0, 0), (11, 4095), (-1, 3), (-(1 << 63), 7), ((1 << 63) - 1, 1)):
        actual = _latent(seed, [position], dtype=torch.float64)[0]
        key = splitmix64((splitmix64(seed & mask) + position) & mask)
        for dim in (0, 1, 95, 2640, WIDTH - 1):
            uniform = ((splitmix64((key + dim * golden) & mask) >> 40) + 0.5) / 2**24
            value = normal.inv_cdf(lower + uniform * (1.0 - 2.0 * lower))
            expected = value * std * math.sqrt(WIDTH)
            assert actual[dim].item() == pytest.approx(expected, rel=0, abs=1e-9)


def test_latent_has_the_truncated_normal_distribution():
    """About 1e6 draws from fixed seeds, so the outcome does not vary between runs."""
    scale = math.sqrt(2.0 / 5.0)  # std times sqrt(width), for every width
    values = _latent(2026, range(200), dtype=torch.float64).flatten()
    count = values.numel()
    assert count >= 1_000_000

    assert abs(values.mean().item()) < 0.01 * scale
    assert values.std().item() == pytest.approx(scale * TRUNCATED_STD, rel=0.01)
    assert values.abs().max().item() <= 3 * scale * (1 + 1e-12)
    assert values.abs().max().item() > 2.99 * scale  # truncated at 3, not earlier

    # Kolmogorov-Smirnov against the truncated normal; 1.95 is the 0.001 level.
    ordered = values.sort().values / scale
    lower = 0.5 * math.erfc(3.0 / math.sqrt(2.0))
    cdf = (0.5 * torch.erfc(-ordered / math.sqrt(2.0)) - lower) / (1.0 - 2.0 * lower)
    steps = torch.arange(count + 1, dtype=torch.float64) / count
    distance = max((steps[1:] - cdf).max().item(), (cdf - steps[:-1]).max().item())
    print(
        f"DISTRIBUTION draws={count} mean={values.mean().item():.3e} "
        f"std={values.std().item():.6f} expected_std={scale * TRUNCATED_STD:.6f} "
        f"max_abs={values.abs().max().item():.6f} bound={3 * scale:.6f} "
        f"ks={distance:.3e} ks_limit={1.95 / math.sqrt(count):.3e}"
    )
    assert distance < 1.95 / math.sqrt(count)


def test_latent_is_uncorrelated_across_positions_dimensions_and_seeds():
    values = _latent(5, range(200), dtype=torch.float64)
    other_seed = _latent(6, range(200), dtype=torch.float64)

    def correlation(left, right):
        left, right = left.flatten() - left.mean(), right.flatten() - right.mean()
        return (left.dot(right) / (left.norm() * right.norm())).item()

    limit = 5 / math.sqrt(199 * WIDTH)
    assert abs(correlation(values[:-1], values[1:])) < limit
    assert abs(correlation(values[:, :-1], values[:, 1:])) < limit
    assert abs(correlation(values, other_seed)) < limit


def test_latent_seed_comes_from_the_client_seed_or_the_request_id():
    assert latent_seed("a", 7) == latent_seed("b", 7)
    assert latent_seed("a", 7) != latent_seed("a", 8)
    assert latent_seed("a", None) == latent_seed("a", None)
    assert latent_seed("a", None) != latent_seed("b", None)
    assert latent_seed("7", None) != latent_seed("7", 7)  # separate domains
    for seed in (latent_seed("a", None), latent_seed("a", 0), latent_seed("a", 1 << 70)):
        assert -(1 << 63) <= seed < 1 << 63


def test_request_carries_the_seed():
    pytest.importorskip("vllm")
    from tests.plugin._huginn_helpers import huginn_request

    assert huginn_request("a", seed=7).latent_seed == latent_seed("a", 7)
    assert huginn_request("a").latent_seed == latent_seed("a", None)
