"""Huginn's starting latent as a pure function of ``(seed, absolute position)``.

Raven draws a truncated normal (+-3 standard deviations) for the whole tensor of each
forward call, so its values depend on the batch and chunk layout. Here each element
comes from a SplitMix64 hash of the seed, position and dimension, mapped through the
truncated normal's inverse CDF. The distribution is Raven's; its random sequence is
not reproduced. This module imports torch only.
"""

import hashlib
import math

import torch


def _int64(value: int) -> int:
    """The signed int64 with the same 64 bits as ``value``."""
    return value - (1 << 64) if value >= 1 << 63 else value


_GOLDEN = _int64(0x9E3779B97F4A7C15)
_MIX_1 = _int64(0xBF58476D1CE4E5B9)
_MIX_2 = _int64(0x94D049BB133111EB)
_LOWER = 0.5 * math.erfc(3.0 / math.sqrt(2.0))  # Phi(-3)
_ROWS_PER_CHUNK = 256  # bounds the int64 and float64 temporaries


def latent_seed(request_id: str, user_seed: int | None) -> int:
    """Return a signed 64-bit value from the client's seed, else from the request ID.

    It needs no stored state, so a preempted and replayed request gets it again.
    """
    material = f"seed:{user_seed}" if user_seed is not None else f"request:{request_id}"
    digest = hashlib.blake2b(material.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def _shift(value: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift on int64."""
    return (value >> bits) & ((1 << (64 - bits)) - 1)


def _splitmix64(value: torch.Tensor) -> torch.Tensor:
    value = value + _GOLDEN
    value = (value ^ _shift(value, 30)) * _MIX_1
    value = (value ^ _shift(value, 27)) * _MIX_2
    return value ^ _shift(value, 31)


def initial_latent(
    seeds: torch.Tensor, positions: torch.Tensor, width: int, *, dtype: torch.dtype
) -> torch.Tensor:
    """Return ``[rows, width]``: truncated normal (+-3 std) times ``sqrt(width)``.

    ``seeds`` is int64 and ``positions`` holds absolute token positions, both ``[rows]``
    on the same device. A row depends on its own seed and position only.
    """
    std = math.sqrt(2.0 / (5.0 * width))
    dims = torch.arange(width, dtype=torch.int64, device=positions.device)
    rows = []
    for seed_part, position_part in zip(
        seeds.split(_ROWS_PER_CHUNK),
        positions.to(torch.int64).split(_ROWS_PER_CHUNK),
        strict=True,
    ):
        key = _splitmix64(_splitmix64(seed_part) + position_part)
        bits = _shift(_splitmix64(key[:, None] + dims[None, :] * _GOLDEN), 40)
        uniform = (bits.to(torch.float64) + 0.5) / float(1 << 24)
        probability = _LOWER + uniform * (1.0 - 2.0 * _LOWER)
        normal = math.sqrt(2.0) * torch.erfinv(2.0 * probability - 1.0)
        rows.append((normal * std).clamp(-3.0 * std, 3.0 * std).to(dtype))
    # Raven rounds to the model dtype before applying the embedding scale.
    return torch.cat(rows) * math.sqrt(width)
