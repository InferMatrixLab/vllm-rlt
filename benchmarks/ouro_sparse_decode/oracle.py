"""One physical layer, one request/query/head at a time. Positions are logical."""

from dataclasses import dataclass
from math import exp, fsum, sqrt


@dataclass(frozen=True)
class Reference:
    keys: tuple
    mass: float
    output: tuple
    contribution: tuple


def probabilities(q, kv, positions):
    scores = [fsum(a * b for a, b in zip(q, kv[p][0])) / sqrt(len(q)) for p in positions]
    peak = max(scores)
    weights = [exp(s - peak) for s in scores]
    total = fsum(weights)
    return [w / total for w in weights]


def weighted(kv, positions, weights):
    return tuple(
        fsum(w * kv[p][1][j] for p, w in zip(positions, weights))
        for j in range(len(kv[positions[0]][1]))
    )


def legal(kv, query_pos):
    # Padding entries have no KV. A past position may be absent entirely.
    positions = sorted(p for p, entry in kv.items() if entry is not None and p <= query_pos)
    if not positions:
        raise ValueError("query has no legal keys")
    return positions


def dense(q, kv, pos):
    keys = legal(kv, pos)
    return weighted(kv, keys, probabilities(q, kv, keys))


def capture(q, kv, pos, budget, recorded=None):
    keys = legal(kv, pos)
    if budget < 1:
        raise ValueError("positive key budget required")
    probs = probabilities(q, kv, keys)
    by_pos = dict(zip(keys, probs))
    count = min(budget, len(keys))
    if recorded is None:
        selected = tuple(sorted(keys, key=lambda p: (-by_pos[p], p))[:count])
    else:
        selected = tuple(recorded)
        if (
            len(selected) != count
            or len(set(selected)) != count
            or any(type(p) is not int or p not in by_pos for p in selected)
        ):
            raise ValueError("invalid recorded keys")
    weights = [by_pos[p] for p in selected]
    return Reference(
        selected, fsum(weights), weighted(kv, keys, probs), weighted(kv, selected, weights)
    )


def correct(q, kv, ref):
    local = weighted(kv, ref.keys, probabilities(q, kv, ref.keys))
    return tuple(o - c + ref.mass * v for o, c, v in zip(ref.output, ref.contribution, local))
