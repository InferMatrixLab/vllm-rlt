"""Derive the 64-bit latent seed carried by a request."""

import hashlib


def latent_seed(request_id: str, user_seed: int | None) -> int:
    """Return a signed 64-bit value from the client's seed, else from the request ID.

    It needs no stored state, so a preempted and replayed request keeps it.
    """
    material = f"seed:{user_seed}" if user_seed is not None else f"request:{request_id}"
    digest = hashlib.blake2b(material.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)
