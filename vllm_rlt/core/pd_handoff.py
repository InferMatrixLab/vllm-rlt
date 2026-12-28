"""Validate the native pull route against the prompt and hybrid cache layout."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


def layout_key(config: KVCacheConfig, depth: int) -> str:
    """Include the ordered owners and cache specs. P and D can have different capacities."""
    groups = [
        (
            g.block_size,
            g.sliding_window_reach,
            [(n, str(spec)) for n, spec in g.kv_cache_specs.items()],
        )
        for g in config.transfer_groups
    ]
    return hashlib.sha256(json.dumps([config.kv_cache_layout, depth, groups]).encode()).hexdigest()


def handoff_key(tokens: Sequence[int], params: Mapping[str, Any]) -> str:
    """Catch accidental mixing of a valid history and another request's page list."""
    digest = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens))
    identity = (
        params["remote_engine_id"],
        params["remote_request_id"],
        params["remote_registration_generation"],
        params["remote_block_ids"],
        params["rlt_num_blocks"],
    )
    digest.update(json.dumps(identity, separators=(",", ":")).encode())
    return digest.hexdigest()


def compatible_pages(
    groups: Sequence[KVCacheGroup],
    length: int,
    local: Sequence[Sequence[int]],
    remote: Sequence[Sequence[int]],
) -> bool:
    """The native pull aligns group tails. Every live token needs two real pages."""
    if not len(groups) == len(local) == len(remote):
        return False
    for group, dest, source in zip(groups, local, remote, strict=True):
        reach = group.sliding_window_reach
        first = max(0, length - reach) if reach else 0
        needed = (length - 1) // group.block_size - first // group.block_size + 1
        if not needed <= len(dest) <= len(source):
            return False
        if any(b <= 0 for b in dest) or any(b <= 0 for b in source[-len(dest) :]):
            return False
    return True


def valid_source(
    params: Mapping[str, Any], groups: Sequence[KVCacheGroup], count: int, degree: int
) -> bool:
    if (
        params.get("transfer_mode") != "pull"
        or params.get("do_remote_prefill") is not True
        or params.get("do_remote_decode") is not False
        or any(
            type(params.get(k)) is not int or params[k] != expected
            for k, expected in (
                ("tp_size", degree),
                ("pp_size", 1),
                ("dcp_size", 1),
                ("remote_num_tokens", count),
            )
        )
        or any(
            not isinstance(params.get(k), str) or not params[k]
            for k in ("remote_engine_id", "remote_request_id", "remote_host")
        )
        or type(params.get("remote_port")) is not int
        or not 0 < params["remote_port"] <= 65535
        or type(params.get("remote_registration_generation")) is not int
        or params["remote_registration_generation"] < 0
    ):
        return False
    # Producer monotonic timestamps are not comparable with this host's clock.
    # Native NIXL rebases the deadline and checks it before and after each READ.
    for key in ("remote_blocks_expiry_time", "remote_lease_extension"):
        value = params.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            return False
    pages = params.get("remote_block_ids")
    capacity = params.get("rlt_num_blocks")
    if (
        type(capacity) is not int
        or not isinstance(pages, (list, tuple))
        or len(pages) != len(groups)
    ):
        return False
    used: set[int] = set()
    for group, ids in zip(groups, pages, strict=True):
        if (
            not isinstance(ids, (list, tuple))
            or not 0 < len(ids) <= (count - 1) // group.block_size + 1
        ):
            return False
        for block in ids:
            if type(block) is not int or not 0 <= block < capacity or block in used:
                return False
            if block:
                used.add(block)
    return True
