"""ARLoop's per-row KV routing for the Ascend MRv2 attention backend."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any

import torch


def route_indices(
    depths: torch.Tensor,
    block_tables: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_blocks: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate a row's read pages and write slot into the same pass's region."""
    pages = depths * num_blocks
    table = block_tables[: depths.shape[0]]
    slots = slot_mapping[: depths.shape[0]]
    # Do not turn an invalid pass-local index into a valid neighbouring page.
    table = table.masked_fill(table >= num_blocks, -1)
    slots = slots.masked_fill(slots >= num_blocks * block_size, -1)
    return (
        torch.where(table < 0, table, table + pages[:, None].to(table.dtype)),
        torch.where(slots < 0, slots, slots + (pages * block_size).to(slots.dtype)),
    )


class _RoutedMetadata(dict[str, Any]):
    """The graph owns these already-routed inputs across warmup and capture."""


def _bind_pages(passes: tuple[Any, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    # MRv2 binds separate (K, V) tensors per pass. Give each physical layer
    # one K and one V allocation. Keep the original Tensor objects alive so
    # the runner, ordinary attention and cache clearing all see the same pages.
    # Do this only at cache initialization, one physical layer at a time.
    keys, values = zip(*(layer.kv_cache for layer in passes), strict=True)
    # Match the allocator's mutability contract. Inference tensors require
    # inference mode for set_(), while ordinary caches must stay writable.
    with torch.inference_mode(keys[0].is_inference()):
        key = torch.cat(keys)
        value = torch.cat(values)
        blocks = keys[0].shape[0]
        for depth, layer in enumerate(passes):
            keys[depth].set_(key.narrow(0, depth * blocks, blocks))
            values[depth].set_(value.narrow(0, depth * blocks, blocks))
            layer.impl.key_cache, layer.impl.value_cache = layer.kv_cache
    return key, value


class AscendPackedKV:
    """Bind a uniform full-attention group and use one Ascend call per layer."""

    def __init__(self, model: Any) -> None:
        self._passes = tuple(tuple(block.attn.pass_attns) for block in model.transformer["h"])
        self._names = frozenset(layer.layer_name for group in self._passes for layer in group)
        self._layers: list[tuple[Any, Any, tuple[torch.Tensor, torch.Tensor]]] = []
        self.num_blocks = self.block_size = 0

    def _compatible(self, config: Any) -> bool:
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

        groups = config.kv_cache_groups
        if (
            not self._passes
            or len(groups) != 1
            or self._names != frozenset(groups[0].layer_names)
            or len(self._names) != 3 * len(self._passes)
        ):
            return False
        seen: set[int] = set()
        reference = None
        for passes in self._passes:
            if len(passes) != 3:
                return False
            for layer in passes:
                impl, cache = layer.impl, layer.kv_cache
                if (
                    type(impl) is not AscendAttentionBackendImpl
                    or impl.sliding_window is not None
                    or impl.kv_sharing_target_layer_name is not None
                    or getattr(layer, "query_quant", None) is not None
                    or not isinstance(cache, (tuple, list))
                    or len(cache) != 2
                ):
                    return False
                for tensor in cache:
                    if (
                        not isinstance(tensor, torch.Tensor)
                        or tensor.ndim != 4
                        or not tensor.numel()
                        or tensor.device.type != "npu"
                        or tensor.dtype not in (torch.bfloat16, torch.float16)
                        or tensor.data_ptr() in seen
                    ):
                        return False
                    seen.add(tensor.data_ptr())
                    shape = (tensor.shape, tensor.dtype, tensor.device, impl.use_bnsd_kv_cache)
                    if reference is None:
                        reference = shape
                    if shape != reference or (
                        tensor.shape[1 if impl.use_bnsd_kv_cache else 2] != impl.num_kv_heads
                        or tensor.shape[-1] != impl.head_size
                    ):
                        return False
        return True

    def bind(self, config: Any) -> None:
        from vllm.logger import init_logger

        self._layers.clear()
        if not self._compatible(config):
            init_logger("vllm.rlt.arloop").warning(
                "ARLoop packed decode unavailable for this Ascend attention/KV layout"
            )
            return
        first = self._passes[0][0]
        shape = first.kv_cache[0].shape
        self.num_blocks = shape[0]
        self.block_size = shape[2 if first.impl.use_bnsd_kv_cache else 1]
        if 3 * self.num_blocks * self.block_size >= 2**31:
            return
        for passes in self._passes:
            cache = _bind_pages(passes)
            # The ordinary backend memoizes its own pass's K/V on first use.
            # Keep a separate implementation for the whole-page packed view.
            impl = copy(passes[0].impl)
            impl.key_cache, impl.value_cache = cache
            self._layers.append((passes[0], impl, cache))

    def ready(self, attn_groups: Any = None) -> bool:
        if not self._layers or not attn_groups:
            return False
        if len(attn_groups) != 1 or len(attn_groups[0]) != 1:
            return False
        group = attn_groups[0][0]
        if (
            getattr(getattr(group, "backend", None), "__name__", None) != "AscendAttentionBackend"
            or frozenset(getattr(group, "layer_names", ())) != self._names
        ):
            return False
        return True

    def routed(
        self,
        metadata: dict[str, Any],
        depths: torch.Tensor,
        *,
        buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> _RoutedMetadata:
        # One homogeneous group shares metadata. Preserve the live host lengths,
        # query offsets and sequence order, without mutating the ordinary path.
        meta = copy(metadata[self._layers[0][0].layer_name])
        table, slots = route_indices(
            depths, meta.block_tables, meta.slot_mapping, self.num_blocks, self.block_size
        )
        if buffers is not None:
            table = buffers[0].copy_(table)
            slots = buffers[1].copy_(slots)
        meta.block_tables, meta.slot_mapping = table, slots
        return _RoutedMetadata((layer.layer_name, meta) for layer, _, _ in self._layers)

    def route(self, depths: torch.Tensor) -> Callable[..., torch.Tensor]:
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, _RoutedMetadata):
            if not isinstance(metadata, dict):
                raise ValueError("ARLoop packed decode requires one attention group")
            metadata = self.routed(metadata, depths)
        meta = metadata[self._layers[0][0].layer_name]

        def attend(
            index: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
            layer, impl, cache = self._layers[index]
            q = query.view(-1, impl.num_heads, impl.head_size)
            k = key.view(-1, impl.num_kv_heads, impl.head_size)
            v = value.view(-1, impl.num_kv_heads, impl.head_size)
            output = impl.forward(layer, q, k, v, cache, meta, output=torch.empty_like(q))
            return output.view_as(query)

        return attend
