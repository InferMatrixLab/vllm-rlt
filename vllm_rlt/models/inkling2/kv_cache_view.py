"""Address each loop pass through the pages allocated by vLLM."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.worker.kv_cache_view import _PagedView, route_kv_pages

if TYPE_CHECKING:
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.models.inkling2.nvidia.model import Inkling2DecoderLayer


def get_pass_cache_owners(
    layer: Inkling2DecoderLayer, depth: int
) -> tuple[str, torch.Tensor, InklingConvState]:
    name, cache = layer.attn._pass_cache(depth)
    return name, cache, layer.conv_states[depth]


@dataclass(frozen=True)
class _PackedLayerCache:
    attention: object
    attention_view: _PagedView
    attention_names: tuple[str, ...]
    conv_view: _PagedView
    conv_names: tuple[str, ...]

    @classmethod
    def from_layer(cls, layer, num_loops):
        names, caches, owners = zip(
            *(get_pass_cache_owners(layer, depth) for depth in range(num_loops)), strict=True
        )
        attention_view = _PagedView.from_passes(caches)
        conv_view = _PagedView.from_passes(tuple(owner.kv_cache for owner in owners))
        if attention_view is None or conv_view is None:
            return None

        # Bind lightweight module views for the native methods. The ordinary
        # path still sees the original bindings and pass selection.
        attention = copy(layer.attn)
        attention.kv_cache = attention_view.cache
        owner = copy(owners[0])
        owner.kv_cache = conv_view.cache
        attention.conv_states = (owner,)
        return cls(attention, attention_view, names, conv_view, tuple(o.prefix for o in owners))


class PackedInklingCache:
    def __init__(self, model):
        layers = [model.layers[index] for index in model.loop_core]
        self.layers = tuple(
            _PackedLayerCache.from_layer(layer, len(layer.conv_states)) for layer in layers
        )

    @property
    def available(self):
        return all(layer is not None for layer in self.layers)

    def prepare(self, spans, metadata, inputs):
        device = inputs.positions.device
        depths = async_tensor_h2d([span.depth for span in spans], dtype=torch.int32, device=device)
        remapped = {}
        result = []
        for layer in self.layers:
            attention = self._route(
                metadata, layer.attention_names, layer.attention_view, depths, inputs, remapped
            )
            conv = self._route(
                metadata, layer.conv_names, layer.conv_view, depths, inputs, remapped
            )
            result.append(
                (
                    layer.attention,
                    {
                        layer.attention_names[0]: attention,
                        layer.conv_names[0]: conv,
                    },
                )
            )
        return tuple(result)

    @staticmethod
    def _route(metadata, names, view, depths, inputs, remapped):
        entries = tuple(metadata[name] for name in names)
        key = (tuple(map(id, entries)), view.first_pages, view.cache.shape[2])
        cached = remapped.get(key)
        if cached is not None:
            return cached
        if all(entry is entries[0] for entry in entries) and not any(view.first_pages):
            routed = replace(entries[0], slot_mapping=entries[0].slot_mapping[: inputs.num_tokens])
            remapped[key] = routed
            return routed
        routed = route_kv_pages(
            view,
            entries,
            depths,
            inputs.query_start_loc,
            inputs.num_tokens,
            int(inputs.num_scheduled_tokens.max()),
        )
        remapped[key] = routed
        return routed
