"""Reserve encoder outputs for the Prelude spans that consume them."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from vllm.exceptions import VLLMValidationError
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

from vllm_rlt.core.loop_types import LoopOp

if TYPE_CHECKING:
    from vllm_rlt.core.request import LoopRequest
    from vllm_rlt.core.state import ScheduledSpans, _RequestState


class LoopEncoder:
    def __init__(self, cache_size: int, compute_budget: int):
        self.cache = EncoderCacheManager(cache_size)
        self.compute_budget = compute_budget

    @staticmethod
    def inputs_in_window(request: "LoopRequest", start: int, end: int) -> Iterator[tuple[int, int]]:
        """Return feature indices and their first embedding positions in this window."""
        if end <= start:
            return
        features = request.mm_features
        lo, hi = get_mm_features_in_window(features, start=start, end=end)
        for index in range(lo, hi):
            position = features[index].mm_position
            local_start = max(0, start - position.offset)
            local_end = min(end - position.offset, position.length)
            first, last = position.get_embeds_indices_in_range(local_start, local_end)
            if first == last:
                continue
            if (counts := position.embeds_cumsum) is not None:
                local_start = bisect_right(counts, first, local_start, local_end)
            yield index, position.offset + local_start

    def validate(self, request: "LoopRequest", alignment: int) -> None:
        budget = min(self.cache.cache_size, self.compute_budget)
        features = request.mm_features
        # Aligned GDN prefill may have to start several items in the same
        # chunk. If the final block has a one-token tail it joins its predecessor.
        tail = request.num_tokens - 1
        merge_tail = alignment > 1 and tail > 0 and tail % alignment == 0
        for _, offset in self.inputs_in_window(request, 0, request.num_tokens):
            start = offset // alignment * alignment
            if merge_tail and start == tail:
                start -= alignment
            end = start + alignment
            if merge_tail and end == tail:
                end += 1
            items = {
                features[index].identifier: features[index].mm_position.get_num_embeds()
                for index, _ in self.inputs_in_window(request, start, end)
            }
            if sum(items.values()) > budget:
                raise VLLMValidationError("Media inputs exceed the prefill chunk's encoder budget")

    def plan(
        self, request: "LoopRequest", start: int, end: int, states: Iterable["_RequestState"]
    ) -> tuple[int, tuple[int, ...]]:
        """Check capacity without reserving until the batch is finalized."""
        slots = self.cache.num_freeable_slots
        compute = self.compute_budget
        planned = set()

        def account(req, index):
            nonlocal slots, compute
            feature = req.mm_features[index]
            key = feature.identifier
            if key in planned:
                return True
            count = req.get_num_encoder_embeds(index)
            new = key not in self.cache.cached
            needs_slots = not self.cache.cached.get(key)
            if (new and count > compute) or (needs_slots and count > slots):
                return False
            slots -= count if needs_slots else 0
            compute -= count if new else 0
            planned.add(key)
            return True

        for state in states:
            for span in state.spans.values():
                if span.next_op is LoopOp.PRELUDE:
                    for index in span.encoder_inputs:
                        if not account(state.request, index):
                            raise RuntimeError("Encoder batch exceeds its reserved capacity")

        inputs: list[int] = []
        for index, first_embed in self.inputs_in_window(request, start, end):
            if not account(request, index):
                return first_embed, tuple(inputs)
            inputs.append(index)
        return end, tuple(inputs)

    def commit(self, spans: "ScheduledSpans") -> dict[str, list[int]]:
        """Pin all hits before evicting any unreferenced entries for new items."""
        misses = []
        for state, span in spans:
            for index in state.spans[span.token_start].encoder_inputs:
                if not self.cache.check_and_update_cache(state.request, index):
                    misses.append((state.request, index))
        scheduled: dict[str, list[int]] = {}
        for request, index in misses:
            if self.cache.check_and_update_cache(request, index):
                continue
            if not self.cache.can_allocate(request, index, self.compute_budget, 0):
                raise RuntimeError("Encoder inputs changed after batch planning")
            self.cache.allocate(request, index)
            scheduled.setdefault(request.request_id, []).append(index)
        return scheduled
