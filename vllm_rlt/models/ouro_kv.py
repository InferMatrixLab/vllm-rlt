"""Packed Ouro attention and BF16 staging for synchronous loop execution."""

from dataclasses import dataclass, replace
from math import prod

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_rlt.core.loop_types import LoopSpan
from vllm_rlt.ops.ouro_paged_kv import (
    BF16_PAGE_BYTES,
    DIM,
    HEADS,
    PACKED_PAGE_BYTES,
    PASSES,
    TILE,
    paged_decode,
    read_pages,
    write_pages,
    write_prefill_pages,
)
from vllm_rlt.worker.loop_execution import loop_execution


def validate_packed_kv(config, options) -> None:
    from vllm import envs
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_rlt.core.scheduler import LoopScheduler

    text = config.model_config.hf_text_config
    cache = config.cache_config
    parallel = config.parallel_config
    checks = (
        (
            getattr(text, "total_ut_steps", None) != PASSES
            or getattr(text, "num_key_value_heads", None) != HEADS
            or getattr(text, "num_attention_heads", None) != HEADS
            or getattr(text, "head_dim", None) != DIM
            or getattr(text, "sliding_window", None) is not None,
            "four rounds with 16 query/KV heads, head dim 128 and full attention",
        ),
        (config.scheduler_config.async_scheduling, "synchronous scheduling"),
        (
            config.speculative_config is not None or options.self_speculation,
            "speculative decoding disabled",
        ),
        (cache.enable_prefix_caching, "prefix caching disabled"),
        # Chunk boundaries decide which history is quantized.
        (envs.VLLM_BATCH_INVARIANT, "batch-invariant mode disabled"),
        (config.model_config.enable_sleep_mode, "sleep mode disabled (unset enable_sleep_mode)"),
        (cache.kv_offloading_size is not None, "KV offloading disabled"),
        (
            config.lora_config is not None or config.quant_config is not None,
            "LoRA and weight quantization disabled",
        ),
        (
            not config.model_config.enforce_eager,
            "eager execution with CUDA graphs disabled",
        ),
        (
            config.kv_transfer_config is not None
            or parallel.world_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.use_ubatching,
            "one device without KV transfer, context parallelism or microbatching",
        ),
        (
            config.device_config.device_type != "cuda",
            "an NVIDIA CUDA device",
        ),
        (
            config.attention_config.backend not in (None, AttentionBackendEnum.TRITON_ATTN),
            "the TRITON_ATTN backend",
        ),
        (cache.block_size != TILE, "64-token KV pages"),
        (
            getattr(config.model_config, "original_max_model_len", None) == -1,
            "a fixed context length, since workspace is reserved before vLLM fits an automatic one",
        ),
        (
            cache.num_gpu_blocks_override is not None,
            "num_gpu_blocks_override to be unset, since the block count must fit after "
            "reserving BF16 tails and decode workspace",
        ),
        (
            config.model_config.dtype != torch.bfloat16
            or cache.cache_dtype not in ("auto", "bfloat16"),
            "BF16 model activations and the default or BF16 cache dtype",
        ),
        (
            cache.enable_extensible_kv_cache or cache.kv_sharing_fast_prefill,
            "extensible KV cache and fast KV-sharing prefill disabled",
        ),
        (
            parallel.worker_cls != "vllm_rlt.worker.gpu_worker.LoopWorker",
            "worker_cls=vllm_rlt.worker.gpu_worker.LoopWorker",
        ),
        (
            config.scheduler_config.scheduler_cls
            not in (LoopScheduler, "vllm_rlt.core.scheduler.LoopScheduler"),
            "scheduler_cls=vllm_rlt.core.scheduler.LoopScheduler",
        ),
    )
    for invalid, requirement in checks:
        if invalid:
            raise ValueError(f"Ouro packed KV requires {requirement}")
    if not current_platform.is_cuda() or not current_platform.has_device_capability(
        80, torch.cuda.current_device()
    ):
        raise ValueError("Ouro packed KV requires an NVIDIA CUDA device with SM80 or newer")


def decode_workspace_shape(max_model_len: int, slots: int) -> tuple[int, int, int, int]:
    return slots, HEADS, (max_model_len + TILE - 1) // TILE, DIM + 2


def prefill_workspace_shape(max_model_len: int) -> tuple[int, int, int, int]:
    return 2, HEADS, max_model_len, DIM


def available_packed_kv_bytes(available: int, layers: int, slots: int, max_model_len: int) -> int:
    reserved = layers * slots * BF16_PAGE_BYTES
    reserved += prod(decode_workspace_shape(max_model_len, slots)) * 4
    reserved += prod(prefill_workspace_shape(max_model_len)) * 2
    if available < reserved + 2 * layers * PACKED_PAGE_BYTES:
        raise ValueError(
            f"Ouro packed KV budget of {available} bytes cannot hold {reserved} bytes "
            "of workspace plus the null page and one usable page"
        )
    return available - reserved


class PackedOuroBackend(TritonAttentionBackend):
    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.block_size != TILE:
            raise ValueError("Ouro packed KV requires 64-token KV pages")
        return replace(
            spec, dtype=torch.uint8, num_head_slots=1, state_content_bytes=PACKED_PAGE_BYTES // TILE
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [TILE]


@dataclass(slots=True)
class RequestTail:
    slot: int
    generation: int
    written_ends: list[int]


@dataclass(slots=True)
class PackedAttentionBatch:
    depth: int
    workspace: "PackedOuroKV"
    # Block-table row, tail slot, and Q/K/V slice for each span.
    prefill: list[tuple[int, int, slice, LoopSpan]]
    # Table rows, block-table columns, and tail slots of the pages to seal.
    seal_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    decode_slots: torch.Tensor | None = None
    decode_positions: torch.Tensor | None = None
    max_splits: int = 0
    token_rows: torch.Tensor | None = None
    table_rows: torch.Tensor | None = None


def is_single_token_decode(span: LoopSpan) -> bool:
    return not span.prefill and span.token_count == 1


class PackedOuroKV:
    def __init__(self, layers: int, slots: int, max_model_len: int, device: torch.device):
        self.device = device
        self.tails = torch.empty(
            (layers, slots, 2, HEADS, PASSES, TILE, DIM), dtype=torch.bfloat16, device=device
        )
        self.partial = torch.empty(
            decode_workspace_shape(max_model_len, slots), dtype=torch.float32, device=device
        )
        self.prefill_kv = torch.empty(
            prefill_workspace_shape(max_model_len), dtype=torch.bfloat16, device=device
        )
        self.free_slots = list(reversed(range(slots)))
        self.request_tails: dict[str, RequestTail] = {}

    def release(self, request_id: str, generation: int) -> None:
        tail = self.request_tails.get(request_id)
        if tail is not None and tail.generation == generation:
            del self.request_tails[request_id]
            self.free_slots.append(tail.slot)

    def prepare(self, spans: tuple[LoopSpan, ...]) -> PackedAttentionBatch:
        depth = spans[0].depth
        batch = PackedAttentionBatch(depth, self, [])
        decode_slots, positions, token_rows, table_rows = [], [], [], []
        seal_rows, seal_cols, seal_slots = [], [], []
        token = 0
        for row, span in enumerate(spans):
            tail = self.request_tails.get(span.request_id)
            generation = span.kv_generation
            if not generation or span.depth != depth:
                raise RuntimeError("Invalid Ouro packed KV span")
            if tail is None and span.token_start == 0 and depth == 0:
                tail = RequestTail(self.free_slots.pop(), generation, [0] * PASSES)
                self.request_tails[span.request_id] = tail
            if tail is None or tail.generation != generation:
                raise RuntimeError(f"Ouro packed KV generation mismatch for {span.request_id}")
            start, end = span.token_start, span.token_end
            block = start // TILE
            if (
                tail.written_ends[depth] != start
                or tail.written_ends[-1] // TILE != block
                or (depth > 0 and tail.written_ends[depth - 1] < end)
            ):
                raise RuntimeError(f"Invalid Ouro packed KV span {span}")
            tail.written_ends[depth] = end
            end_token = token + span.token_count
            if is_single_token_decode(span):
                decode_slots.append(tail.slot)
                positions.append(start)
                token_rows.append(token)
                table_rows.append(row)
            else:
                batch.prefill.append((row, tail.slot, slice(token, end_token), span))
            if depth == PASSES - 1 and end == (block + 1) * TILE:
                seal_rows.append(row)
                seal_cols.append(block)
                seal_slots.append(tail.slot)
            token = end_token
        if positions:
            count = len(positions)
            metadata = async_tensor_h2d(
                decode_slots + positions, dtype=torch.int32, device=self.device
            )
            batch.decode_slots, batch.decode_positions = metadata[:count], metadata[count:]
            batch.max_splits = max(positions) // TILE + 1
            if batch.prefill:
                rows = async_tensor_h2d(
                    token_rows + table_rows, dtype=torch.long, device=self.device
                )
                batch.token_rows, batch.table_rows = rows[:count], rows[count:]
        if seal_rows:
            seals = async_tensor_h2d(
                seal_rows + seal_cols + seal_slots, dtype=torch.int32, device=self.device
            )
            seal_row_ids, seal_block_cols, seal_slot_ids = seals.chunk(3)
            batch.seal_indices = seal_row_ids, seal_block_cols, seal_slot_ids
        return batch


def dense_attention(query, key, value, *, mask=None, causal=False):
    result = F.scaled_dot_product_attention(
        query.reshape(-1, HEADS, DIM).transpose(0, 1)[None],
        key[None],
        value[None],
        attn_mask=mask,
        is_causal=causal,
    )
    return result[0].transpose(0, 1).reshape_as(query)


class PackedOuroAttention(Attention):
    def __init__(self, owner: Attention, cache_config, layer_index: int):
        super().__init__(
            owner.num_heads,
            owner.head_size,
            owner.impl.scale,
            num_kv_heads=owner.num_kv_heads,
            cache_config=cache_config,
            attn_backend=PackedOuroBackend,
            prefix=owner.layer_name,
        )
        self.layer_index = layer_index
        # The calibration set favored direct INT4 on these layer/depth pairs.
        self.direct_mask = {0: 0b1110, 1: 0b0010, 2: 0b0010, 4: 0b0010}.get(layer_index, 0)
        self.packed_pages: torch.Tensor

    def bind_packed_pages(self) -> None:
        pages = self.kv_cache.view(self.kv_cache.shape[0], PACKED_PAGE_BYTES)
        if pages.dtype != torch.uint8 or pages.stride(1) != 1:
            raise RuntimeError("Unexpected Ouro packed KV page layout")
        self.packed_pages = pages

    def forward(self, query, key, value, output_shape=None, output_dtype=None):
        step = loop_execution.get()
        if step is None:
            return dense_attention(
                query,
                key.reshape(-1, HEADS, DIM).transpose(0, 1),
                value.reshape(-1, HEADS, DIM).transpose(0, 1),
                causal=True,
            )
        batch = step.packed_kv_batch
        assert isinstance(batch, PackedAttentionBatch)
        table = get_forward_context().attn_metadata[self.layer_name].block_table
        tails = batch.workspace.tails[self.layer_index]
        depth = batch.depth
        token_rows = batch.token_rows
        cache = self.packed_pages
        if not batch.prefill:
            output = self._decode(batch, table, tails, query, key, value)
        else:
            outputs = []
            output = torch.empty_like(query) if token_rows is not None else None
            for row, slot, rows, span in batch.prefill:
                result = self._prefill(
                    span,
                    table[row],
                    tails[slot, :, :, depth],
                    batch.workspace.prefill_kv,
                    query[rows],
                    key[rows],
                    value[rows],
                )
                if output is None:
                    outputs.append(result)
                else:
                    output[rows] = result
            if token_rows is not None:
                assert output is not None
                output[token_rows] = self._decode(
                    batch, table, tails, query[token_rows], key[token_rows], value[token_rows]
                )
            else:
                output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        if batch.seal_indices is not None:
            seal_rows, seal_cols, seal_slots = batch.seal_indices
            write_pages(cache, table, seal_rows, seal_cols, tails, seal_slots, self.direct_mask)
        return output

    def _prefill(self, span, table_row, tail, workspace, query, key, value):
        start, end = span.token_start, span.token_end
        block, offset = divmod(start, TILE)
        depth = span.depth
        key = key.reshape(-1, HEADS, DIM).transpose(0, 1)
        value = value.reshape(-1, HEADS, DIM).transpose(0, 1)
        block_start = start - offset
        if start:
            kv = workspace[:, :, :end]
            if block:
                read_pages(self.packed_pages, table_row, block, depth, self.direct_mask, out=kv)
            if offset:
                kv[:, :, block_start:start].copy_(tail[:, :, :offset])
            kv[0, :, start:].copy_(key)
            kv[1, :, start:].copy_(value)
            key, value = kv.unbind(0)
        mask = causal_lower_right(span.token_count, end) if start and span.token_count > 1 else None
        result = dense_attention(query, key, value, mask=mask, causal=start == 0)

        if end <= block_start + TILE:
            tail[0, :, offset : end - block_start].copy_(key[:, start:])
            tail[1, :, offset : end - block_start].copy_(value[:, start:])
        else:
            full_end = end // TILE * TILE
            # Keep one tail per request by packing each pass into its final page.
            write_prefill_pages(
                self.packed_pages,
                table_row,
                block,
                (full_end - block_start) // TILE,
                key[:, block_start:],
                value[:, block_start:],
                depth,
                self.direct_mask,
            )
            if full_end < end:
                tail[0, :, : end - full_end].copy_(key[:, full_end:])
                tail[1, :, : end - full_end].copy_(value[:, full_end:])
        return result

    def _decode(self, batch, table, tails, query, key, value):
        return paged_decode(
            query,
            key,
            value,
            self.packed_pages,
            table,
            tails,
            batch.workspace.partial,
            batch.decode_slots,
            batch.decode_positions,
            batch.max_splits,
            batch.depth,
            self.direct_mask,
            table_rows=batch.table_rows,
        )
