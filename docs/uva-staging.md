# Loop worker UVA staging

One physical forward can advance each staging ring once. The worker reserves
`max(2, max_concurrent_batches) × (has_prelude + num_loops + has_coda)` slots
per ring. With two concurrent batches this gives 10 slots for three-loop
Inkling and 8 for four-loop Ouro. A speculative plan can issue more forwards
than one nominal token. Each physical group consumes its own FIFO entry.

## Pool inventory

This inventory covers MRv2 in vLLM `v0.35.0rc0`.
Every ring below has the worker's slot count. MRv2's default has two readers,
`UvaBufferPool` and `StagedWriteTensor`. A backed tensor owns one pool. Each
staged tensor owns four pools, `write_indices`, `write_starts`, `write_cu_lens`
and `write_contents`. For `N` rows the first three each start with `N` int32s.
Contents start with one element of the tensor's dtype. The large destination of
a staged write is allocated once, including when token history lives in UVA.

In the table, `R` is the configured maximum number of requests, `G` the KV
group count and `D` the number of M-RoPE dimensions. Bytes are initial host
tensor payload **per extra slot**, summed over the pools in that row.

| Allocation site | Backed tensors or individual pools | Staged tensors | Rings | Bytes |
| --- | --- | --- | ---: | ---: |
| RequestState in runner init | `prompt_len`, `prefill_len` | `all_token_ids`, `total_len`, `num_computed_tokens` | 14 | `44R + 12` |
| Loop runner init, with prefill/decode pipeline or block speculation | `_loop_position_slots` (int64), `_loop_positions` (int32) | | 2 | `12R` |
| Sampler, sampling states | `temperature`, `top_k`, `top_p`, `min_p`, `seeds` (int64) | | 5 | `24R` |
| Sampler, penalties | `repetition_penalty`, `frequency_penalty`, `presence_penalty` | | 3 | `12R` |
| Sampler, logit bias | `num_allowed_token_ids`, `num_logit_bias`, `min_lens`, `num_stop_token_ids`, `restore_when_all_masked` | `allowed_token_ids`, `logit_bias_token_ids`, `logit_bias` (float32), `stop_token_ids` | 21 | `68R + 16` |
| Sampler, bad words | `num_bad_words` | `bad_word_token_ids`, `bad_word_offsets` | 9 | `28R + 8` |
| Sampler, logprobs | `num_token_ids` | `token_ids` | 5 | `16R + 4` |
| Sampler, trace replay enabled | `trace_len` | `trace_token_ids` | 5 | `16R + 4` |
| Sampler, thinking budget enabled | `thinking_token_budget` | | 1 | `4R` |
| Watermark sampler enabled | `watermarking` (bool) | | 1 | `R` |
| Model state, prompt embeddings enabled | `embeds_ptrs`, `mask_ptrs` (uint64), `embeds_lens` | | 3 | `20R` |
| Model state, M-RoPE enabled | `prefill_delta` | `prefill_positions` (`R × D` rows) | 5 | `4R + 12RD + 4` |
| Optional no-repeat n-gram logits processor | `sizes` | | 1 | `4R` |
| Optional page-count logits processor | | `_params`, `_state` (int64 contents) | 8 | `24R + 16` |
| BlockTables in KV init | `num_blocks` of shape `[G, R]` | One `block_tables[g]` per group | `1 + 4G` | `16GR + 4G` |
| BlockTables fused writer, `G > 1` | `group_ids`, `indices`, `starts`, `cu_lens` (each `GR` int32s), `contents` (one int32) | | 5 | `16GR + 4` |

MRv2 builds the sampler and optional model state in `load_model`. All native
sites above use the default or forward it to child pools. Only the plugin pair
passes the loop capacity explicitly. Runner setup supplies its capacity to the
native setter while either default reader constructs an object. The setter
and readers share a reentrant lock so another runner can load a model or
initialize its KV cache with its own depth. The logits-processor interface
borrows request state. Native adaptive verification uses `max_concurrent_batches`
for its own D2H confidence buffers and retires them with its own copy events.

The pin also uses the default for model-specific pools outside these loop
layouts. Diffusion Gemma and Nemotron dLLM each have four backed tensors
(`_decode_slots`, `_decode_idx`, `_query_lens`, `_num_logits`). DeepSeek V4.1
owns `_replay_start_staging` and can add `_dropped_before` and `_kv_floor`.
Those models use their native runner's depth. The encoder-only runner also
maintains a separate ring of input-completion events.

Wave 1 job 20953 used vLLM `3146a9df4`, `R = 64`, `G = 12` and the
ordinary sampler with the plugin position pair. Its 113 rings total **37,724 bytes per slot**. Increasing
depth from 2 to 10 adds **301,792 bytes**. Rounding each tensor allocation to a
power of two gives 342,752 bytes across the eight extra slots. CUDA host
allocator reservations and page registration depend on the allocator.
Staged writes grow individual slots to a power of two when a payload exceeds
their current size. Long admissions and large sampling lists can therefore
raise the runtime cost above this startup figure.

## Retirement

`_submit_forward` accounts for every real physical group, including a
zero-token submission. Admissions flush request, model and sampler state
once. Block counts rotate even on prepared-input hits. The loop's two
position pools advance independently of admission. Inkling and Ouro do not
use MRv2's multimodal pruning path that can flush M-RoPE state a second time.
Dummy forwards skip the serving updates and native warmup synchronizes its
synthetic steps.

Eligible Inkling PRELUDE and CORE record after the model state enqueues its
input readers. Other steps, including CODA and sampling Ouro CORE, record at
the next submission after sampling and postprocessing have been enqueued.
Both paths record once on `main_stream`. Before submitting forward `i` (zero
based), the full FIFO synchronizes the event for `i - capacity`. A slot reused
in forward `i` was last read no later than `i - capacity`, even if its pool
skipped some advances. The first ten Inkling forwards can thus submit without
a retirement wait. A full ring still checks one event per subsequent forward.
