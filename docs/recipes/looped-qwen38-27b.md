# Looped Qwen3.8-27B (v3.1)

[Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) retrofits recurrent latent depth onto the frozen dense hybrid model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) using a lightweight (`~240 MiB`, `62.8M` parameters) `v3.1` `gated_workspace` adapter wrapped around middle layers `24..39`.

vLLM-RLT executes `LoopedQwen3_5ForCausalLM` at `PRELUDE`, `CORE`, and `CODA` operation boundaries, shares frozen pass-0 trunk weights by reference across extra passes (zero extra base-weight VRAM), preserves distinct per-pass `Attention` KV caches (`24`) and `QwenGatedDeltaNetAttention` recurrent states (`72`), captures `FULL_DECODE_ONLY` per-op CUDA Graphs (`5` graphs per decode batch size), and supports request-level dynamic loop budgets (`vllm_xargs.rlt_target_loops`).

This recipe covers single-GPU BF16 text serving and controlled same-card qualification on NVIDIA A100 80GB PCIe against latest vLLM dev (`0.35.0rc1.dev316+g43dbbf4cd`) and `vllm-rlt-plugin2`.

## Model Overview

| Property | Value |
| --- | --- |
| Base checkpoint | `Qwen/Qwen3.8-27B` (BF16, `51.77 GiB` on disk, `50.52 GiB` loaded text-only) |
| Adapter checkpoint | `sliderforthewin/Looped-Qwen3.8-27B` (`v3.1/ckpt_200.safetensors`, `239.84 MiB`) |
| Architecture | Dense Hybrid (`16 × [3×GDN + 1×Full Gated Attention]`, 64 physical layers) |
| Loop layout | 24 Prelude (`L0..23`) + 16 Core (`L24..39`, 12 GDN + 4 Full Attn) + 24 Coda (`L40..63`) |
| Configured passes (`T`) | Default `3` (`64 / 80 / 96` effective layers for `T = 1 / 2 / 3`) |
| LoopCD-Hidden | Default `omega = 0.15` (`ref = "prev"`, FP32 RMS match) for tokens with `executed_passes >= 3` |

### Loop Execution

| Mode | Prefill and first output token | Subsequent decode tokens |
| --- | --- | --- |
| Fixed full depth | 3 passes | 3 passes |
| Request-level dynamic depth | 3 passes | 1, 2 or 3 passes per request |

## Quick Start

### Start the server (1 × NVIDIA A100 80GB PCIe, BF16)

Point `ckpt_path` (or `VLLM_LOOPED_CKPT`) at a local `v3.1/ckpt_200.safetensors` file or adapter directory:

```bash
vllm-rlt serve /path/to/Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 --served-model-name looped-qwen38-27b \
  --dtype bfloat16 --generation-config vllm --seed 0 \
  --async-scheduling --enable-chunked-prefill --no-enable-prefix-caching \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.93 \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32]}' \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"],"looped_qwen":{"ckpt_path":"/path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors","num_passes":3}}'
```

### Fixed-depth and dynamic-depth requests

```bash
# Full depth (T=3)
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "looped-qwen38-27b",
    "prompt": "Explain continuous depth batching for looped transformers in two concise sentences.",
    "temperature": 0,
    "max_tokens": 64
  }'

# Request-level dynamic decode budget (1, 2, or 3 passes)
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "looped-qwen38-27b",
    "prompt": "Explain continuous depth batching for looped transformers in two concise sentences.",
    "temperature": 0,
    "max_tokens": 64,
    "vllm_xargs": {"rlt_target_loops": 2}
  }'
```

## Benchmark Configuration (A100 Qualification)

### Comparison groups

All three groups run on the **same physical GPU** (`GPU 0`, NVIDIA A100 80GB PCIe) with identical checkpoint, software versions, KV cache budget, CUDA Graph sizes, and frozen token-ID corpus:

| Group | Engine | Prefill / first output | Subsequent decode |
| --- | --- | --- | --- |
| **A — Native vLLM** | `VLLM_PLUGINS=rlt vllm serve` (`forward_full`, native `AsyncScheduler` & `Worker`) | 3 | 3 |
| **B — RLT Fixed** | `vllm-rlt serve` (`LoopAsyncScheduler` & `LoopWorker`) | 3 | 3 |
| **C — RLT Dynamic** | Same `vllm-rlt serve` instance as Group B | 3 | 1 / 2 / 3 (25% / 25% / 50%, length-balanced in groups of 4) |

### Hardware and software

| Item | Native vLLM (Group A) & vLLM-RLT (Groups B / C) |
| --- | --- |
| GPU | 1 × NVIDIA A100 80GB PCIe (same physical card, GPU 0) |
| GPU driver | `590.48.01` |
| vLLM | `0.35.0rc1.dev316+g43dbbf4cd` (`43dbbf4cd56b09ace2358cd6e41d59af17696f39`) |
| PyTorch / Triton / FlashInfer | `2.14.0+cu130` / `3.8.0` / `0.7.2.post1` |
| Transformers | `5.19.0` |
| Python | `3.13.12` |

### Common runtime settings (verified matched in startup logs)

| Setting | Native vLLM (A) | vLLM-RLT (B / C) |
| --- | --- | --- |
| Model dtype / TP / PP / DP | BF16 / 1 / 1 / 1 | BF16 / 1 / 1 / 1 |
| Loaded model memory | `50.52 GiB` | `50.52 GiB` |
| Attention / GDN backends | `72` `GDN_ATTN`, `24` `FLASH_ATTN` | `72` `GDN_ATTN`, `24` `FLASH_ATTN` |
| KV cache budget / block size | `18.0 GiB` (`19,327,352,832` B) / `448` tokens | `18.0 GiB` (`19,327,352,832` B) / `448` tokens |
| Reported KV cache capacity | `163,095` tokens (`19.91×` @ `8,192`) | `163,095` tokens (`19.91×` @ `8,192`) |
| `max_model_len` / `max_num_seqs` / `max_num_batched_tokens` | `8,192` / `32` / `4,096` | `8,192` / `32` / `4,096` |
| Async scheduling / Chunked prefill / Prefix caching | Enabled / Enabled / Disabled | Enabled / Enabled / Disabled |
| CUDA Graph mode & sizes | `FULL_DECODE_ONLY`, `[1,2,4,8,16,24,32]` (7 FULL graphs) | `FULL_DECODE_ONLY`, `[1,2,4,8,16,24,32]` (35 per-op FULL graphs) |
| Compilation mode / JIT warmup / FlashInfer autotune | `0` / Disabled / Disabled | `0` / Disabled / Disabled |
| Temperature / seed / measurement protocol | `0` / `0` / 1 warmup + 3 measured waves (median reported) | `0` / `0` / 1 warmup + 3 measured waves (median reported) |

### Correctness Verification

- **Serial greedy parity (`FULL_DECODE_ONLY` CUDA Graph, 2 × 64 tokens, A vs B)**: **128/128 exact token match** (`64/64` + `64/64`).
- **Offline eager + prefix caching + async scheduling (`2 × 64` fixed + `(1, 2, 3)` concurrent dynamic)**: **128/128** fixed exact match; dynamic first token **3/3** exact match and `T=3` arm **32/32** exact match vs native.

## Performance (A100 80GB PCIe, 3-Wave Medians)

Covered **9 workloads** across W1–W7 (all 8 cases from the Inkling reference recipe plus `W3-C4-N8`), replaying a frozen ShareGPT-derived token-ID corpus (SHA-256 `7d6c46270bca8b91cb3130862e4a61db5aa772f60cedd55aa2ffc191c67e5acb`).

### Throughput and RFC #236 95% Gate Summary

Output tokens/s (higher is better). Fixed-loop gate requires `B/A >= 95%` on output throughput and `A/B >= 95%` on TTFT P50, TTFT P95, TPOT P50, and TPOT P95.

| Case ID | Prompt / Out | `(C, N)` / EOS | Native A | RLT Fixed B | RLT Dynamic C | Fixed `B / A` | Dyn `C / A` | Dyn `C / B` | Fixed 95% Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `W1-C1-N8` | `128 / 128` | `(1, 8)` / Ignore | `16.07` | `16.06` | **`18.42`** | **`99.91%`** | **`114.64%`** | **`+14.75%`** | **PASS** |
| `W2-C32-N64` | `128 / 128` | `(32, 64)` / Ignore | `351.19` | **`355.24`** | `263.56` | **`101.15%`** | `75.05%` | `-25.81%` | **PASS** |
| `W3-C1-N8` | `4096 / 128` | `(1, 8)` / Ignore | `13.28` | `13.28` | **`14.81`** | **`99.95%`** | **`111.47%`** | **`+11.53%`** | **PASS** |
| `W3-C4-N8` | `4096 / 128` | `(4, 8)` / Ignore | `32.93` | `32.93` | `26.08` | **`99.99%`** | `79.19%` | `-20.80%` | Open (`TTFT P50: 87.04%`) |
| `W3-C16-N32` | `4096 / 128` | `(16, 32)` / Ignore | `53.40` | `53.07` | `47.56` | **`99.38%`** | `89.05%` | `-10.39%` | Open (`TTFT P50: 66.75%`) |
| `W4-C32-N64` | `4096 / 128` | `(32, 64)` / Ignore | `59.22` | `59.07` | `55.39` | **`99.75%`** | `93.53%` | `-6.23%` | Open (`TTFT P50: 73.01%`) |
| `W5-C8-N32` | `1024 / 512` | `(8, 32)` / Ignore | `109.47` | **`109.56`** | `76.23` | **`100.08%`** | `69.64%` | `-30.42%` | **PASS** |
| `W6-C8-N64` | `16–2436 / 512` | `(8, 64)` / Allow | `105.07` | **`105.89`** | `73.84` | **`100.78%`** | `70.27%` | `-30.27%` | **PASS** |
| `W7-C32-N64` | `16–2436 / 512` | `(32, 64)` / Allow | `290.21` | `286.17` | `211.62` | **`98.61%`** | `72.92%` | `-26.05%` | Open (`TPOT P95: 92.55%`) |

### Latency (P50 / P95 in ms, lower is better)

#### Time to First Token (TTFT)

| Case ID | Native A | RLT Fixed B | RLT Dynamic C | Ratio `A / B` (P50 / P95) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `184.0 / 188.2` | `186.4 / 190.9` | `184.6 / 186.8` | `98.74% / 98.57%` |
| `W2-C32-N64` | `1,942.6 / 1,971.0` | **`1,827.1 / 1,833.4`** | `1,831.4 / 1,849.5` | **`106.32% / 107.51%`** |
| `W3-C1-N8` | `1,805.4 / 1,866.4` | `1,804.4 / 1,870.3` | `1,812.8 / 1,873.3` | `100.06% / 99.79%` |
| `W3-C4-N8` | `5,589.4 / 7,419.8` | `6,421.9 / 7,371.2` | `4,109.3 / 7,415.5` | `87.04% / 100.66%` |
| `W3-C16-N32` | `7,366.6 / 29,124.7` | `11,036.8 / 28,865.9` | `11,513.7 / 29,938.1` | `66.75% / 100.90%` |
| `W4-C32-N64` | `9,154.3 / 56,518.8` | `12,538.2 / 57,629.4` | `14,019.4 / 55,110.8` | `73.01% / 98.07%` |
| `W5-C8-N32` | `2,997.5 / 3,678.0` | **`2,728.9 / 3,691.3`** | `2,741.2 / 3,731.6` | **`109.85% / 99.64%`** |
| `W6-C8-N64` | `469.8 / 2,492.6` | **`296.1 / 1,206.2`** | `349.3 / 1,260.7` | **`158.65% / 206.65%`** |
| `W7-C32-N64` | `3,465.8 / 5,909.8` | **`2,084.0 / 5,812.6`** | `2,042.8 / 5,586.5` | **`166.31% / 101.67%`** |

#### Time Per Output Token (TPOT)

| Case ID | Native A | RLT Fixed B | RLT Dynamic C | Ratio `A / B` (P50 / P95) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `61.28 / 61.28` | `61.30 / 61.31` | **`55.93 / 61.33`** | `99.96% / 99.95%` |
| `W2-C32-N64` | `76.40 / 76.47` | **`76.39 / 76.44`** | `107.95 / 108.25` | **`100.01% / 100.05%`** |
| `W3-C1-N8` | `61.68 / 61.68` | `61.72 / 61.73` | **`56.50 / 61.94`** | `99.93% / 99.92%` |
| `W3-C4-N8` | `76.46 / 92.93` | **`71.46 / 87.94`** | `121.30 / 124.75` | **`107.00% / 105.67%`** |
| `W3-C16-N32` | `241.02 / 255.89` | **`213.44 / 257.11`** | `247.13 / 316.40` | **`112.92% / 99.52%`** |
| `W4-C32-N64` | `469.80 / 488.52` | **`438.35 / 477.71`** | `437.01 / 549.33` | **`107.17% / 102.26%`** |
| `W5-C8-N32` | `67.08 / 68.98` | `67.83 / 71.36` | `99.74 / 103.13` | `98.90% / 96.67%` |
| `W6-C8-N64` | `67.57 / 73.78` | `68.06 / 75.33` | `99.87 / 106.72` | `99.29% / 97.94%` |
| `W7-C32-N64` | `85.58 / 93.87` | `86.06 / 101.42` | `120.87 / 132.81` | `99.44% / 92.55%` |

#### End-to-End Latency (E2E) and Output Tokens

| Case ID | Native A (ms) | RLT Fixed B (ms) | RLT Dynamic C (ms) | Median Output Tokens (A / B / C) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `7,965.7 / 7,969.0` | `7,971.8 / 7,974.9` | **`7,288.6 / 7,974.3`** | `1,024 / 1,024 / 1,024` |
| `W2-C32-N64` | `11,643.7 / 11,679.3` | **`11,525.9 / 11,537.9`** | `15,523.3 / 15,578.7` | `8,192 / 8,192 / 8,192` |
| `W3-C1-N8` | `9,635.2 / 9,640.2` | `9,642.1 / 9,643.0` | **`8,990.2 / 9,678.2`** | `1,024 / 1,024 / 1,024` |
| `W3-C4-N8` | `15,420.3 / 18,311.4` | `15,514.9 / 16,736.0` | `19,477.9 / 23,242.6` | `1,024 / 1,024 / 1,024` |
| `W3-C16-N32` | `37,800.1 / 60,389.0` | `38,314.6 / 55,972.8` | `42,074.5 / 59,590.8` | `4,096 / 4,096 / 4,096` |
| `W4-C32-N64` | `67,973.8 / 117,452.5` | `68,519.4 / 111,565.1` | `71,681.7 / 116,104.1` | `8,192 / 8,192 / 8,192` |
| `W5-C8-N32` | `37,414.0 / 37,895.2` | **`37,372.9 / 37,449.9`** | `53,703.1 / 54,661.0` | `16,384 / 16,384 / 16,384` |
| `W6-C8-N64` | `34,534.8 / 37,401.8` | `34,893.3 / 37,429.6` | `50,686.4 / 53,841.3` | `25,250 / 25,301 / 25,138` |
| `W7-C32-N64` | `41,173.0 / 50,844.5` | **`40,419.6 / 49,067.2`** | `57,063.4 / 68,093.2` | `25,900 / 25,525 / 25,910` |

### Key Takeaways & Open Items

1. **Fixed Full-Depth Execution Parity**: Output throughput reaches **`98.61%–101.15%`** of Native vLLM across all 9 workloads, P95 TTFT reaches **`98.07%–206.65%`**, and P50 TPOT reaches **`98.90%–112.92%`**. Five workloads (`W1-C1-N8`, `W2-C32-N64`, `W3-C1-N8`, `W5-C8-N32`, `W6-C8-N64`) pass every 95% gate.
2. **Open Latency Gate Items (Scheduler Policy)**:
   - `W3-C4-N8`, `W3-C16-N32`, and `W4-C32-N64` miss only **TTFT P50** (`87.04%`, `66.75%`, `73.01%`) while outperforming Native on TPOT P50 (`107.0%–112.9%`) and matching throughput (`99.38%–99.99%`). This mirrors the upstream `LoopScheduler` decode-first scheduling tradeoff also observed in the Inkling reference recipe (`61.8% / 66.9%`).
   - `W7-C32-N64` misses only **TPOT P95** (`92.55%`, `101.42 ms` vs `93.87 ms`) while beating Native on TTFT P50 (`166.31%`, `1.38 s` faster) and E2E latency (`40.4 s / 49.1 s` vs `41.2 s / 50.8 s`).
3. **Dynamic Mixed-Depth Scaling (`C` vs `A` & `B`) and `unified_coda=True` Recovery**:
   - **Serial wins (`C=1`)**: `W1-C1-N8` gains **`+14.75%`** (`18.42` vs `16.06 tok/s`) and `W3-C1-N8` gains **`+11.53%`** (`14.81` vs `13.28 tok/s`) with P50 TPOT dropping from `~61.5 ms` to `~56 ms`.
   - **Why the 3-wave table above regressed at `C >= 4` (`69.6%–93.8%`) — and the `unified_coda=True` fix**: In the pre-rebase 3-wave run above, `_unified_coda` defaulted to `False` because `supports_prefill_pipeline()` only matched Inkling's `num_loop_passes` attribute, causing mixed `(1, 2, 3)` cohorts to execute **3 separate 24-layer dense `CODA` passes per decode token** (`48.9 ms` vs `18.4 ms` at `W2-C32`). Because `LoopQwen3_5ForCausalLM._forward_coda` already supports mixed-depth per-row `cd_mask` inside a single `("coda",)` FULL CUDA Graph, enabling `LoopLayout.unified_coda=True` activates upstream's `CORE_FOR_CODA_MERGE` coalescing and eliminates the concurrent regression across all 9 workloads (rebased onto `vllm-rlt-plugin2@7085121`, 1-wave verification on the same A100 GPU 0, `128/128` serial greedy parity preserved):

| Case ID | Pre-fix Dyn C (tok/s) | **`unified_coda=True` Dyn C (tok/s)** | Gain vs Pre-fix | New `C / B` | New `C / A` | P50 TPOT (ms, Old → New) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `18.42` | **`18.39`** | `-0.2%` | **`1.14×`** | **`1.14×`** | `55.93 → 56.05` |
| `W2-C32-N64` | `263.56` | **`356.51`** | **`+35.3%`** | **`1.01×`** | **`1.02×`** | `107.95 → 75.91` |
| `W3-C1-N8` | `14.81` | **`14.83`** | `+0.1%` | **`1.12×`** | **`1.12×`** | `56.50 → 56.41` |
| `W3-C4-N8` | `26.08` | **`32.99`** | **`+26.5%`** | **`1.00×`** | **`1.00×`** | `121.30 → 79.09` |
| `W3-C16-N32` | `47.56` | **`53.04`** | **`+11.5%`** | **`1.00×`** | **`0.99×`** | `247.13 → 205.26` |
| `W4-C32-N64` | `55.39` | **`58.79`** | **`+6.1%`** | **`1.00×`** | **`0.99×`** | `437.01 → 404.94` |
| `W5-C8-N32` | `76.23` | **`109.61`** | **`+43.8%`** | **`1.00×`** | **`1.00×`** | `99.74 → 67.80` |
| `W6-C8-N64` | `73.84` | **`105.24`** | **`+42.5%`** | **`0.99×`** | **`1.00×`** | `99.87 → 68.28` |
| `W7-C32-N64` | `211.62` | **`289.33`** | **`+36.7%`** | **`1.01×`** | **`1.00×`** | `120.87 → 87.02` |
4. **Remaining Unmeasured RFC #236 Rows**: The 5 extended repetition rows (`W1-C1-N64`, `W3-C1-N64`, `W5-C8-N64`, `W6-C8-N256`, `W7-C32-N256`) and reduced-depth task accuracy benchmarks remain open.

## Reproduce the Benchmarks

Use [qual_looped_qwen38_27b.py](../../benchmarks/qual_looped_qwen38_27b.py) with a frozen tokenized ShareGPT/W1–W5 corpus JSON:

```bash
python benchmarks/qual_looped_qwen38_27b.py \
  --model-dir /path/to/Qwen3.8-27B \
  --adapter-ckpt /path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors \
  --corpus /path/to/frozen_qwen38_corpus_v1.json \
  --cases W1-C1-N8,W2-C32-N64,W3-C1-N8,W3-C4-N8,W3-C16-N32,W4-C32-N64,W5-C8-N32,W6-C8-N64,W7-C32-N64 \
  --engines native,rlt \
  --max-num-batched-tokens 4096 \
  --kv-cache-bytes 19327352832 \
  --waves 3 --warmups 1 --dynamic \
  --out-dir ./qual_results_a100
```

## Current Scope & Limitations

- Single-GPU (`tensor_parallel_size == 1`, `pipeline_parallel_size == 1`) text-only inference (`LoopedQwen3_5ForCausalLM`) targeting the `v3.1` (`gated_workspace`, `per_pass_conditioning=True`) adapter checkpoint (`v3.1/ckpt_200.safetensors`).
- Offline-first adapter loading: `VLLM_LOOPED_CKPT` / `looped_qwen.ckpt_path` resolves a local `.safetensors` file or adapter directory containing `v3.1/ckpt_200.safetensors` and never initiates implicit network downloads.
- Pre-folded per-pass gates (`p_idx`, `rem_idx`) are folded for the server's configured `num_passes`; dynamic `rlt_target_loops < num_passes` reuses the pre-folded pass weights up to the requested depth and gates `LoopCD-Hidden` per token.
