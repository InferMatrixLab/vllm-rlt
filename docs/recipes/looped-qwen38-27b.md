# Looped Qwen3.8-27B (v3.1)

[Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) retrofits recurrent latent depth onto the frozen dense hybrid model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) using a lightweight (`~240 MiB`, `62.8M` parameters) `v3.1` `gated_workspace` adapter wrapped around middle layers `24..39`.

vLLM-RLT executes `LoopedQwen3_5ForCausalLM` at `PRELUDE`, `CORE`, and `CODA` operation boundaries, shares frozen pass-0 trunk weights by reference across extra passes (zero extra steady-state base-weight VRAM after construction), preserves distinct per-pass `Attention` KV caches (`24`) and `QwenGatedDeltaNetAttention` recurrent states (`72`), captures `FULL_DECODE_ONLY` per-op CUDA Graphs (`num_passes + 2` graphs per decode batch size; `5` at default `T=3`), and supports request-level dynamic loop budgets (`vllm_xargs.rlt_target_loops`).

This recipe covers single-GPU BF16 text serving on NVIDIA A100 80GB PCIe: live `FULL_DECODE_ONLY` CUDA Graph parity and mixed-depth smoke verification on pinned `vllm==0.35.0rc0`, plus partial RFC #236 3-wave serving qualification against vLLM dev (`0.35.0rc1.dev316+g43dbbf4cd`).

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

Point `looped_qwen.ckpt_path` (via `--hf-overrides` or `config.json`) at a local `v3.1/ckpt_200.safetensors` file or adapter directory, and set `VLLM_PLUGINS=rlt` if `vllm_looped_qwen38` is also installed (`--hf-overrides` merges per field so omitted `config.json` fields such as `num_passes` are preserved):

```bash
VLLM_PLUGINS=rlt vllm-rlt serve /path/to/Qwen3.8-27B \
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

In the A100 evaluation, all three groups ran on GPU 0 with the same checkpoint, software versions, KV cache budget, CUDA Graph sizes, and frozen token-ID corpus.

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

- **Live GPU `FULL_DECODE_ONLY` smoke on pinned `vllm==0.35.0rc0` (A100 80GB PCIe, `T=3`, `20` per-op FULL graphs captured for `[1,2,4,8]`, `50.46 GiB` loaded weights)**:
  - **Serial greedy parity (`2 × 64` tokens, A vs B)**: **128/128 exact token match** (`64/64` + `64/64`).
  - **Mixed-depth `(T=1, T=2, T=3)` concurrent batch (`LoopRuntimeConfig.unified_coda=True`, padded to batch size `4` FULL graph)**: all 3 requests completed `64` tokens with exact first-token parity (`2/2` checked), followed by **64/64 exact post-turnover parity** on prompt 0.
  - **Prefix caching revalidation after #270 (`vllm==0.35.0rc0` + `vllm-rlt@9b9a0b7`)**: Full-depth shared-prefix reuse, partial-block CoW, and a first continuation after shallow decode matched uncached outputs (`496/496` tokens across 12 checks), **but** a deeper Mamba cache provenance check revealed a remaining blocker: vLLM's `MambaManager.cache_blocks_on_free()` (with default `prefix_cache_retention_interval=0`, i.e., `keep_decode_resume_state=True`) still publishes shallow-decode GDN blocks when a reduced-depth request finishes; a first full-depth continuation misses and caches the matching full-depth attention block, allowing a **second** full-depth continuation to hit the full-depth attention block paired with the stale shallow-decode GDN block. `LoopQwen3_5Model._validate_runtime_config()` therefore rejects `enable_prefix_caching=True` (`--no-enable-prefix-caching` required) until shallow-decode Mamba publication on free is resolved in a follow-up PR.
- **Dev-build (`0.35.0rc1.dev316`) serial greedy parity (`FULL_DECODE_ONLY`, 2 × 64 tokens, A vs B)**: **128/128 exact token match** (`64/64` + `64/64`). Both arms load the same `LoopedQwen3_5ForCausalLM` adapter (Native A runs `forward()` through stock vLLM scheduling; RLT B runs loop-op execution through `LoopAsyncScheduler`), isolating loop-scheduler and per-op graph parity.

## Performance (A100 80GB PCIe, Partial RFC #236 Qualification, 3-Wave Medians)

Covered **9 of 14 required RFC #236 workloads** across W1–W7 (all 8 cases from the Inkling reference recipe plus `W3-C4-N8`), replaying a frozen ShareGPT-derived token-ID corpus (SHA-256 `7d6c46270bca8b91cb3130862e4a61db5aa772f60cedd55aa2ffc191c67e5acb`) with `--no-enable-prefix-caching` for uncached latency/throughput measurement. Group A medians were collected on `2026-12-05` on GPU 0; Groups B and C were re-run on `2026-12-13` on the same physical GPU 0 and vLLM dev build (`0.35.0rc1.dev316+g43dbbf4cd`) with unified CODA enabled (`128/128` serial greedy parity against Group A verified on the saved outputs). Note: those archived timed waves timestamped nonempty streamed text chunks on timed waves.

### Throughput and RFC #236 95% Gate Summary

Output tokens/s (higher is better). Fixed-loop gate requires `B/A >= 95%` on output throughput and `A/B >= 95%` on TTFT P50, TTFT P95, TPOT P50, and TPOT P95.

| Case ID | Prompt / Out | `(C, N)` / EOS | Native A | RLT Fixed B | RLT Dynamic C | Fixed `B / A` | Dyn `C / A` | Dyn `(C / B - 1) × 100%` | Fixed 95% Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `W1-C1-N8` | `128 / 128` | `(1, 8)` / Ignore | `16.07` | `16.00` | **`18.37`** | **`99.59%`** | **`114.33%`** | **`+14.80%`** | **PASS** |
| `W2-C32-N64` | `128 / 128` | `(32, 64)` / Ignore | `351.19` | **`354.21`** | **`358.04`** | **`100.86%`** | **`101.95%`** | **`+1.08%`** | **PASS** |
| `W3-C1-N8` | `4096 / 128` | `(1, 8)` / Ignore | `13.28` | `13.25` | **`14.81`** | **`99.78%`** | **`111.53%`** | **`+11.77%`** | **PASS** |
| `W3-C4-N8` | `4096 / 128` | `(4, 8)` / Ignore | `32.93` | `32.92` | **`32.98`** | **`99.96%`** | **`100.15%`** | **`+0.19%`** | Open (`TTFT P50: 87.00%`) |
| `W3-C16-N32` | `4096 / 128` | `(16, 32)` / Ignore | `53.40` | `52.96` | `53.06` | **`99.16%`** | **`99.35%`** | **`+0.19%`** | Open (`TTFT P50: 66.52%`) |
| `W4-C32-N64` | `4096 / 128` | `(32, 64)` / Ignore | `59.22` | `58.93` | `58.80` | **`99.52%`** | **`99.30%`** | `-0.22%` | Open (`TTFT P50: 72.88%`) |
| `W5-C8-N32` | `1024 / 512` | `(8, 32)` / Ignore | `109.47` | `109.40` | **`109.60`** | **`99.94%`** | **`100.11%`** | **`+0.18%`** | **PASS** |
| `W6-C8-N64` | `16–2436 / 512` | `(8, 64)` / Allow | `105.07` | **`105.85`** | `105.22` | **`100.74%`** | **`100.14%`** | `-0.59%` | **PASS** |
| `W7-C32-N64` | `16–2436 / 512` | `(32, 64)` / Allow | `290.21` | `286.06` | **`292.50`** | **`98.57%`** | **`100.79%`** | **`+2.25%`** | **PASS** |

### Latency (P50 / P95 in ms, lower is better)

#### Time to First Token (TTFT)

| Case ID | Native A | RLT Fixed B | RLT Dynamic C | Ratio `A / B` (P50 / P95) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `184.0 / 188.2` | `187.0 / 190.3` | `185.2 / 187.3` | `98.40% / 98.90%` |
| `W2-C32-N64` | `1,942.6 / 1,971.0` | **`1,836.3 / 1,839.7`** | `1,837.0 / 1,838.9` | **`105.79% / 107.14%`** |
| `W3-C1-N8` | `1,805.4 / 1,866.4` | `1,806.5 / 1,874.9` | `1,813.3 / 1,865.4` | `99.94% / 99.54%` |
| `W3-C4-N8` | `5,589.4 / 7,419.8` | `6,424.7 / 7,380.2` | **`5,426.6 / 7,387.2`** | `87.00% / 100.54%` |
| `W3-C16-N32` | `7,366.6 / 29,124.7` | `11,074.1 / 28,940.8` | `11,657.0 / 27,910.0` | `66.52% / 100.64%` |
| `W4-C32-N64` | `9,154.3 / 56,518.8` | `12,561.1 / 57,814.9` | `17,065.9 / 56,437.8` | `72.88% / 97.76%` |
| `W5-C8-N32` | `2,997.5 / 3,678.0` | **`2,741.3 / 3,704.1`** | `2,745.5 / 3,706.0` | **`109.35% / 99.29%`** |
| `W6-C8-N64` | `469.8 / 2,492.6` | **`294.6 / 1,212.0`** | `358.7 / 1,790.2` | **`159.46% / 205.65%`** |
| `W7-C32-N64` | `3,465.8 / 5,909.8` | **`2,080.9 / 5,845.7`** | **`2,069.2 / 5,544.0`** | **`166.56% / 101.10%`** |

#### Time Per Output Token (TPOT)

| Case ID | Native A | RLT Fixed B | RLT Dynamic C | Ratio `A / B` (P50 / P95) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `61.28 / 61.28` | `61.48 / 61.50` | **`56.09 / 61.50`** | `99.66% / 99.64%` |
| `W2-C32-N64` | `76.40 / 76.47` | `76.58 / 76.64` | **`75.61 / 75.66`** | `99.76% / 99.78%` |
| `W3-C1-N8` | `61.68 / 61.68` | `61.82 / 61.82` | **`56.51 / 61.98`** | `99.77% / 99.77%` |
| `W3-C4-N8` | `76.46 / 92.93` | **`71.43 / 87.90`** | `79.11 / 92.66` | **`107.04% / 105.72%`** |
| `W3-C16-N32` | `241.02 / 255.89` | **`213.99 / 257.65`** | **`205.16 / 269.83`** | **`112.63% / 99.32%`** |
| `W4-C32-N64` | `469.80 / 488.52` | **`439.14 / 478.71`** | **`404.61 / 508.05`** | **`106.98% / 102.05%`** |
| `W5-C8-N32` | `67.08 / 68.98` | `67.93 / 71.45` | `67.80 / 71.35` | `98.75% / 96.54%` |
| `W6-C8-N64` | `67.57 / 73.78` | `68.06 / 75.39` | `68.23 / 74.51` | `99.29% / 97.87%` |
| `W7-C32-N64` | `85.58 / 93.87` | `86.11 / 98.60` | **`85.10 / 105.45`** | `99.39% / 95.20%` |

#### End-to-End Latency (E2E) and Output Tokens

| Case ID | Native A (ms) | RLT Fixed B (ms) | RLT Dynamic C (ms) | Median Output Tokens (A / B / C) |
| --- | ---: | ---: | ---: | ---: |
| `W1-C1-N8` | `7,965.7 / 7,969.0` | `7,997.2 / 7,999.5` | **`7,309.2 / 7,995.5`** | `1,024 / 1,024 / 1,024` |
| `W2-C32-N64` | `11,643.7 / 11,679.3` | `11,559.4 / 11,570.9` | **`11,435.9 / 11,444.8`** | `8,192 / 8,192 / 8,192` |
| `W3-C1-N8` | `9,635.2 / 9,640.2` | `9,657.2 / 9,661.3` | **`8,986.2 / 9,687.3`** | `1,024 / 1,024 / 1,024` |
| `W3-C4-N8` | `15,420.3 / 18,311.4` | `15,520.0 / 16,745.1` | `15,501.3 / 18,491.2` | `1,024 / 1,024 / 1,024` |
| `W3-C16-N32` | `37,800.1 / 60,389.0` | `38,401.6 / 56,108.7` | **`38,189.6 / 53,152.6`** | `4,096 / 4,096 / 4,096` |
| `W4-C32-N64` | `67,973.8 / 117,452.5` | `68,678.5 / 111,853.2` | **`68,621.6 / 107,248.6`** | `8,192 / 8,192 / 8,192` |
| `W5-C8-N32` | `37,414.0 / 37,895.2` | `37,438.1 / 37,505.3` | **`37,372.0 / 37,477.8`** | `16,384 / 16,384 / 16,384` |
| `W6-C8-N64` | `34,534.8 / 37,401.8` | `34,898.7 / 37,459.1` | `34,876.7 / 38,333.1` | `25,250 / 25,301 / 26,153` |
| `W7-C32-N64` | `41,173.0 / 50,844.5` | `40,433.5 / 49,120.4` | **`40,679.0 / 48,358.7`** | `25,900 / 25,523 / 25,985` |

### Key Takeaways & Open Items (Partial RFC #236 Status: 6 Pass / 3 Fail / 5 Unmeasured)

1. **Fixed Full-Depth Execution Parity (`6 / 9` Measured Workloads PASS)**: Output throughput reaches **`98.57%–100.86%`** of Native vLLM across all 9 measured workloads, P95 TTFT reaches **`97.76%–205.65%`**, P50 TPOT reaches **`98.75%–112.63%`**, and P95 TPOT reaches **`95.20%–105.72%`**. Six workloads (`W1-C1-N8`, `W2-C32-N64`, `W3-C1-N8`, `W5-C8-N32`, `W6-C8-N64`, and `W7-C32-N64`) pass every RFC #236 95% gate.
2. **Failed Latency Gates on Long-Prompt Concurrent Cases (3 / 9 Measured) & High-Concurrency Investigation**:
   - `W3-C4-N8`, `W3-C16-N32`, and `W4-C32-N64` miss only **TTFT P50** (`87.00%`, `66.52%`, `72.88%`) while outperforming Native on TPOT P50 (`106.98%–112.63%`), passing TTFT P95 (`97.76%–100.64%`), and matching throughput (`99.16%–99.96%`). A similar long-prompt concurrent TTFT P50 regression is also reported in the Inkling reference recipe (`61.8% / 66.9%`).
   - **Trace & cohort breakdown on `W4-C32-N64`**: On Wave 1 (`reqs[0..31]`), RLT Fixed B and Dynamic C match or beat Native A (`[0..7]` median TTFT `10.45s / 9.67s` vs Native `11.53s`; Wave 1 P95 `58.94s / 58.30s / 57.27s` for A/B/C; overall workload P95 `56.44–57.81s`). The median TTFT increase (`9.15s → 12.56s → 17.07s`) concentrates in Wave 2 (`reqs[32..63]`): client TTFT rises from `7.47s` (Native A) to `8.94–13.72s` (RLT Fixed B) and `14.0–15.1s` (RLT Dynamic C on `reqs[40..63]`). Archived Kineto traces show GPU utilization stays high (`99.5% / 99.5% / 98.8%` busy), full-width CORE passes take `~287–337 ms`, and the 16-dispatch dynamic window interleaves `11` prefill-containing dispatches with `5` decode-only dispatches (vs `16/0` in fixed and `4/0` in native). Exact engine-side queueing vs. prefill-execution timestamp attribution on the unified-CODA build is left to a follow-up profiling pass and optimization PR.
3. **Dynamic Mixed-Depth Scaling (`C` vs `A` & `B`) and `LoopRuntimeConfig.unified_coda`**:
   - **Serial wins (`C=1`)**: `W1-C1-N8` gains **`+14.80%`** (`18.37` vs `16.00 tok/s`) and `W3-C1-N8` gains **`+11.77%`** (`14.81` vs `13.25 tok/s`) with P50 TPOT dropping from `~61.7 ms` to `~56.1–56.5 ms`.
   - **Concurrent mixed-depth (`C >= 4`)**: Decoupling `LoopRuntimeConfig.unified_coda` (default `True`) from the Inkling prefill pipeline enables upstream `CORE_FOR_CODA_MERGE` coalescing for all models with a CODA stage (`layout.has_coda`), so mixed `(1, 2, 3)` decode cohorts share a single 24-layer dense `("coda",)` FULL CUDA Graph with per-row `cd_mask` instead of launching 3 separate `CODA` passes per token. Across `W2–W7`, this lifts Dynamic C throughput by **`+6.2%` to `+43.8%`** over non-unified Coda (`W2-C32`: `263.56 → 358.04 tok/s`, `W5-C8`: `76.23 → 109.60`, `W6-C8`: `73.84 → 105.22`, `W7-C32`: `211.62 → 292.50`), eliminating the concurrent regression (`99.30%–101.95%` of Native A across all concurrent workloads). On `W2-C32-N64` (mixed `25%/25%/50%` depths), every decode token still executes all three CORE passes (`32 / 24 / 16` active rows; archived pre-unification Kineto trace shows `~11.7 / 13.7 / 12.6 ms` across `CORE[0..2]` vs `17.6 ms` `PRELUDE` and `~16.2–16.7 ms` per `CODA` pass), yielding only `+1.08%` over fixed depth when all three passes remain active, whereas uniform reduced-depth batches (`GSM8K-87` below) skip `CORE[1]`/`CORE[2]` entirely for `1.18×–1.58×` throughput.
4. **Unmeasured Required RFC #236 Rows (5 / 14)**: The 5 extended repetition configurations (`W1-C1-N64`, `W3-C1-N64`, `W5-C8-N64`, `W6-C8-N256`, `W7-C32-N256`) are not yet measured.

## Reduced-Depth Task Accuracy (GSM8K-87)

Evaluated on the fixed 87 GSM8K `test` questions selected by [gsm8k-87.json](../../benchmarks/fixtures/gsm8k-87.json) (`source_ids`) against one live `vllm-rlt serve` instance (`num_passes=3`, `FULL_DECODE_ONLY`, BF16, A100 80GB PCIe, `temperature=0`, `seed=0`, concurrency `16`), switching decode depth per request via `vllm_xargs.rlt_target_loops`. Prompts used Qwen3.8's official chat template with `"Put your final numerical answer in \\boxed{}."`; responses were parsed from the last balanced `\boxed{...}` with a terminal `#### <number>` fallback (after `</think>` in thinking mode) and scored by exact `Decimal` equality. Every run had `0` unparseable answers and `0` length truncations.

| Mode (`max_tokens`) | Decode Depth (`T`) | Score | Numerical Agreement vs `T=3` | Mean / Median Output Tokens | Wall Time | Uniform Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Direct** (`1024`, `enable_thinking=False`) | `T=3` (default) | `86/87` (`98.85%`) | reference | `280.9 / 266` | `142.15 s` | `171.91 tok/s` (`1.00×`) |
| **Direct** (`1024`, `enable_thinking=False`) | `T=2` (`rlt_target_loops=2`) | **`86/87` (`98.85%`)** | **`87/87` (`100.0%`)** | **`266.8 / 265`** (`-5.0%`) | `106.55 s` | `217.85 tok/s` (`1.27×`) |
| **Direct** (`1024`, `enable_thinking=False`) | `T=1` (`rlt_target_loops=1`) | `86/87` (`98.85%`) | **`87/87` (`100.0%`)** | `322.6 / 295` (`+14.8%`) | **`103.49 s`** | **`271.22 tok/s` (`1.58×`)** |
| **Thinking** (`4096`, `enable_thinking=True`) | `T=3` (default) | `85/87` (`97.70%`) | reference | `305.3 / 290` | `143.64 s` | `184.95 tok/s` (`1.00×`) |
| **Thinking** (`4096`, `enable_thinking=True`) | `T=2` (`rlt_target_loops=2`) | **`87/87` (`100.00%`)** | `85/87` (`97.70%`) | **`305.0 / 286`** (`-0.1%`) | `121.53 s` | `218.31 tok/s` (`1.18×`) |
| **Thinking** (`4096`, `enable_thinking=True`) | `T=1` (`rlt_target_loops=1`) | `86/87` (`98.85%`) | `86/87` (`98.85%`) | `355.7 / 308` (`+16.5%`) | **`120.03 s`** | **`257.84 tok/s` (`1.39×`)** |

Reducing decode depth to `T=2` preserves or improves GSM8K-87 accuracy (`98.85%` direct with `100%` numerical agreement vs `T=3`; `100.0%` thinking) while cutting wall time by `15%–25%` (`1.18×–1.27×` uniform throughput) and avoiding the `+14.8%–16.5%` output-length expansion seen at `T=1` (consistent with the adapter's latent-depth token compression).

## Reproduce the Benchmarks

The published 3-wave tables above replayed a **frozen ShareGPT-derived token-ID corpus** (SHA-256 `7d6c46270bca8b91cb3130862e4a61db5aa772f60cedd55aa2ffc191c67e5acb`, `128 / 1024 / 4096` fixed-length slices for W1–W5 and `16–2436`-token natural lengths for W6–W7) against paired Group A (`VLLM_PLUGINS=rlt vllm serve`) and Group B/C (`VLLM_PLUGINS=rlt vllm-rlt serve`) servers launched with `--no-enable-prefix-caching` and `--kv-cache-memory-bytes 19327352832`.

To run a **synthetic fixed-length reproduction** (for example `W2-C32-N64` or `W4-C32-N64`—synthetic random prompts differ from the frozen ShareGPT-derived corpus above and are intended for relative A/B/C verification rather than matching exact token text; run 1 warmup wave followed by 3 measured waves and report the median to match the table protocol):

```bash
# 1. Start either Group A (`vllm serve`) or Group B/C (`vllm-rlt serve`) with identical flags:
VLLM_PLUGINS=rlt vllm-rlt serve /path/to/Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 --served-model-name looped-qwen38-27b \
  --dtype bfloat16 --generation-config vllm --seed 0 \
  --async-scheduling --enable-chunked-prefill --no-enable-prefix-caching \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 19327352832 \
  --kernel-config '{"enable_jit_warmup":false,"enable_flashinfer_autotune":false}' \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32]}' \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"],"looped_qwen":{"ckpt_path":"/path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors","num_passes":3}}'

# 2. Run a synthetic fixed-depth workload such as W2-C32-N64 (128 in / 128 out, C=32, N=64).
#    After warmup, choose the number of measured waves based on observed variability.
vllm bench serve \
  --backend vllm --host 127.0.0.1 --port 8000 \
  --model /path/to/Qwen3.8-27B --served-model-name looped-qwen38-27b \
  --dataset-name random --random-input-len 128 --random-output-len 128 \
  --max-concurrency 32 --num-prompts 64 --ignore-eos --temperature 0 --seed 0
```

`vllm bench serve` exercises fixed depth (Group A / B); for dynamic mixed-depth serving (Group C), use a concurrent client that assigns per-request `vllm_xargs.rlt_target_loops` (`1`, `2`, or `3` in a `25% / 25% / 50%` split) on `/v1/completions` as shown in [Quick Start](#fixed-depth-and-dynamic-depth-requests).

## Current Scope & Limitations

- Single-GPU (`TP=PP=DP=PCP=DCP=1`, `use_ubatching=False`) text-only inference (`LoopedQwen3_5ForCausalLM`, `model_type == "qwen3_5_text"`) targeting the `v3.1` (`gated_workspace`, `per_pass_conditioning=True`) adapter checkpoint (`v3.1/ckpt_200.safetensors`).
- Offline-first adapter loading: `looped_qwen.ckpt_path` (configured via `--hf-overrides` or `config.json`) resolves a local `.safetensors` file or adapter directory containing `v3.1/ckpt_200.safetensors`, validates all expected v3.1 projections and conditioning tensors, and never initiates implicit network downloads.
- Prefix caching is rejected in `LoopQwen3_5Model._validate_runtime_config()` (`--no-enable-prefix-caching` required): even with #270's per-step CoW/zeroing hooks, vLLM's `MambaManager.cache_blocks_on_free()` can still publish shallow-decode GDN blocks on request free that contaminate a second full-depth continuation.
- `PIECEWISE` CUDA Graph capture (falls back to eager), `use_replayssm`, runtime LoRA, Eagle3/speculative decoding, live multi-pass weight reload, and RLT self-speculation are not supported.
- Under extreme KV memory pressure, active reduced-depth requests (`rlt_target_loops < num_passes`) are non-preemptible because full-depth replay would alter their execution history.
- Pre-folded per-pass gates (`p_idx`, `rem_idx`) are folded for the server's configured `num_passes`; dynamic `rlt_target_loops < num_passes` reuses the pre-folded pass weights up to the requested depth and gates `LoopCD-Hidden` per token.
