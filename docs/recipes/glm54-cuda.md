# GLM-5.4 on CUDA

GLM-5.4 (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`) is a recurrent sparse-MLA MoE model with 26 Prelude layers, 28 shared Core layers executed for 2 cycles, and 24 Coda layers (`106` effective layers from `78` physical layers). vLLM-RLT executes GLM-5.4 one stage per forward (`PRELUDE -> CORE[0] -> CORE[1] -> CODA`) with per-operation `FULL_AND_PIECEWISE` stage CUDA Graphs on `TP4+EP4`.

This recipe covers 4× NVIDIA H20-3e W4A8 serving on `TP4+EP4` (text-only with stage CUDA Graphs, plus Phase-1 image multimodal serving in eager mode via vLLM's Rust frontend), verified launch commands, same-4-GPU paired qualification results, accuracy/preemption evidence, and known scope boundaries. `DP4+EP4` stage lockstep is tracked in a follow-up PR. [Getting Started](../getting-started.md)

## Model Overview

| Property | Value |
| --- | --- |
| Qualified checkpoint | [`canada-quant/GLM-5.4-Hopper-W4A8`](https://huggingface.co/canada-quant/GLM-5.4-Hopper-W4A8/tree/1fa7c4cb72cd8c593a87e0d2e9d8cd15a4206906) |
| Checkpoint revision | `1fa7c4cb72cd8c593a87e0d2e9d8cd15a4206906` (`293` files, `388.42 GiB`) |
| Architecture | `GlmLoopForConditionalGeneration` (`glm_loop_text`) |
| Layer layout | `26` Prelude + `28 × 2` Core + `24` Coda (`78` physical / `106` effective layers) |
| Loop depth | Fixed (`loop_cycles=2`; no learned early exit or per-request variable depth) |
| Attention | `106` slots `FLASHMLA_SPARSE` (`index_topk=2048`) + `21` `DEEPSEEK_V32_INDEXER` (`BLNHC` KV) |
| Later-cycle KV policy | `loop_kv_cache_swa=True`, `loop_swa_window=128` (78L Full MLA + 21L Indexer K + 28L SWA-128 MLA) |
| MoE | `75` physical MoE layers (`256` experts, `8` active), Humming W4A8 (`float4e2m1 × float8_e4m3fn`) |
| Linear | `510` FP8 block-scaled DeepGEMM + `119` BF16 unquantized |

## Software and Hardware

| Component | Qualified setup |
| --- | --- |
| Hardware | `4 × NVIDIA H20-3e` (`140.4 GiB` HBM3e / GPU, SM90a, driver `580.105.08`) |
| Container image | `docker://vllm/vllm-openai:glm54` |
| vLLM version | `0.1.dev26450+g3f71d086c` (`3f71d086c0cc738fdf319daf211d961b1b7f9c48`) |
| Runtime stack | `Python 3.14.11`, `torch 2.14.0+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.24.1`, `compressed-tensors 0.20.1`, `flashinfer-python 0.7.6.post1` |
| Plugin install | `CUDA_HOME=/nonexistent pip install --no-deps --no-build-isolation -e .` inside the container |

## Quick Start (`TP4+EP4`)

```bash
vllm-rlt serve /path/to/GLM-5.4-Hopper-W4A8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --max-model-len 8192 \
  --no-enforce-eager \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm \
  --async-scheduling \
  --seed 0
```

For native vLLM comparison on the same 4 GPUs, launch with `VLLM_PLUGINS="" vllm serve` and identical flags. Pass `--enforce-eager` for eager reference runs.

## How RLT Executes GLM-5.4

1. **Stage-first execution (`LoopGlmModel`)**: Reuses upstream `GlmLoopModel` layers directly, executing `PRELUDE` (26L), `CORE[0]` (28L), `CORE[1]` (28L), and `CODA` (24L) as independent scheduled operations. Between stages, `GlmLoopBatchState` / `GlmLoopSpanState` preserve the residual stream, cycle `beta` damp gates, and the 7 cycle-0 boundary DSA anchor Top-K rows (`slots 26, 30, 34, 38, 42, 46, 50` crossing `CORE[0] -> CORE[1]`; slots `26` and `82` are `'F'` so `PRELUDE -> CORE[0]` and `CORE[1] -> CODA` carry no anchor), while resetting `GlmLoopStepCache` and fused normed state at stage and capture boundaries.
2. **Stage CUDA Graphs (`GlmLoopGraphCapture` & `GlmLoopFullGraphMetadata`)**: Captures `408` per-op graphs (`51 FULL + 51 PIECEWISE` buckets across `1..512` tokens for all 4 stage variants). `GlmLoopFullGraphMetadata` recursively borrows persistent FlashMLA Sparse / DeepSeek V3.2 Indexer builder buffers, copies dynamic CUDA tensors, checks structural scalar invariants, and fails closed on unsupported fields (`prefill`, `shardq`, `fp8_extra_metadata`, `wrapper`).
3. **Non-RLT compatibility (`validate_rlt_runtime`)**: RLT-only runtime checks (`PP == 1`, no upstream `specialized_decode` fused decode boundaries) and anchor Top-K binding are deferred from `__init__` to `validate_rlt_runtime()` (invoked by `LoopModelRunner.load_model()` and RLT `forward()`), leaving non-RLT `vllm serve` users unaffected when `vllm-rlt` is installed.

## Same-4-GPU Paired H20-3e Qualification (`TP4+EP4`)

Both arms ran sequentially on the **exact same 4 H20-3e GPU UUIDs** (`vllm-sgp-h20-05`) with frozen ShareGPT prompts (`sharegpt-256-vllm.json`, 252 entries from `sharegpt-ouro-256.json`, SHA-256 `b580e2d586619a85931a3aece74cb70e78fa9c3a0b27c9953abd8b09fa3d26d1`), `temperature=0`, `seed=0`, `num_warmups=8`, reporting the median of 3 measured waves per workload.

Ratio conventions: **`B/A` (Output tok/s)** = `RLT / Native` (`> 1.000` favors RLT); **TTFT / TPOT ratios** = `Native / RLT` (`> 1.000` means lower RLT latency).

`408` per-op graphs (`2.35 GiB` CG vs `2.13 GiB` Native), `0` failed requests, `0` preemptions, `0` logged fallbacks.

| Workload | Native tok/s | RLT tok/s | B/A tok/s | TTFT P50 (Nat / RLT ms, ratio) | TTFT P95 (Nat / RLT ms, ratio) | TPOT P50 (Nat / RLT ms, ratio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1` (128/128, C=1) | 46.52 | 46.39 | `0.997` | `79.5 / 79.1` (`1.005×`) | `80.4 / 80.3` (`1.002×`) | `21.07 / 21.11` (`0.998×`) |
| `W2` (128/128, C=32) | 612.47 | 616.82 | `1.007` | `906.1 / 895.0` (`1.012×`) | `923.3 / 911.0` (`1.014×`) | `45.46 / 45.24` (`1.005×`) |
| `W3` (4096/128, C=1) | 23.42 | 23.39 | `0.999` | `1,034.2 / 1,035.9` (`0.998×`) | `1,040.2 / 1,043.1` (`0.997×`) | `34.90 / 34.94` (`0.999×`) |
| `W4` (4096/128, C=32) | 108.07 | 106.95 | `0.990` | `7,700.1 / 13,032.1` (`0.591×`) | `29,671.3 / 29,441.4` (`1.008×`) | `242.71 / 207.46` (`1.170×`) |
| `W5` (1024/512, C=8) | 203.64 | 203.33 | `0.998` | `1,786.2 / 1,801.1` (`0.992×`) | `1,828.8 / 1,812.4` (`1.009×`) | `36.10 / 36.18` (`0.998×`) |
| `W6` (ShareGPT, C=8) | 231.45 | 224.77 | `0.971` | `366.9 / 201.0` (`1.825×`) | `687.9 / 474.7` (`1.449×`) | `33.79 / 34.34` (`0.984×`) |
| `W7` (ShareGPT, C=32) | 532.93 | 536.95 | `1.008` | `727.0 / 706.8` (`1.029×`) | `1,127.6 / 1,220.3` (`0.924×`) | `57.44 / 56.81` (`1.011×`) |
| `W2_C64` (128/128, C=64) | 900.75 | 904.19 | `1.004` | `1,646.1 / 1,645.6` (`1.000×`) | `1,654.9 / 1,650.7` (`1.003×`) | `58.65 / 58.55` (`1.002×`) |
| `W7_C64` (ShareGPT, C=64) | 852.05 | 852.16 | `1.000` | `1,316.0 / 1,354.6` (`0.972×`) | `1,927.5 / 1,881.4` (`1.025×`) | `71.35 / 71.41` (`0.999×`) |

- **Known long-prefill trade-off (`W4`)**: On `W4` (4096-token prompts at `C=32`), RLT trades median TTFT (`13.03 s` vs `7.70 s`, `0.591×`) for lower median TPOT (`207.5 ms` vs `242.7 ms`, `1.170×`) with near-identical throughput (`0.990×`) and P95 TTFT (`1.008×`). Root-cause attribution and scheduler tuning for long-prefill admission are tracked as follow-up work.

### Kineto GPU Profile (`TP4+EP4`, `W2 C=32`, `vllm-sgp-h20-02`)

Paired on the same 4 GPU UUIDs (`wall 1,834.0 ms` RLT vs `1,834.9 ms` Native; GPU busy `96.71%` RLT vs `97.73%` Native):

- **`gemm_moe_linear + other_kernel` (dominated by Humming W4A8 MoE, DeepGEMM FP8 linear, and activation quantization kernels)**: `69.3%` RLT vs `68.5%` Native of GPU kernel time.
- **TP4 AllReduce / Lamport RMSNorm (`comm_tp_ep_nccl`)**: `17.59%` RLT (`350.4 ms`) vs `18.36%` Native (`370.4 ms`).
- **All 106L Sparse MLA attention (`mla_sparse_attn`)**: `5.90%` (`117.6 ms` RLT vs `119.1 ms` Native); **`later_cycle_merge_banks`**: `0.14%–0.15%` (`2.87–2.93 ms`).

## Accuracy, Parity, and Preemption

| Check | Layout / Mode | Native vLLM | vLLM-RLT | Notes |
| --- | --- | --- | --- | --- |
| Frozen `GSM8K-256` (`C=32`) | `TP4+EP4` CG | `236/256` (`92.19%`) strict / `239/256` (`93.36%`) flex | **`236/256` (`92.19%`)** strict (`0.00 pp`) / `237/256` (`92.58%`) flex | `244/256` identical per-question rows |
| 16-prompt first-token parity | `TP4+EP4` eager | Baseline | **`16/16` top-1** (`mean |Δlogp| = 0.048`) | See SM90a note below |
| Forced mid-decode preemption | `TP4+EP4` eager (`1.5 GiB` KV cap) | — | **`vllm:num_preemptions_total = 2.0`**, `12/12` burst-1 completions & `12/12` burst-2 survivors (2 intentional aborts) | `5/5` identical top-5 rank on preempted reference req |

> [!NOTE]
> **SM90a non-batch-invariant greedy drift**: On H20-3e (SM90a), `VLLM_BATCH_INVARIANT=1` is rejected at startup in **both** native vLLM and vLLM-RLT because upstream `FlashMLASparseBackend.supports_batch_invariance()` requires SM100. Without batch invariance, native vLLM itself exhibits small floating-point logprob jitter across waves and batches. Do not expect bit-identical token streams across independent concurrent waves on SM90a.

## Multimodal Serving (Image, Rust Frontend, Eager)

GLM-5.4 multimodal requests require vLLM's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) to preprocess images into `mm_features` and `MRoPE` inputs before `EngineCore`. `vllm-rlt` reuses upstream `vllm-rs` directly, schedules vision encoding transactionally on `PRELUDE` via `LoopEncoderPlanner`, and releases encoder cache entries only after the final `CODA` span covering each multimodal item commits.

### Verified Multimodal Launch Command (`TP4+EP4`, Eager)

```bash
VLLM_USE_RUST_FRONTEND=1 \
VLLM_ENGINE_READY_TIMEOUT_S=1200 \
VLLM_PLUGINS=rlt \
vllm-rlt serve /path/to/GLM-5.4-Hopper-W4A8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --max-model-len 4096 \
  --max-num-batched-tokens 2048 \
  --limit-mm-per-prompt '{"image":2,"video":0}' \
  --enforce-eager \
  --no-enable-prefix-caching \
  --generation-config vllm \
  --async-scheduling \
  --seed 0
```

> [!TIP]
> On 4× H20-3e cold start with multimodal enabled, weight loading plus vision-encoder/KV profiling can take ~600–610 s, exceeding `vllm-rs`'s default 600 s ready timeout. Set `VLLM_ENGINE_READY_TIMEOUT_S=1200` on cold starts (warm cache starts in ~270 s).

### Same-4-GPU Multimodal Qualification (`TP4+EP4`, Eager)

Verified sequentially on the same 4 H20-3e GPU UUIDs against `VLLM_PLUGINS="" vllm serve` (`GLM-5.4-Hopper-W4A8`, `VLLM_USE_RUST_FRONTEND=1`, `--enforce-eager`, `--async-scheduling`, `temperature=0`, `seed=0`, `0` server tracebacks across all arms):

| Gate | Scope | Result |
| --- | --- | --- |
| Render & Text | `vllm-rs` render + text-only chat with MM enabled | `2/2` exact match (`\|Δlogp0\| <= 0.0016`) |
| Single & Multi-Image | 3 resolutions (`224²`, `280×196`, `336²`), `[A, B]` vs `[B, A]` order sensitivity, repeated `[A, A]`, cross-request reuse | `7/7` first-token match (`\|Δlogp0\| = 0.0001–0.0093` on distinct scenes), exact visual descriptions |
| Concurrent Mixed | `C=8` concurrent text + image + 2-image batch | `8/8` succeeded, `7/8` top-1 match, `8/8` in Native top-5 |
| Cross-Step Chunked MM | `--max-num-batched-tokens 40 --max-num-seqs 16` splitting right inside image placeholders `[11, 75)` | `4/4` first-token match vs unsplit RLT, zero encoder leaks or duplicate encoding |
| Tight-KV & Mid-Flight Abort | `1.0 GiB` KV (`99.4%` peak, `preemptions: 0 -> 1` replayed to completion) and `512 MiB` KV (`100.0%` peak, active image abort mid-prefill, `10/10` survivors, `7/7` image visual pass) | Clean recovery to `running=0, waiting=0` and exact post-burst image reference |

## Supported Scope and Limitations

- **Supported**:
  - Text-only serving (`--limit-mm-per-prompt '{"image":0,"video":0}'`) on NVIDIA CUDA (`TP4+EP4`, `DP=1`, `PP=1`) with eager or `FULL_AND_PIECEWISE` stage CUDA Graphs, `--async-scheduling`, and `--no-enable-prefix-caching`.
  - Phase-1 image multimodal serving (`VLLM_USE_RUST_FRONTEND=1`, `--limit-mm-per-prompt '{"image":N,"video":0}'`) on `TP4+EP4` (`DP=1`, `PP=1`) in eager mode (`--enforce-eager`), including cross-step mid-image chunked prefill, `--async-scheduling`, tight-KV admission/preemption, and mid-flight cancellation.
  - Fixed depth (`loop_cycles=2`); preemption and mid-flight cancellation recovery.
- **Explicitly rejected or unsupported**:
  - `data_parallel_size > 1` (rejected at RLT worker startup by `LoopModelRunner`; `DP4+EP4` global stage lockstep is planned in a follow-up PR), `pipeline_parallel_size > 1`, and upstream `specialized_decode` fused decode boundaries (rejected on RLT startup via `validate_rlt_runtime()` / `LoopGlmModel.forward()` without affecting non-RLT `vllm serve`).
  - Multimodal stage CUDA Graphs (when multimodal inputs are enabled, `GlmLoopGraphCapture` disables stage graph capture and falls back to eager; MRoPE multimodal CUDA graphs and video/DP multimodal serving are tracked as follow-up work).
  - FP8 KV cache `FULL` graphs (`fp8_extra_metadata` fails closed), `shardq` (`FULL` fails closed), and RLT + MTP3 speculative decoding.
  - Ascend NPU support for GLM-5.4 remains open.
