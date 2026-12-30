# GLM-5.4 on CUDA

GLM-5.4 (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`) is a recurrent sparse-MLA MoE model with 26 Prelude layers, 28 shared Core layers executed for 2 cycles, and 24 Coda layers (`106` effective layers from `78` physical layers). vLLM-RLT executes GLM-5.4 one stage per forward (`PRELUDE -> CORE[0] -> CORE[1] -> CODA`) with per-operation `FULL_AND_PIECEWISE` stage CUDA Graphs on `TP4+EP4` / `TP8+EP8` and 2-layer global stage lockstep on `DP4+EP4` / `DP8+EP8` (verified across `8×H20-3e` official Block-128 FP8 with `DP8+EP8` `--kv-cache-dtype fp8_ds_mla` and `TP8+EP8` BF16/`fp8_ds_mla` KV, and `4×H20-3e` W4A8 with default `auto` KV).

This recipe covers **8× NVIDIA H20-3e official Block-128 FP8** (`zai-org/GLM-5.4-FP8`) and **4× NVIDIA H20-3e Hopper W4A8** (`canada-quant/GLM-5.4-Hopper-W4A8`) text-only serving plus Phase-1 image multimodal serving on `TP4+EP4` in eager mode via vLLM's Rust frontend, verified launch commands, matched-KV paired qualification results, bit-exact numerical parity, paired `ops-only` + `full` Kineto source-level attribution, accuracy/preemption evidence, and known scope boundaries. [Getting Started](../getting-started.md)

## Model Overview

| Property | Official Block-128 FP8 (`8×H20-3e`) | Hopper W4A8 (`4×H20-3e`) |
| --- | --- | --- |
| Qualified checkpoint | [`zai-org/GLM-5.4-FP8`](https://huggingface.co/zai-org/GLM-5.4-FP8/tree/8821d1de13c36c09d7eb89c3b5c95dc6d24599cd) | [`canada-quant/GLM-5.4-Hopper-W4A8`](https://huggingface.co/canada-quant/GLM-5.4-Hopper-W4A8/tree/1fa7c4cb72cd8c593a87e0d2e9d8cd15a4206906) |
| Checkpoint revision | `8821d1de13c36c09d7eb89c3b5c95dc6d24599cd` (`142` shards, `704.99 GiB`) | `1fa7c4cb72cd8c593a87e0d2e9d8cd15a4206906` (`293` files, `388.42 GiB`) |
| Architecture | `GlmLoopForConditionalGeneration` (`glm_loop_text`) | Same (`glm_loop_text`) |
| Layer layout | `26` Prelude + `28 × 2` Core + `24` Coda (`78` physical / `106` effective layers) | Same (`78` physical / `106` effective layers) |
| Loop depth | Fixed (`loop_cycles=2`; no learned early exit or per-request variable depth) | Same (`loop_cycles=2`) |
| Attention | `106` slots `FLASHMLA_SPARSE` (`index_topk=2048`) + `21` `DEEPSEEK_V32_INDEXER` (`BLNHC`, `fp8_ds_mla` or BF16 KV) | Same (default `auto` KV) |
| Later-cycle KV policy | `loop_kv_cache_swa=True`, `loop_swa_window=128` (78L Full MLA + 21L Indexer K + 28L SWA-128 MLA) | Same |
| MoE | `75` physical MoE layers (`256` experts, `8` active), `FlashInferExperts` Block-128 FP8 (`float8_e4m3fn × float8_e4m3fn`) | Humming W4A8 (`float4e2m1 × float8_e4m3fn`) |
| Linear | `489` `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` + `21` `DequantLinearMethod` + `119` BF16 unquantized | `510` FP8 block-scaled DeepGEMM + `119` BF16 unquantized |

## Software and Hardware

| Component | Official FP8 (`8×H20-3e`) | Hopper W4A8 (`4×H20-3e`) |
| --- | --- | --- |
| Hardware | `8 × NVIDIA H20-3e` (`140.4 GiB` HBM3e / GPU, SM90a, driver `580.105.08`) | `4 × NVIDIA H20-3e` (`140.4 GiB` HBM3e / GPU, SM90a) |
| Container image | `docker://vllm/vllm-openai:glm54` (`sha256:d8f9034630ce33c80c8891e013ef340401b6ccee274a5357ed6896f82bbd98e0`) | `docker://vllm/vllm-openai:glm54` |
| vLLM version | `0.17.2rc1.dev11545+gd523fb57c.d20261224` (Block-128 FP8 support) | `0.1.dev26450+g3f71d086c` (`3f71d086c0cc738fdf319daf211d961b1b7f9c48`) |
| Runtime stack | `Python 3.14`, `torch 2.14.0+cu130`, `CUDA 13.0`, `triton 3.8.0`, `flashinfer-python` | `Python 3.14.11`, `torch 2.14.0+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.24.1`, `compressed-tensors 0.20.1`, `flashinfer-python 0.7.6.post1` |
| Plugin install | `CUDA_HOME=/nonexistent pip install --no-deps --no-build-isolation -e .` inside the container | Same |

## Quick Start

### Official FP8 — `DP8+EP8` + `fp8_ds_mla` (recommended for 8×H20-3e high-concurrency serving)

```bash
VLLM_ENGINE_READY_TIMEOUT_S=2400 vllm-rlt serve /path/to/GLM-5.4-FP8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 8000 \
  --data-parallel-size 8 --enable-expert-parallel \
  --api-server-count 1 \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype fp8_ds_mla \
  --kv-cache-memory-bytes 8589934592 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,28,32,36,40,48,56,64,72,80,88,96,104,112,120,128,144,160,176,192,208,224,240,256,288,320,352,384,416,448,512]}' \
  --no-enforce-eager \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm \
  --async-scheduling \
  --seed 0
```

> [!TIP]
> - On a cold FlashInfer JIT cache, compiling `fused_moe_90_h20_prebuilt_d` plus loading `705 GiB` of weights (`108.01 GiB/GPU` under `DP8+EP8`) exceeds vLLM's default `600 s` ready timeout. Set `VLLM_ENGINE_READY_TIMEOUT_S=2400` on first startup.
> - `--kv-cache-memory-bytes 8589934592` (`8.0 GiB/rank` = `19,904` blocks = `104,521` KV tokens/rank, `836,168` total) enforces exact cross-arm KV parity between Native and RLT while leaving generous HBM headroom on `140.4 GiB` H20-3e; in production, `--gpu-memory-utilization 0.92` may be used instead.
> - Use `--api-server-count 1` and the symmetric 48-size dense ladder (`384` shared DP per-op graphs: `48 FULL + 48 PIECEWISE × 4 stages`) to eliminate `5 -> 8` / `9 -> 16` capture padding jumps (note: `W2_C64` still exhibited per-rep bimodal variance in `P1-A` even under `API=1`).

### Official FP8 — `TP8+EP8` + `fp8_ds_mla` (lowest single-stream / 4K-context decode latency on 8×H20-3e)

```bash
VLLM_ENGINE_READY_TIMEOUT_S=2400 vllm-rlt serve /path/to/GLM-5.4-FP8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --attention-backend FLASHMLA_SPARSE \
  --kv-cache-dtype fp8_ds_mla \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --no-enforce-eager \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm \
  --async-scheduling \
  --seed 0
```

### Hopper W4A8 — `TP4+EP4` (4×H20-3e lowest single-request latency & balanced `C=1..64`)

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

### `DP4+EP4` (high-concurrency serving up to `C=128` & improved tail TTFT)

```bash
vllm-rlt serve /path/to/GLM-5.4-Hopper-W4A8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 8000 \
  --data-parallel-size 4 --enable-expert-parallel \
  --api-server-count 1 \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --no-enforce-eager \
  --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm \
  --async-scheduling \
  --seed 0
```

> [!TIP]
> On `DP4+EP4`, **leave `--gpu-memory-utilization` unset** so upstream `extensible_kv_cache` can claim available HBM (`~15.45 GiB/GPU` / `117,544` tokens per rank = `470,176` tokens total under CUDA Graphs; `18.98 GiB/GPU` / `577,724` tokens total eager). Setting `--gpu-memory-utilization 0.92` holds back `~7.8 GiB/GPU` and shrinks KV capacity to `7.92 GiB/GPU`.

For native vLLM comparison on the same 4 GPUs, launch with `VLLM_PLUGINS="" vllm serve` and identical flags. Pass `--enforce-eager` for eager reference runs.

## How RLT Executes GLM-5.4

1. **Stage-first execution (`LoopGlmModel`)**: Reuses upstream `GlmLoopModel` layers directly, executing `PRELUDE` (26L), `CORE[0]` (28L), `CORE[1]` (28L), and `CODA` (24L) as independent scheduled operations. Between stages, `GlmLoopBatchState` / `GlmLoopSpanState` preserve the residual stream, cycle `beta` damp gates, and the 7 cycle-0 boundary DSA anchor Top-K rows (`slots 26, 30, 34, 38, 42, 46, 50` crossing `CORE[0] -> CORE[1]`; slots `26` and `82` are `'F'` so `PRELUDE -> CORE[0]` and `CORE[1] -> CODA` carry no anchor), while resetting `GlmLoopStepCache` and fused normed state at stage and capture boundaries.
2. **Stage CUDA Graphs (`GlmLoopGraphCapture` & shared `_FullGraphMetadata`)**: Captures `384` per-op graphs on the Dense-48 ladder (`48 FULL + 48 PIECEWISE × 4` stages) or `408` on the default 51-size ladder. `GlmLoopGraphCapture` declares GLM's persistent FlashMLA Sparse / DeepSeek V3.2 Indexer builder buffers and delegates recursive FULL metadata binding to shared `_FullGraphMetadata`, borrowing persistent buffers, copying dynamic CUDA tensors, isolating lazy-init `fp8_ds_mla` `FlashMLASchedMeta` handles and `bank_scheduler_metadata` / `chunk_scheduler_metadata` dicts across both mixed-batch (`TP`) and separate P/D (`DP`) modes, warming up `FULL` entries under `CUDAGraphMode.FULL` before capture, checking structural scalar invariants (`decode_query_len`, `fp8_use_mixed_batch`, etc.), and failing closed on unsupported fields (`prefill`, `shardq`, `wrapper`, non-empty live scheduler dicts, or opaque nested objects).
3. **Non-RLT compatibility (`validate_rlt_runtime`)**: RLT-only runtime checks (`PP == 1`, no upstream `specialized_decode` fused decode boundaries) and anchor Top-K binding are deferred from `__init__` to `validate_rlt_runtime()` (invoked by `LoopModelRunner.load_model()` and RLT `forward()`), leaving non-RLT `vllm serve` users unaffected when `vllm-rlt` is installed.
4. **`DP4+EP4` / `DP8+EP8` 2-Layer Global Stage Lockstep**:
   - **Layer 1 (Scheduler agreement)**: `vllm_rlt/compat/dp_patch.py` binds `DPStageCoordinator` directly to `DPEngineCoreProc.dp_group` (zero extra Gloo groups). Every active step performs one 6-int32 CPU all-reduce (`[aged_p, aged_c, aged_d, pref_p, pref_c, pref_d]`) so all DP ranks execute the exact same stage (`PRELUDE`, `CORE`, or `CODA`). Different DP ranks may execute `CORE[0]` and `CORE[1]` concurrently because both traverse the same 28 shared MoE EP collectives; idle or stage-mismatched ranks run aligned `execute_dp_dummy_batch` steps (skipping all 7 DSA indexers on `CORE` dummies while writing zero KV/loop state).
   - **Layer 2 (DP CUDA Graph sync)**: `coordinate_dp_graphs` intersects capture inventories across all DP ranks and fails closed on any veto or mode mismatch. `LoopDPCudaGraphProxy` plugs into upstream `dispatch_cg_and_sync_dp` as a pure function of synced token counts and `uniform_token_count`, synchronizing `FULL`/`PIECEWISE`/`NONE` mode and padded token widths across active, 1-token chunked-prefill-tail, and dummy ranks.
5. **FCFS running-first scheduling (`prefer_running_core=True`) & shared async lookahead**: GLM-5.4 enables `prefer_running_core=True` in `vllm_rlt/models/glm_loop/layout.py` and uses `LoopAsyncScheduler`'s shared fixed-depth async lookahead, matching native vLLM FCFS order and overlapping final prefill `CODA` sampling with first-decode `PRELUDE`. Unadmitted `WAITING` prompts are excluded from `AGING_SUBMIT` and from DP aged stage votes in `_dp_stage_proposal()`, preventing bursts of long chunked prompts (`W4`) from flood-admitting ahead of in-flight `RUNNING` tails and ready `CODA`, while `stalled_ops` resets cleanly whenever all ranks cast a zero vote.

## Same-8-GPU Official FP8 Qualification (`zai-org/GLM-5.4-FP8`, `DP8+EP8` + `fp8_ds_mla`)

All official FP8 `DP8+EP8` comparisons ran `vllm-rlt serve` vs `VLLM_PLUGINS="" vllm serve` with identical `--kv-cache-memory-bytes 8589934592` (`19,904` blocks = `104,521` KV tokens/rank across all 8 ranks, `836,168` total), Dense-48 `FULL_AND_PIECEWISE` stage graphs (`384` per-op graphs/rank), `--api-server-count 1`, `--async-scheduling`, `temperature=0`, `seed=0`, `num_warmups=8`, `0` failed requests, `0` preemptions, and `0` logged fallbacks (`Traceback=0`). ShareGPT workloads use frozen `sharegpt-glm54-256.jsonl` (256 prompts, `54,955` total prompt tokens, SHA-256 `e8dcbe04...`).

Ratio conventions: **`B/A` (Output tok/s)** = `RLT / Native` (`> 1.000` favors RLT); **TTFT / TPOT ratios** = `Native / RLT` (`> 1.000` means lower RLT latency). All ratios report medians across 3 repetitions.

### Core `#236` Full-Scale Matrix (`8×H20-3e`, exact matched `8.0 GiB/rank` KV)

`W1_N64`, `W2_REV`, `W4_REV`, `W5_N64`, `W6_N256`, and `W7_N256` were paired in reverse order (`RLT -> Native`) on `vllm-sgp-h20-02` (`P1-B`, pre-rebase commit `1340fe1`); `W3_N64` was paired in `Native -> RLT` order on `vllm-sgp-h20-04` (`P1-A`/`P1-A2`, commit `1340fe1`). All 7 displayed full-scale workloads pass all 5 gates (`>= 0.95`) — note that formal RFC `#302` Phase 1 acceptance remains separately tracked because earlier `P1-A` small-N / cross-job runs had borderline points (`W2` `TTFT50=0.861`, `W4` `TPOT50=0.944`, `W6_N64` `TPOT95=0.938`, `W7_N64` `Tput=0.978`):

| Workload | Native tok/s | RLT tok/s | B/A tok/s | TTFT P50 (Nat / RLT ms, ratio) | TTFT P95 (Nat / RLT ms, ratio) | TPOT P50 (Nat / RLT ms, ratio) | TPOT P95 (Nat / RLT ms, ratio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1_N64` (128/128, C=1, N=64) | 38.49 | 37.80 | `0.982` | `225.2 / 196.7` (**`1.145×`**) | `228.7 / 201.3` (**`1.136×`**) | `24.45 / 25.11` (`0.974×`) | `24.51 / 25.17` (`0.974×`) |
| `W2_REV` (128/128, C=32, N=64) | 585.41 | **605.58** | **`1.034`** | `849.4 / 865.0` (`0.982×`) | `1,131.3 / 885.5` (**`1.278×`**) | `48.93 / 46.90` (**`1.043×`**) | `51.64 / 50.02` (**`1.032×`**) |
| `W3_N64` (4096/128, C=1, N=64) | 23.39 | 23.25 | `0.994` | `2,379.8 / 2,307.8` (`1.031×`) | `2,402.9 / 2,324.3` (`1.034×`) | `24.40 / 25.16` (`0.970×`) | `24.48 / 25.23` (`0.970×`) |
| `W4_REV` (4096/128, C=32, N=64) | 165.07 | **178.51** | **`1.081`** | `9,948.6 / 8,510.6` (**`1.169×`**) | `18,804.4 / 17,451.4` (**`1.078×`**) | `116.96 / 112.48` (**`1.040×`**) | `147.88 / 144.51` (**`1.023×`**) |
| `W5_N64` (1024/512, C=8, N=64) | 233.27 | **236.26** | **`1.013`** | `1,573.7 / 1,185.3` (**`1.328×`**) | `1,586.2 / 1,206.3` (**`1.315×`**) | `31.40 / 31.61` (`0.993×`) | `33.22 / 31.97` (**`1.039×`**) |
| `W6_N256` (ShareGPT, C=8, N=256) | 227.68 | 221.59 | `0.973` | `287.0 / 199.2` (**`1.441×`**) | `1,103.6 / 677.4` (**`1.629×`**) | `33.86 / 34.87` (`0.971×`) | `36.58 / 37.53` (`0.975×`) |
| `W7_N256` (ShareGPT, C=32, N=256) | 509.47 | **515.45** | **`1.012`** | `1,161.1 / 988.0` (**`1.175×`**) | `1,669.2 / 1,601.3` (**`1.042×`**) | `60.24 / 59.46` (**`1.013×`**) | `66.44 / 66.14` (**`1.005×`**) |

Post-rebase verification on the rebased `#310` shared `_FullGraphMetadata` commit `585f1c1` (`P1-C`, `vllm-sgp-h20-02`, `RLT -> Native`) confirmed: `W6_N64` (3×: `0.980×` tok/s, `1.752×` TTFT50, `1.612×` TTFT95, `0.989×` TPOT50, `0.960×` TPOT95 — 5/5 pass), `W7_N64` (3×: `555.90` vs `539.84 tok/s` = `1.030×`, `1.072×` TTFT50, `1.046×` TPOT50, `1.081×` TPOT95, while `TTFT95` missed at `0.708×` [`1,641.5` vs `2,318.9 ms`] on this 64-request slice; hypothesized to stem from short prompts queueing behind the single `3,697`-token prompt on the same DP rank, not isolated by per-rank traces), plus single-repetition (`1×`) post-rebase parity smokes on `W2` (`625.20` vs `569.81 tok/s` = `1.097×`) and `W4` (`178.87` vs `165.29 tok/s` = `1.082×`).

### Concurrency Sweep (`DP8+EP8`, `C=4..256`, exact matched `8.0 GiB/rank` KV, `P1-A`/`P1-A2` commit `1340fe1`, `vllm-sgp-h20-04`)

All 7 displayed sweep points beat Native on throughput and pass all 5 gates (`>= 0.95`):

| Workload | Native tok/s | RLT tok/s | B/A tok/s | TTFT P50 ratio | TTFT P95 ratio | TPOT P50 ratio | TPOT P95 ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W3_C4` (4096/128, C=4, N=8) | 64.90 | **72.45** | **`1.116`** | `1.064×` | **`1.255×`** | **`1.163×`** | **`1.344×`** |
| `W3_C16` (4096/128, C=16, N=32) | 137.15 | **147.39** | **`1.075`** | `1.021×` | **`1.126×`** | **`1.118×`** | **`1.085×`** |
| `W2_C8` (128/128, C=8, N=32) | 233.65 | **238.39** | **`1.020`** | **`1.450×`** | **`1.478×`** | `0.994×` | `1.030×` |
| `W2_C16` (128/128, C=16, N=64) | 374.35 | **411.09** | **`1.098`** | **`1.271×`** | **`1.818×`** | **`1.091×`** | **`1.112×`** |
| `W2_C64` (128/128, C=64, N=128) | 594.37 | **603.85** | **`1.016`** | `1.038×` | **`1.191×`** | `1.024×` | `0.978×` |
| `W2_C128` (128/128, C=128, N=256) | 809.43 | **816.21** | **`1.008`** | `0.958×` | **`1.361×`** | `0.994×` | `1.012×` |
| `W2_C256` (128/128, C=256, N=512)\* | 1,272.76 | **1,278.12** | **`1.004`** | **`1.124×`** | **`1.136×`** | `1.005×` | `1.049×` |

*\*`W2_C256` random BPE round-trip produced `65,539` input tokens (`+3` on request #467) symmetrically across all 6 Native/RLT reps (`65,536` output tokens, `0` failures); the exact-length job validator flagged all 6 reps (`38380 final_rc=1`).*

### Paired `ops-only` + `full` Kineto Source Attribution (`DP8+EP8` FP8, `P1-C` commit `585f1c1`, `8/8` ranks)

Captured on `vllm-sgp-h20-02` across 4 targeted event-driven windows (`ops-only`: `record_shapes=False, profile_memory=False, with_stack=False`; `full`: all three `True`; all 16 sessions verified `8/8` ranks):

- **Runtime `FULL` graph verification (`w3_c32_w2_decode_ops` & `w1_c8_decode_ops`)**: All 8 DP ranks capture `384` per-op graphs (`FULL=(1..512)`, `PIECEWISE=(1..512)`). On `w3_c32_w2_decode_ops`, all 8 ranks replay `15` `cudaGraphLaunch` calls (`3.75` stage-equivalent cycles) vs Native's `6` monolithic launches (`6` cycles), with `0` model-layer eager fallback (`~7.5–8` small post-graph sampling/prep kernels per token on both arms) and `parallel_graph.py:312 run_fullgraph` confirmed in `full` Python stacks. On `w1_c8_decode_ops`, RLT recorded `[16, 15, 16, 16, 15, 15, 15, 16]` `cudaGraphLaunch` calls across ranks `DP0..7`.
- **Steady-decode dispatch overhead (`w1_c8_decode_ops`, indicative)**: Native executes `29.19 ms/tok` (`26.17 ms` GPU busy including EP/NCCL = `89.66%` + `3.02 ms` host/launch idle across all 8 ranks). On RLT, ranks `DP1/4/5/6` (which stopped cleanly without an inter-wave pause) executed `15` stage graphs (`3.75` stage-equivalent cycles) in `111.56 ms` median (`29.75 ms/tok`: `26.41 ms` GPU busy = `88.78%` + `3.34 ms` idle), whereas `DP0/2/3/7` included a `~1.69 s` inter-wave idle gap (`~1.806 s` window, bringing the unfiltered 8-rank median busy ratio to `46.88%`). On the clean 4-rank subset, the `+0.56 ms/tok` (`+1.9%`) delta (`+0.32 ms/tok` idle + `+0.24 ms/tok` GPU busy) is directionally consistent with unprofiled `W1_N64` (`0.982×`) and `W6_N64/N256` (`0.980×`/`0.973×`).
- **`C=32 W2` steady decode (`w3_c32_w2_decode_ops`, all 8 ranks clean)**: GPU busy time (including EP/NCCL collectives) per stage-equivalent token is nearly identical (`33.07 ms/tok` RLT vs `33.04 ms/tok` Native; `gemm_moe_linear 69.8%` vs `70.2%`, `comm_tp_ep_nccl 20.4%` vs `19.9%`, `gaps > 1 ms = 0.00 ms`), while 4-stage dispatch adds `+0.37 ms/tok` idle/launch overhead (`+0.40 ms/tok` total: `36.27` vs `35.87 ms/tok`, `+1.1%`). End-to-end `W2` still improves (`+3.4%` in 3× `W2_REV`, `+9.7%` in 1× `W2_SMOKE`), consistent with reduced prefill/decode wave stalls under 4-stage DP lockstep and async prefill-to-decode lookahead.
- **`C=32 W4` mixed prefill/decode transition (`w2_c32_w4_mixed_ops` & `_full`)**: In unprofiled `W4_REV`, nearly the entire `-3.74 s` wall-time advantage accumulates before the last request's first token (`40.30 s` RLT vs `44.10 s` Native; post-TTFT decode is flat at `45.2` vs `45.0 ms` median ITL). Both arms stay `99.6%–99.8%` GPU busy (`cg=0`, `2048`-token chunked prefill). In the `full` window, rank-0 inclusive `execute_model` (`n=2` calls each) was `1,895 ms`/call for Native's monolithic 106-layer step vs `561 ms`/call for RLT's 24–28-layer stage quantum (not directly comparable per completed token, as one RLT call executes one stage rather than all 4 stages). In `ops-only`, RLT's `comm_tp_ep_nccl` kernel share is `-2.0 pp` lower (`30.2%` vs `32.2%`) and `gemm_moe_linear` share is `+3.2 pp` higher (`47.9%` vs `44.7%`), indicative of tighter cross-rank stage alignment.
- **Request turnover (`w4_c8_turnover_ops`, indicative)**: Mixing 4 new `1024`-token arrivals with 4 active decodes pushes `comm_tp_ep_nccl` to `42.7%–43.1%` on both arms; RLT's finer stage boundaries coincide with `1.44×–1.75×` lower `W6` P50/P95 TTFT.

## Same-4-GPU Paired H20-3e Qualification (W4A8)

All paired comparisons ran both arms sequentially on the **exact same 4 H20-3e GPU UUIDs** with frozen ShareGPT prompts (`sharegpt-256-vllm.json`, 252 entries from `sharegpt-ouro-256.json`, SHA-256 `b580e2d586619a85931a3aece74cb70e78fa9c3a0b27c9953abd8b09fa3d26d1`), `temperature=0`, `seed=0`, `num_warmups=8`, reporting the median of 3 measured waves per workload.

Ratio conventions: **`B/A` (Output tok/s)** = `RLT / Native` (`> 1.000` favors RLT); **TTFT / TPOT ratios** = `Native / RLT` (`> 1.000` means lower RLT latency).

### `DP4+EP4` Paired A/B (`FULL_AND_PIECEWISE`, `vllm-sgp-h20-02`)

`408` per-op graphs × 4 DP ranks (`3.49–3.50 GiB` CG vs `3.19 GiB` Native; `117,544` vs `119,855` KV tokens/rank). `740,514` vs `740,418` total server `vllm:generation_tokens_total` across all 4 engines (covering warmups, GSM8K-256, and all benchmark waves), `0` failed requests, `0` preemptions, `0` logged fallbacks.

| Workload | Native tok/s | RLT tok/s | B/A tok/s | TTFT P50 (Nat / RLT ms, ratio) | TTFT P95 (Nat / RLT ms, ratio) | TPOT P50 (Nat / RLT ms, ratio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1` (128/128, C=1) | 37.31 | 36.32 | `0.974` | `148.1 / 118.0` (**`1.255×`**) | `152.9 / 119.9` (**`1.276×`**) | `25.94 / 26.86` (`0.966×`) |
| `W2` (128/128, C=32) | 567.36 | 570.19 | **`1.005`** | `873.0 / 850.3` (`1.027×`) | `982.0 / 887.2` (**`1.107×`**) | `50.42 / 50.31` (`1.002×`) |
| `W3` (4096/128, C=1) | 17.05 | 17.09 | **`1.002`** | `2,345.9 / 2,261.7` (`1.037×`) | `2,355.7 / 2,268.2` (`1.039×`) | `40.99 / 41.24` (`0.994×`) |
| `W4` (4096/128, C=32) | 121.75 | 112.24 | `0.922` | `8,063.4 / 12,674.3` (`0.636×`) | `25,974.1 / 27,604.7` (`0.941×`) | `199.73 / 171.72` (**`1.163×`**) |
| `W5` (1024/512, C=8) | 172.91 | 174.45 | **`1.009`** | `1,494.5 / 1,507.6` (`0.991×`) | `2,178.3 / 1,512.0` (**`1.441×`**) | `43.74 / 43.08` (`1.015×`) |
| `W6` (ShareGPT, C=8) | 194.27 | 190.03 | `0.978` | `346.3 / 252.7` (**`1.370×`**) | `770.8 / 548.0` (**`1.406×`**) | `39.88 / 40.50` (`0.985×`) |
| `W7` (ShareGPT, C=32) | 503.44 | 504.51 | **`1.002`** | `1,081.3 / 945.5` (**`1.144×`**) | `1,504.5 / 1,303.7` (**`1.154×`**) | `61.27 / 61.59` (`0.995×`) |
| **`W2_C64`** (128/128, C=64) | 844.17 | **893.82** | **`1.059`** | `1,338.0 / 1,440.0` (`0.929×`) | `2,113.3 / 1,448.1` (**`1.459×`**) | `64.71 / 61.14` (**`1.058×`**) |
| `W7_C64` (ShareGPT, C=64) | 798.85 | 801.75 | **`1.004`** | `1,092.8 / 1,192.3` (`0.917×`) | `2,058.6 / 1,861.7` (**`1.106×`**) | `75.37 / 76.23` (`0.989×`) |
| **`W2_C128`** (128/128, C=128) | 1,148.77 | **1,198.54** | **`1.043`** | `2,320.4 / 1,573.6` (**`1.475×`**) | `3,398.9 / 2,768.1` (**`1.228×`**) | `93.85 / 95.21` (`0.986×`) |

- **Where RLT wins**: Under high concurrency (`W2_C64 +5.9%`, `W2_C128 +4.3%`) and mixed arrival streams (`W1`, `W2`, `W5`, `W6`, `W7`), phase-locking 4 DP ranks in 24–28L stage quanta avoids forcing 3 decoding ranks out of `FULL` graphs across a monolithic 106-layer prefill step. P95 tail TTFT improves by `1.11×–1.46×` across `W1/W2/W5/W6/W7/W2_C64/W7_C64/W2_C128` (`1.47×` P50 TTFT on `W2_C128`; `W2_C64` and `W7_C64` trade slight P50 TTFT at `0.93×`/`0.92×` for stronger P95 tail and throughput).
- **Long-prefill `W4` (`prefer_running_core=True`)**: The `DP4+EP4` table above and `TP4+EP4` table below capture the initial pre-FCFS baseline (before `prefer_running_core=True` and the `_dp_stage_proposal` waiting-aging filter). Deterministic CPU replay on the real `LoopAsyncScheduler` + `DPStageCoordinator` showed the FCFS fix eliminating the `7.7 s` `W4` first-token cliff (`DP4` `W4` TTFT P50 `-46%`, `TP4` `W4` wave-1 median `-14%`) with `0.00%` delta on `W2` / `W2_C128` and `-9.7%` P95 TTFT on `DP4 W7`.

### `TP4+EP4` Paired A/B (`FULL_AND_PIECEWISE`, `vllm-sgp-h20-05`)

`408` per-op graphs (`2.35 GiB` CG vs `2.13 GiB` Native), `0` failed requests, `0` preemptions, `0` logged fallbacks.

| Workload | Native tok/s | RLT tok/s | B/A tok/s | TTFT P50 (Nat / RLT ms, ratio) | TTFT P95 (Nat / RLT ms, ratio) | TPOT P50 (Nat / RLT ms, ratio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `W1` (128/128, C=1) | 46.52 | 46.39 | `0.997` | `79.5 / 79.1` (`1.004×`) | `80.4 / 80.3` (`1.002×`) | `21.07 / 21.11` (`0.998×`) |
| `W2` (128/128, C=32) | 612.47 | 616.82 | `1.007` | `906.1 / 895.0` (`1.012×`) | `923.3 / 911.0` (`1.014×`) | `45.46 / 45.24` (`1.005×`) |
| `W3` (4096/128, C=1) | 23.42 | 23.39 | `0.999` | `1,034.2 / 1,035.9` (`0.998×`) | `1,040.2 / 1,043.1` (`0.997×`) | `34.90 / 34.94` (`0.999×`) |
| `W4` (4096/128, C=32) | 108.07 | 106.95 | `0.990` | `7,700.1 / 13,032.1` (`0.591×`) | `29,671.3 / 29,441.4` (`1.008×`) | `242.71 / 207.46` (`1.170×`) |
| `W5` (1024/512, C=8) | 203.64 | 203.33 | `0.998` | `1,786.2 / 1,801.1` (`0.992×`) | `1,828.8 / 1,812.4` (`1.009×`) | `36.10 / 36.18` (`0.998×`) |
| `W6` (ShareGPT, C=8) | 231.45 | 224.77 | `0.971` | `366.9 / 201.0` (`1.825×`) | `687.9 / 474.7` (`1.449×`) | `33.79 / 34.34` (`0.984×`) |
| `W7` (ShareGPT, C=32) | 532.93 | 536.95 | `1.008` | `727.0 / 706.8` (`1.029×`) | `1,127.6 / 1,220.3` (`0.924×`) | `57.44 / 56.81` (`1.011×`) |
| `W2_C64` (128/128, C=64) | 900.75 | 904.19 | `1.004` | `1,646.1 / 1,645.6` (`1.000×`) | `1,654.9 / 1,650.7` (`1.003×`) | `58.65 / 58.55` (`1.002×`) |
| `W7_C64` (ShareGPT, C=64) | 852.05 | 852.16 | `1.000` | `1,316.0 / 1,354.6` (`0.972×`) | `1,927.5 / 1,881.4` (`1.024×`) | `71.35 / 71.41` (`0.999×`) |

### Kineto GPU Profile (`TP4+EP4`, `W2 C=32`, `vllm-sgp-h20-02`)

Paired on the same 4 GPU UUIDs (`wall 1,834.0 ms` RLT vs `1,834.9 ms` Native; GPU busy `96.71%` RLT vs `97.73%` Native):

- **`gemm_moe_linear + other_kernel` (dominated by Humming W4A8 MoE, DeepGEMM FP8 linear, and activation quantization kernels)**: `69.3%` RLT vs `68.5%` Native of GPU kernel time.
- **TP4 AllReduce / Lamport RMSNorm (`comm_tp_ep_nccl`)**: `17.59%` RLT (`350.4 ms`) vs `18.36%` Native (`370.4 ms`); removing TP4 AllReduce under `DP4+EP4` reached `1,198.5 tok/s` at `C=128` (no matched `TP4` `C=128` run was measured).
- **All 106L Sparse MLA attention (`mla_sparse_attn`)**: `5.90%` (`117.6 ms` RLT vs `119.1 ms` Native); **`later_cycle_merge_banks`**: `0.14%–0.15%` (`2.87–2.93 ms`).

## Accuracy, Parity, and Preemption

| Check | Layout / Mode | Native vLLM | vLLM-RLT | Notes |
| --- | --- | --- | --- | --- |
| Official FP8 `GSM8K-256` (`C=32`, greedy) | `DP8+EP8` `fp8_ds_mla` CG | `235/256` (`91.80%`) strict / `234/256` (`91.41%`) flex (`91.97 s`) | **`237/256` (`92.58%`)** strict (`+0.78 pp`) / `237/256` (`92.58%`) flex (`90.99 s`) | Exact matched `8.0 GiB/rank` KV (`104,521` tok/rank) |
| Official FP8 real-weight stage parity | `TP8+EP8` FP8 direct model parity | Baseline | **`max_abs_diff = 0.00e+00`** (`exact_equal=True`, `0/630,784` Top-K mismatches) | `57,344` (`decode_4req_4tok_seeded_kv`) + `229,376` (`prefill_1req_16tok`) + `344,064` (`prefill_2req_24tok_poisoned`) |
| Official FP8 `DP8` mixed `2049`/`4097` tail + idle dummy probe | `DP8+EP8` `fp8_ds_mla` CG | — | **4/4 cases `finite`/`all_finite=True`**, `Traceback=0`, `mismatch_or_fail=0` | Post-rebase verified on `585f1c1` (`39679` exited `rc=1` solely on a summary-script key-name mismatch; all 4 probe cases passed) |
| Official FP8 `DP8` 32-token synthetic continuation probe | `DP8+EP8` `fp8_ds_mla` CG (`585f1c1`) | `8/8` completed (`32` tok) | **`8/8` completed (`32` tok), `1/8` exact 32-token match** vs Native | Synthetic repetitive vocab prompts (`L=128..2560`); see SM90a note below |
| Official FP8 8-rank `DP8` preemption | `DP8+EP8` `fp8_ds_mla` constrained KV | — | **Genuine preemption & recovery across `8/8` DP ranks**, `0` failures | Verified clean state unpack & recompute |
| W4A8 frozen `GSM8K-256` (`C=32`) | `TP4+EP4` CG | `236/256` (`92.19%`) strict / `239/256` (`93.36%`) flex | **`236/256` (`92.19%`)** strict (`0.00 pp`) / `237/256` (`92.58%`) flex | `244/256` same per-question strict correctness flags |
| W4A8 frozen `GSM8K-256` (`C=32`) | `DP4+EP4` CG | `239/256` (`93.36%`) strict / `240/256` (`93.75%`) flex | **`236/256` (`92.19%`)** strict (`-1.17 pp`) / `237/256` (`92.58%`) flex | `245/256` same per-question strict flags vs Native (`246/256` vs `TP4+EP4` RLT; same `236/256` total) |
| W4A8 16-prompt first-token parity | `TP4+EP4` eager / `DP4+EP4` eager & CG | Baseline | **`16/16` top-1** (`mean \|Δlogp\| = 0.048–0.080`) | `13/16` exact 16-token on DP4; see SM90a note below |
| W4A8 forced mid-decode preemption | `TP4+EP4` eager (`1.5 GiB` KV cap) | — | **`vllm:num_preemptions_total = 2.0`**, `12/12` burst-1 completions & `12/12` burst-2 survivors (2 intentional aborts) | `5/5` identical top-5 rank on preempted reference req |
| W4A8 mixed 1-token prefill tail + decode | `DP4+EP4` CG (`2049` & `4097` exact tokens) | — | **All finite**, `Traceback=0`, `mismatch_or_fail=0`, `0` preemptions | Exercises `prefill_runs_as_decode` + idle dummy `FULL` sync |

> [!NOTE]
> **SM90a non-batch-invariant greedy drift**: On H20-3e (SM90a), `VLLM_BATCH_INVARIANT=1` is rejected at startup in **both** native vLLM and vLLM-RLT because upstream `FlashMLASparseBackend.supports_batch_invariance()` requires SM100. Without batch invariance, native vLLM itself exhibits small floating-point logprob jitter across waves and batches (for example, `wave2_match_t1=false` on both native and RLT `DP4+EP4`, and `1/8` exact 32-token matches on synthetic repetitive `DP8` continuation probes whose summary receipts do not isolate the underlying logit margins). Do not expect bit-identical token streams across independent DP waves on SM90a; rely on direct stage parity (`max_abs_diff = 0.00e+00`) and frozen `GSM8K-256` task accuracy (`92.58%` vs `91.80%`).

## Multimodal Serving (Image, Rust Frontend, Eager)

GLM-5.4 multimodal requests require vLLM's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) to preprocess images into `mm_features` and `MRoPE` inputs before `EngineCore`. `vllm-rlt` reuses upstream `vllm-rs` and the shared `LoopEncoder` (`vllm_rlt/core/encoder.py`) to schedule vision encoding on `PRELUDE` and recycle encoder cache entries cleanly across chunked prefill, preemption, and completion.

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
  - Text-only serving (`--limit-mm-per-prompt '{"image":0,"video":0}'`) on NVIDIA CUDA (`8×H20-3e` FP8 `DP8+EP8` with `--kv-cache-dtype fp8_ds_mla`, `TP8+EP8` with BF16 or `fp8_ds_mla` KV; `4×H20-3e` W4A8 `TP4+EP4` / `DP4+EP4` with default `auto` KV), eager or `FULL_AND_PIECEWISE` stage CUDA Graphs, `--async-scheduling`, and `--no-enable-prefix-caching`.
  - Phase-1 image multimodal serving (`VLLM_USE_RUST_FRONTEND=1`, `--limit-mm-per-prompt '{"image":N,"video":0}'`) on `TP4+EP4` (`DP=1`, `PP=1`) in eager mode (`--enforce-eager`), including cross-step mid-image chunked prefill, `--async-scheduling`, tight-KV admission/preemption, and mid-flight cancellation.
  - Fixed depth (`loop_cycles=2`); preemption and mid-flight cancellation recovery.
- **Explicitly rejected or unsupported**:
  - `pipeline_parallel_size > 1`, hybrid `TP > 1` with `DP > 1`, and `DP > 1` with multimodal inputs enabled (rejected at startup by `validate_parallel_config()` in `LoopScheduler.__init__` / `create_loop_model_runner`), plus upstream `specialized_decode` fused decode boundaries (rejected on RLT startup via `validate_rlt_runtime()` / `LoopGlmModel.forward()` without affecting non-RLT `vllm serve`).
  - Under `DP > 1`: `enable_fault_tolerance`, `enable_elastic_ep`, `enable_dbo`, `ubatch_size > 1`, `data_parallel_external_lb`, `data_parallel_hybrid_lb`, `prefill_context_parallel_size > 1`, and `decode_context_parallel_size > 1` (`validate_parallel_config` rejects at startup).
  - Multimodal stage CUDA Graphs (when multimodal inputs are enabled, `GlmLoopGraphCapture` disables stage graph capture and falls back to eager; MRoPE multimodal CUDA graphs and video/DP multimodal serving are tracked as follow-up work).
  - `shardq` (`FULL` fails closed), automatic prefix caching (tracked separately), P/D disaggregation (tracked separately), cross-depth same-rank Core CDB batching (GLM currently groups same-depth `CORE[0]` / `CORE[1]` per rank while allowing cross-rank `CORE[0]`/`CORE[1]` overlap across DP ranks), and RLT + MTP3 speculative decoding.
  - Ascend NPU support for GLM-5.4 remains open.
