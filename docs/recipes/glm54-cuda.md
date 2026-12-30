# GLM-5.4 on CUDA

GLM-5.4 (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`) is a recurrent sparse-MLA MoE model with 26 Prelude layers, 28 shared Core layers executed for 2 cycles, and 24 Coda layers (`106` effective layers from `78` physical layers). vLLM-RLT executes GLM-5.4 one stage per forward (`PRELUDE -> CORE[0] -> CORE[1] -> CODA`) with per-operation `FULL_AND_PIECEWISE` stage CUDA Graphs on `TP4+EP4` and 2-layer global stage lockstep on `DP4+EP4`.

This recipe covers 4× NVIDIA H20-3e text-only W4A8 serving, verified launch commands for both `TP4+EP4` and `DP4+EP4`, same-4-GPU paired qualification results, accuracy/preemption evidence, and known scope boundaries. [Getting Started](../getting-started.md)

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

## Quick Start

### `TP4+EP4` (lowest single-request latency & balanced `C=1..64`)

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
2. **Stage CUDA Graphs (`GlmLoopGraphCapture` & shared `_FullGraphMetadata`)**: Captures `408` per-op graphs (`51 FULL + 51 PIECEWISE` buckets across `1..512` tokens for all 4 stage variants). `GlmLoopGraphCapture` declares GLM's persistent FlashMLA Sparse / DeepSeek V3.2 Indexer builder buffers and delegates recursive FULL metadata binding to shared `_FullGraphMetadata`, borrowing persistent buffers, copying dynamic CUDA tensors, checking structural scalar invariants, and failing closed on unsupported fields (`prefill`, `shardq`, `fp8_extra_metadata`, `wrapper`).
3. **Non-RLT compatibility (`validate_rlt_runtime`)**: RLT-only runtime checks (`PP == 1`, no upstream `specialized_decode` fused decode boundaries) and anchor Top-K binding are deferred from `__init__` to `validate_rlt_runtime()` (invoked by `LoopModelRunner.load_model()` and RLT `forward()`), leaving non-RLT `vllm serve` users unaffected when `vllm-rlt` is installed.
4. **`DP4+EP4` 2-Layer Global Stage Lockstep**:
   - **Layer 1 (Scheduler agreement)**: `vllm_rlt/compat/dp_patch.py` binds `DPStageCoordinator` directly to `DPEngineCoreProc.dp_group` (zero extra Gloo groups). Every active step performs one 6-int32 CPU all-reduce (`[aged_p, aged_c, aged_d, pref_p, pref_c, pref_d]`) so all DP ranks execute the exact same stage (`PRELUDE`, `CORE`, or `CODA`). Different DP ranks may execute `CORE[0]` and `CORE[1]` concurrently because both traverse the same 28 shared MoE EP collectives; idle or stage-mismatched ranks run aligned `execute_dp_dummy_batch` steps (skipping all 7 DSA indexers on `CORE` dummies while writing zero KV/loop state).
   - **Layer 2 (DP CUDA Graph sync)**: `coordinate_dp_graphs` intersects capture inventories across all DP ranks and fails closed on any veto or mode mismatch. `LoopDPCudaGraphProxy` plugs into upstream `dispatch_cg_and_sync_dp` as a pure function of synced token counts and `uniform_token_count`, synchronizing `FULL`/`PIECEWISE`/`NONE` mode and padded token widths across active, 1-token chunked-prefill-tail, and dummy ranks.
5. **FCFS running-first scheduling (`prefer_running_core=True`)**: GLM-5.4 enables `LoopLayout.prefer_running_core=True` across both `DP=1` (`TP4+EP4`) and `DP>1` (`DP4+EP4`), matching Ouro and native vLLM FCFS order. Unadmitted `WAITING` prompts are excluded from `AGING_SUBMIT` and from DP aged stage votes in `_dp_stage_proposal()`, preventing bursts of long chunked prompts (`W4`) from flood-admitting ahead of in-flight `RUNNING` tails and ready `CODA`. Local reservation failures record into `DPStageCoordinator.stalled_ops` and exclude the stalled op from **both** aged and preferred DP votes: when a rank has only stalled work it casts a zero vote (`None`), and if all ranks cast zero votes (`chosen_op is None`), `LoopScheduler.schedule()` clears `stalled_ops` so the stalled op retries on the next step rather than livelocking (without adding extra collectives).

## Same-4-GPU Paired H20-3e Qualification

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
| Frozen `GSM8K-256` (`C=32`) | `TP4+EP4` CG | `236/256` (`92.19%`) strict / `239/256` (`93.36%`) flex | **`236/256` (`92.19%`)** strict (`0.00 pp`) / `237/256` (`92.58%`) flex | `244/256` same per-question strict correctness flags |
| Frozen `GSM8K-256` (`C=32`) | `DP4+EP4` CG | `239/256` (`93.36%`) strict / `240/256` (`93.75%`) flex | **`236/256` (`92.19%`)** strict (`-1.17 pp`) / `237/256` (`92.58%`) flex | `245/256` same per-question strict flags vs Native (`246/256` vs `TP4+EP4` RLT; same `236/256` total) |
| 16-prompt first-token parity | `TP4+EP4` eager / `DP4+EP4` eager & CG | Baseline | **`16/16` top-1** (`mean \|Δlogp\| = 0.048–0.080`) | `13/16` exact 16-token on DP4; see SM90a note below |
| Forced mid-decode preemption | `TP4+EP4` eager (`1.5 GiB` KV cap) | — | **`vllm:num_preemptions_total = 2.0`**, `12/12` burst-1 completions & `12/12` burst-2 survivors (2 intentional aborts) | `5/5` identical top-5 rank on preempted reference req |
| Mixed 1-token prefill tail + decode | `DP4+EP4` CG (`2049` & `4097` exact tokens) | — | **All finite**, `Traceback=0`, `mismatch_or_fail=0`, `0` preemptions | Exercises `prefill_runs_as_decode` + idle dummy `FULL` sync |

> [!NOTE]
> **SM90a non-batch-invariant greedy drift**: On H20-3e (SM90a), `VLLM_BATCH_INVARIANT=1` is rejected at startup in **both** native vLLM and vLLM-RLT because upstream `FlashMLASparseBackend.supports_batch_invariance()` requires SM100. Without batch invariance, native vLLM itself exhibits small floating-point logprob jitter across waves and batches (for example, `wave2_match_t1=false` on both native and RLT `DP4+EP4`, and minor text drift on long chunked prompts `3072/4096`). Do not expect bit-identical token streams across independent DP waves on SM90a.

## Supported Scope and Limitations

- **Supported**:
  - Text-only serving (`--limit-mm-per-prompt '{"image":0,"video":0}'`) on NVIDIA CUDA (`TP4+EP4`, `DP4+EP4` internal LB) with eager or `FULL_AND_PIECEWISE` stage CUDA Graphs, `--async-scheduling`, and `--no-enable-prefix-caching`.
  - Fixed depth (`loop_cycles=2`); preemption and mid-flight cancellation recovery.
- **Explicitly rejected or unsupported**:
  - `pipeline_parallel_size > 1` and hybrid `TP > 1` with `DP > 1` (rejected at startup by `LoopScheduler.__init__` / `create_loop_model_runner`), and upstream `specialized_decode` fused decode boundaries (rejected on RLT startup via `validate_rlt_runtime()` / `LoopGlmModel.forward()` without affecting non-RLT `vllm serve`).
  - Under `DP > 1`: `enable_fault_tolerance`, `enable_elastic_ep`, `enable_dbo`, `ubatch_size > 1`, `data_parallel_external_lb`, `data_parallel_hybrid_lb`, `prefill_context_parallel_size > 1`, and `decode_context_parallel_size > 1` (`validate_dp_parallel_config` rejects at startup).
  - Multimodal CUDA Graphs (when multimodal inputs are enabled, `GlmLoopGraphCapture` disables stage graph capture and falls back to eager).
  - FP8 KV cache `FULL` graphs (`fp8_extra_metadata` fails closed), `shardq` (`FULL` fails closed), and RLT + MTP3 speculative decoding.
  - Ascend NPU support for GLM-5.4 remains open.
