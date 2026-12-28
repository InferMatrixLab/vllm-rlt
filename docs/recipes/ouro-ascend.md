# Ouro on Ascend NPU

This recipe serves and benchmarks the ByteDance Ouro looped language models on
Huawei Ascend 910B3 (Atlas A2) NPUs in `bfloat16` using `vllm-rlt` with
native `vllm-ascend` operators, per-pass KV caching, asynchronous scheduling,
and FULL ACLGraph decode capture.

| Attribute | Value |
| --- | --- |
| Checkpoints | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) (`574fa66c`, 24 layers, 2.7G), [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) (`1ed04250`, 48 layers, 5.0G), [ByteDance/Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking) (`3aaa2224`, 24 layers, 2.7G), [ByteDance/Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) (`f1edd81e`, 48 layers, 5.0G) |
| Architecture | `OuroForCausalLM` (`hidden_size=2048`, `intermediate_size=5632`, 16/16 heads, `total_ut_steps=4`, `bfloat16`, `max_position_embeddings=65536`) |
| Plugin | `vllm-rlt` general plugin coexisting with `vllm-ascend` (`0.34.0rc1`) on `vllm` (`0.34.0`) |
| Loop execution | 4 passes by default; per-request `rlt_target_loops` (`1..4`) or learned early exit (`rlt_exit_threshold`, `rlt_min_loops`, `rlt_max_loops`) |
| Graph mode | Default `FULL_DECODE_ONLY` with `CompilationMode.NONE` on NPU: per-depth `0..3` and KV backfill ACLGraphs (`UpdatableGraph`) |
| KV cache layout | Depth 0 in primary Llama attention + depths `1..3` in `pass_caches`, with device-side KV backfill after early exit |

## Plugin Coexistence and Loop Execution

`vllm-rlt` registers `OuroForCausalLM -> vllm_rlt.models.ouro.model:LoopOuroForCausalLM`
through vLLM's plugin mechanism without modifying any upstream `vllm` or
`vllm-ascend` source files. When running on NPU (`current_platform.device_type == "npu"`),
`vllm-rlt serve` automatically selects:

- `LoopAsyncScheduler` (with `LoopScheduler` fallback under `--no-async-scheduling`)
- `LoopNPUWorker` and `LoopNPUModelRunner` (inheriting `NPUWorker` / `NPUModelRunner` and `vllm-ascend` attention/KV/memory management)
- `LoopAscendGraphManager`, capturing per-depth `UpdatableGraph` ACLGraphs for
  `depth=0..3` and `NPUGraph` KV backfill graphs for `target_depth=1..3` across
  decode capture sizes (reusing the generic `LoopScheduler` /
  `LoopAsyncScheduler`, `LoopInputBuilder`, and `LoopOuroForCausalLM.forward()`
  paths without fused-loop scheduling overrides)

Do **not** set `VLLM_PLUGINS=""` when launching `vllm` or `vllm-rlt` on Ascend,
as disabling vLLM plugins also prevents `vllm-ascend` platform discovery from
loading. To run the unpatched native `vllm` Ouro baseline alongside an installed
`vllm-rlt`, pass `--worker-cls auto` or run `vllm serve` without `--rlt-*`
flags only if `OuroForCausalLM` is not overridden, or run native `vllm` in a
clean environment / without `vllm-rlt`'s model override.

## Quick Start

Pin NPU visibility and point the server to a local checkpoint directory:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

hf download ByteDance/Ouro-1.4B \
  --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 \
  --local-dir ./ouro-1.4b

vllm-rlt serve ./ouro-1.4b \
  --trust-remote-code \
  --dtype bfloat16 \
  --seed 0 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 4096 \
  --port 18123
```

At startup on `1 × Ascend 910B3` with the settings above (`max_num_seqs=32`),
`vllm-rlt` captures `28` per-depth and `21` backfill ACLGraphs for
`batch_sizes=[1, 2, 4, 8, 16, 24, 32]`, leaving `51.71 GiB` (`70,528 tokens`,
`8.61x` concurrency at `8,192` tokens) for KV cache (`init engine` `99.05 s`).
With default `max_num_seqs=256`, startup captures `140` per-depth and `105`
backfill graphs across `[1, 2, 4, 8, 16, 24, ..., 256]`.

Send standard OpenAI requests (full 4 loops) or pass `vllm_xargs` per request
for fixed depth reduction (`rlt_target_loops`) or learned early exit
(`rlt_exit_threshold`):

```bash
# Default full depth (4 recurrent passes)
curl -s http://127.0.0.1:18123/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "./ouro-1.4b",
    "prompt": "Explain why recurrent transformers reduce parameter count.",
    "max_tokens": 128,
    "temperature": 0
  }'

# Fixed 3-loop decode budget after full-depth prefill + first token
curl -s http://127.0.0.1:18123/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "./ouro-1.4b",
    "prompt": "Explain why recurrent transformers reduce parameter count.",
    "max_tokens": 128,
    "temperature": 0,
    "vllm_xargs": {"rlt_target_loops": 3}
  }'

# Learned early exit (gate threshold 0.5 within [1, 4])
curl -s http://127.0.0.1:18123/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "./ouro-1.4b",
    "prompt": "Explain why recurrent transformers reduce parameter count.",
    "max_tokens": 128,
    "temperature": 0,
    "vllm_xargs": {
      "rlt_exit_threshold": 0.5,
      "rlt_min_loops": 1,
      "rlt_max_loops": 4
    }
  }'
```

## Correctness and Accuracy

### Greedy Parity and Feature Verification

All four Ouro checkpoints were verified on Ascend 910B3 (NPU 7) in `bfloat16`
with `seed=0` and `temperature=0`:

- **Ouro-1.4B 3-way parity (`hf` vs native `vllm` vs `vllm-rlt` sync vs `vllm-rlt` async)**:
  `5/5` prompts (`factual_qa`, `math_word`, `code_py`, `summarize`, `reasoning`)
  matched HuggingFace token-for-token across all 64 output tokens
  (`first_diff = None`), both under FULL ACLGraph and eager mode.
- **Ouro-1.4B mixed-depth and adaptive concurrent parity (per-depth ACLGraph, `5b274c3`)**:
  solo vs concurrent mixed-depth requests (`rlt_target_loops=1,2,3,4`
  simultaneously in batch) matched `3/4` (`p1_k1` diverged at token `43`) and
  adaptive (`rlt_exit_threshold=0.5`) matched `3/4` in the benchmark run
  (`p2_t05` at token `12`) and `4/4` in traced diagnostic runs under both
  `FULL_DECODE_ONLY` ACLGraph and `--enforce-eager`. Logprob inspection confirmed
  `p1_k1` at token `43` reproduces identically in eager mode and is a
  `bfloat16` tie-break (`' largest'` vs `' Earth'`, solo margin `0.0625`,
  concurrent margin `0.0000`), while traced `adaptive_t05` runs showed
  single-depth flips at the `0.5` gate boundary.
  Earlier campaign runs on the same checkpoint also verified `4/4` fixed and
  `4/4` adaptive solo-vs-concurrent match under fused execution.
- **Chunked prefill parity**: unchunked vs chunked prefill (`chunk_size=128`)
  matched `2/2` long prompts (`long_story`, `long_code`, 64 tokens,
  `first_diff = None`), and serial vs concurrent chunked prefill with
  `--max-num-batched-tokens 256` matched `7/7` (`diff = None`).
- **Ouro-2.6B / Ouro-1.4B-Thinking / Ouro-2.6B-Thinking**: `15/15` full-depth
  parity prompts matched native `vllm` (`first_diff = None`) with zero startup
  warnings and prefix-cache repeatability (`warm1 == warm2`, `diff = None`).
  Under concurrent mixed-depth or adaptive batching, solo-vs-concurrent outputs
  matched `4/4` fixed and `3/4` adaptive on `Ouro-2.6B` (`summarize_t05`
  diverged at token 3), `4/4` fixed and `3/4` adaptive on `Ouro-1.4B-Thinking`
  (`think_math_t05` at token 46), and `3/4` fixed (`code_py_k3` at token 10)
  and `3/4` adaptive (`code_py_t05` at token 10) on `Ouro-2.6B-Thinking`,
  reflecting `bfloat16` batch-size reduction sensitivity in `Ouro-2.6B` and
  near the `0.5` gate boundary.

### GSM8K-87 Evaluation

Greedy evaluation (`temperature=0`, `conc=8` except traced `Ouro-1.4B` fixed-k4
and adaptive runs at `conc=1`) across the 87-question GSM8K-87 set on NPU 7:

| Model | Mode | Correct / 87 | Accuracy | Unparseable | Length trunc. | Avg output tokens | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Ouro-1.4B` | Fixed `k=4` (traced, `C=1`) | `61` | `70.11%` | `19` | `0` | `105.17` | `411.14` |
| `Ouro-1.4B` | Adaptive `t=0.5, min=1, max=4` (traced, `C=1`) | `59` | `67.82%` | `20` | `0` | `101.36` | `352.55` |
| `Ouro-1.4B` | Fixed `k=3` (`C=8`) | `62` | `71.26%` | `19` | `0` | `102.40` | `54.59` |
| `Ouro-1.4B` | Adaptive `t=0.5, max=3` (`C=8`) | `62` | `71.26%` | `19` | `0` | `102.20` | `62.49` |
| `Ouro-2.6B` | Fixed `k=4` (`C=8`) | `63` | `72.41%` | `19` | `0` | `103.11` | `114.72` |
| `Ouro-2.6B` | Adaptive `t=0.5, min=1, max=4` (`C=8`) | `66` | `75.86%` | `15` | `0` | `104.34` | `110.97` |
| `Ouro-2.6B` | Fixed `k=3` (`C=8`) | `64` | `73.56%` | `16` | `0` | `103.71` | `106.59` |
| `Ouro-2.6B` | Adaptive `t=0.5, max=3` (`C=8`) | `64` | `73.56%` | `16` | `0` | `103.79` | `104.66` |
| `Ouro-1.4B-Thinking` | Fixed `k=4` (`C=8`) | `76` | `87.36%` | `10` | `6` (`6` no `</think>`) | `763.61` | `382.33` |
| `Ouro-1.4B-Thinking` | Adaptive `t=0.5, min=1, max=4` (`C=8`) | `74` | `85.06%` | `12` | `8` (`7` no `</think>`) | `818.93` | `412.02` |
| `Ouro-1.4B-Thinking` | Fixed `k=3` (`C=8`) | `76` | `87.36%` | `10` | `6` (`6` no `</think>`) | `810.22` | `343.08` |
| `Ouro-2.6B-Thinking` | Fixed `k=4` (`C=8`) | `61` | `70.11%` | `26` | `4` (`4` no `</think>`) | `688.07` | `686.01` |
| `Ouro-2.6B-Thinking` | Adaptive `t=0.5, min=1, max=4` (`C=8`) | `62` | `71.26%` | `25` | `6` (`5` no `</think>`) | `730.25` | `643.65` |
| `Ouro-2.6B-Thinking` | Fixed `k=3` (`C=8`) | `61` | `70.11%` | `26` | `6` (`6` no `</think>`) | `701.86` | `527.08` |

Traced depth histogram on `Ouro-1.4B` GSM8K-87:

- `fixed_k4`: all `9,150` tokens (`9,063` decode) committed at depth `4` (`mean_loops_all = 4.0`).
- `adaptive_t05_m1`: out of `8,818` generated tokens, committed depths were `2` (`222` tokens), `3` (`7,822` tokens), and `4` (`774` tokens, including `87` depth-4 prefill first tokens; decode-only mean depth `3.0533`, overall mean depth `3.0626`).

## Benchmark Configuration

The serving qualification compares native `vllm serve` against `vllm-rlt serve`
on `ByteDance/Ouro-1.4B` under identical weights, KV cache budget, sequence
limits, and client load.

### Comparison Groups

| Group | Server | Policy | Purpose |
| --- | --- | --- | --- |
| `GroupA` | Native `vllm serve` | Default 4-loop Ouro (`no xargs`) | Native vLLM + `vllm-ascend` baseline |
| `GroupB` | `vllm-rlt serve` | Default 4-loop Ouro (`no xargs`) | Full-depth RLT parity vs native vLLM |
| `GroupC_k3` | `vllm-rlt serve` | `rlt_target_loops=3` | Reduced fixed decode depth (`k=3` after depth-4 prefill/first token) |
| `GroupC_t05` | `vllm-rlt serve` | `rlt_exit_threshold=0.5, rlt_min_loops=1, rlt_max_loops=4` | Learned adaptive decode early exit (7 primary workloads) |

### Hardware and Software

- **NPU**: `1 × Ascend 910B3` (NPU 7 isolated via `ASCEND_RT_VISIBLE_DEVICES=7`, `65,536 MiB` / `60.96 GiB` HBM, `npu-smi 25.5.2`)
- **CPU**: Kunpeng-920 (`aarch64`, 192 host cores; NUMA node 2 topology binding)
- **CANN**: `Ascend-cann-toolkit 9.3.0.P257` (`V100R001C13SPC001B202`)
- **Stack**: Python `3.12.13`, PyTorch `2.10.0+cpu`, `torch_npu 2.10.0.post7`, `vllm 0.34.0` (`62d4bc3`), `vllm-ascend 0.34.0rc1` (`f76408ca5`), `transformers 5.19.0`

### Common Runtime Settings

Both servers use identical flags:

```text
--trust-remote-code --dtype bfloat16 --seed 0 --async-scheduling
--no-enable-prefix-caching --gpu-memory-utilization 0.90
--max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096
```

### Execution Differences Between Native vLLM and RLT

| Setting | `GroupA` (Native `vllm serve`) | `GroupB` / `GroupC` (`vllm-rlt serve`) |
| --- | --- | --- |
| Scheduler / Worker | Native vLLM `AsyncScheduler` / `NPUWorker` | `LoopAsyncScheduler` / `LoopNPUWorker` |
| Compilation & graph mode | `VLLM_COMPILE`, `FULL_AND_PIECEWISE` (`0.35 GiB` graph memory) | `CompilationMode.NONE`, `FULL_DECODE_ONLY` (`28` per-depth + `21` backfill graphs) |
| KV cache allocation | `51.74 GiB` (`70,528 tokens`, `8.61x` at `8,192`) | `51.71 GiB` (`70,528 tokens`, `8.61x` at `8,192`) |

### Workloads

The three matched workloads below were re-measured on `Ouro-1.4B` with
`temperature=0` over streaming SSE `/v1/completions` for the unified per-depth
architecture (`5b274c3`):

| Workload | Dataset | Prompt length | `max_tokens` | Concurrency | Requests `N` | `ignore_eos` | `GroupA` reps | `5b274c3` reps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `W1-C1-N8` | Synthetic fixed | `128` | `128` | `1` | `8` | `True` | `5` | `1` |
| `W2-C32-N64` | Synthetic fixed | `128` | `128` | `32` | `64` | `True` | `5` | `1` |
| `W7-C32-N64` | ShareGPT natural-EOS | variable | `512` | `32` | `64` | `False` | `5` | `1` |

### Measurement Protocol

- Every workload is preceded by `2–4` warmup requests (`max_tokens <= 64`) on the
  live server process.
- `GroupA` baseline numbers are per-metric medians across `5` interleaved
  campaign runs on NPU 7 (`51.74 GiB` / `70,528 tokens` KV cache). The
  `5b274c3` per-depth ACLGraph numbers are single-pass (`n=1`) runs on NPU 7
  (`51.71 GiB` / `70,528 tokens` KV cache) using the identical prompts,
  concurrency, `ignore_eos`, and streaming SSE metric computation. Across all
  recorded runs, `0` requests failed.

## Performance Results

Current results compare the unified per-depth async + ACLGraph architecture
(`5b274c3`, `n=1` on NPU 7) against the matched native `vllm` baseline
(`GroupA`, `n=5` medians from the campaign on the same hardware, weights, flags,
and streaming SSE prompts).

### Throughput (`GroupA` vs `GroupB` vs `GroupC_k3` vs `GroupC_t05`)

`GroupB / GroupA` measures full-depth per-depth ACLGraph parity vs native
`vllm`. `GroupC_k3` lowers the decode budget from `4` loops to `3`, and
`GroupC_t05` enables learned adaptive decode early exit
(`rlt_exit_threshold=0.5, rlt_min_loops=1, rlt_max_loops=4`):

| Workload | `GroupA` tok/s (`n=5`) | `GroupB` tok/s (`n=1`) | `GroupC_k3` tok/s (`n=1`) | `GroupC_t05` tok/s (`n=1`) | `B / A` | `C_k3 / A` | `C_k3 / B` | `C_t05 / A` | `C_t05 / B` | Mean out tokens (`A / B / C_k3 / C_t05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `W1-C1-N8` | `27.04` | `24.29` | `30.93` | `30.04` | `0.898` | `1.144` | `1.273` | `1.111` | `1.237` | `128.0 / 128.0 / 128.0 / 128.0` |
| `W2-C32-N64` | `688.45` | `608.02` | `778.98` | `372.66` | `0.883` | `1.131` | `1.281` | `0.541` | `0.613` | `128.0 / 128.0 / 128.0 / 128.0` |
| `W7-C32-N64` | `469.96` | `469.98` | `584.56` | `217.85` | `1.000` | `1.244` | `1.244` | `0.464` | `0.464` | `411.0 / 399.5 / 404.9 / 417.2` |

### Latency (`TTFT`, `TPOT`, and `E2E` P50 / P95)

| Workload | Arm | TTFT P50/P95 (ms) | TPOT P50/P95 (ms) | E2E P50/P95 (ms) |
| --- | --- | ---: | ---: | ---: |
| `W1-C1-N8` | `GroupA` (`n=5`) | `243.5 / 267.1` | `34.52 / 39.19` | `4637.6 / 5252.3` |
| `W1-C1-N8` | `GroupB` (`n=1`) | `211.6 / 212.4` | `39.86 / 39.98` | `5273.9 / 5289.7` |
| `W1-C1-N8` | `GroupC_k3` (`n=1`) | `211.2 / 215.4` | `30.93 / 31.05` | `4140.3 / 4158.0` |
| `W1-C1-N8` | `GroupC_t05` (`n=1`) | `198.8 / 201.0` | `32.01 / 32.30` | `4265.9 / 4300.5` |
| `W2-C32-N64` | `GroupA` (`n=5`) | `584.6 / 712.5` | `42.34 / 42.58` | `5940.9 / 5953.3` |
| `W2-C32-N64` | `GroupB` (`n=1`) | `452.4 / 700.2` | `49.20 / 49.30` | `6710.1 / 6950.6` |
| `W2-C32-N64` | `GroupC_k3` (`n=1`) | `405.4 / 480.1` | `37.97 / 38.07` | `5236.8 / 5304.7` |
| `W2-C32-N64` | `GroupC_t05` (`n=1`) | `471.6 / 494.6` | `82.98 / 83.78` | `10936.5 / 11118.1` |
| `W7-C32-N64` | `GroupA` (`n=5`) | `660.5 / 875.3` | `53.83 / 60.57` | `27857.5 / 28607.3` |
| `W7-C32-N64` | `GroupB` (`n=1`) | `429.1 / 937.1` | `56.59 / 63.18` | `24887.0 / 29674.1` |
| `W7-C32-N64` | `GroupC_k3` (`n=1`) | `461.3 / 918.6` | `46.00 / 56.88` | `20043.4 / 24379.3` |
| `W7-C32-N64` | `GroupC_t05` (`n=1`) | `508.1 / 775.0` | `122.68 / 144.44` | `58993.0 / 64740.8` |

### Observations and Tradeoffs

- **Full-depth fixed parity (`GroupB` vs `GroupA`)**: On heterogeneous
  ShareGPT (`W7-C32-N64`), unified per-depth async + ACLGraph matches native
  `vllm` (`469.98` vs `469.96 tok/s`, `1.000×`) with lower median `TTFT`
  (`429.1` vs `660.5 ms`). On short synthetic fixed-length decode (`W1-C1-N8`:
  `0.898×`, `W2-C32-N64`: `0.883×`), per-depth dispatch adds `~10–12%`
  overhead (`TPOT P50` `39.86` vs `34.52 ms` on `W1`, `49.20` vs `42.34 ms` on
  `W2`) compared to fused 4-loop execution.
- **Fixed reduced depth (`GroupC_k3`)**: Consistently outperforms both native
  `vllm` and full-depth `vllm-rlt` across all measured workloads
  (`1.144×` on `W1-C1-N8`, `1.131×` on `W2-C32-N64`, `1.244×` on `W7-C32-N64`),
  while maintaining `71.26%` (`62/87`) on GSM8K-87 for `Ouro-1.4B` (vs
  `70.11%` at `k=4`).
- **Learned early exit (`GroupC_t05`) high-concurrency follow-up**: On serial
  `W1-C1-N8`, `GroupC_t05` outperforms native `vllm` (`30.04` vs `27.04 tok/s`,
  `1.111×`, `TPOT P50` `32.01 ms`). Under high concurrency (`W2-C32-N64`:
  `372.66 tok/s`, `0.541×`; `W7-C32-N64`: `217.85 tok/s`, `0.464×`), the
  generic `LoopAsyncScheduler` currently disables async lookahead for adaptive
  requests, and per-depth host exit checks (`reached.tolist()`) serialize every
  pass. Optimizing high-concurrency adaptive scheduling and exit handling is
  intentionally deferred to a follow-up PR to keep this PR minimal and aligned
  with the shared upstream loop scheduler.

## Reproduce

1. Install and enable `vllm-rlt` in the `vllm-ascend` environment (without
   unsetting `VLLM_PLUGINS`) and verify `ASCEND_RT_VISIBLE_DEVICES`.
2. Launch `GroupA` (`vllm serve`) or `GroupB`/`GroupC` (`vllm-rlt serve`) with
   the common flags in [Common Runtime Settings](#common-runtime-settings).
3. Send OpenAI `/v1/completions` requests with `stream=true`, `temperature=0`,
   and the `vllm_xargs` documented in [Comparison Groups](#comparison-groups).
   Keep `rlt_target_loops=3` when targeting predictable high-concurrency serving
   gains, and verify checkpoint accuracy with [Ouro Evaluation](../accuracy.md).

## Further Reading

- [Model Recipes](../model-recipes.md)
- [Performance and Evaluation](../performance.md)
- [Ouro Accuracy](../accuracy.md)
- [Ouro KV Backfill](../kv-cache.md#ouro-early-exit)
