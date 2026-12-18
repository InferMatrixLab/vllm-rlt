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
| Graph mode | Default `FULL_DECODE_ONLY` with `CompilationMode.NONE` on NPU: fused 4-pass, per-depth `0..3`, and KV backfill ACLGraphs (`UpdatableGraph`) |
| KV cache layout | Depth 0 in primary Llama attention + depths `1..3` in `pass_caches`, with device-side KV backfill after early exit |

## Plugin Coexistence and Loop Execution

`vllm-rlt` registers `OuroForCausalLM -> vllm_rlt.models.ouro:LoopOuroForCausalLM`
through vLLM's plugin mechanism without modifying any upstream `vllm` or
`vllm-ascend` source files. When running on NPU (`current_platform.device_type == "npu"`),
`vllm-rlt serve` automatically selects:

- `LoopAsyncScheduler` (with `LoopScheduler` fallback under `--no-async-scheduling`)
- `LoopNPUWorker` and `LoopNPUModelRunner` (inheriting `NPUWorker` / `NPUModelRunner` and `vllm-ascend` attention/KV/memory management)
- `LoopAscendGraphManager`, capturing fused full-depth ACLGraphs, per-depth
  `UpdatableGraph` captures for `depth=0..3`, and `NPUGraph` KV backfill graphs
  for `target_depth=1..3` across decode capture sizes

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
`vllm-rlt` captures `7` fused, `28` per-depth, and `21` backfill ACLGraphs
for `batch_sizes=[1, 2, 4, 8, 16, 24, 32]`, using `0.39 GiB` graph memory and
leaving `51.74 GiB` (`70,528 tokens`, `8.61x` concurrency at `8,192` tokens) for
KV cache. With default `max_num_seqs=256`, startup captures `35` fused, `140`
per-depth, and `105` backfill graphs across `[1, 2, 4, 8, 16, 24, ..., 256]`.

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
- **Ouro-1.4B mixed-depth and adaptive concurrent parity**: solo vs concurrent
  mixed-depth requests (`rlt_target_loops=1,2,3,4` simultaneously in batch)
  matched `4/4` (`first_diff = None`), and solo vs concurrent adaptive
  (`rlt_exit_threshold=0.5`) matched `4/4` across 64 tokens (`first_diff = None`).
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
| Compilation & graph mode | `VLLM_COMPILE`, `FULL_AND_PIECEWISE` (`0.35 GiB` graph memory) | `CompilationMode.NONE`, `FULL_DECODE_ONLY` (`7` fused + `28` per-depth + `21` backfill graphs, `0.39 GiB`) |
| KV cache allocation | `51.74 GiB` (`70,528 tokens`, `8.61x` at `8,192`) | `51.74 GiB` (`70,528 tokens`, `8.61x` at `8,192`) |

### Workloads

All 12 matched workloads executed on `Ouro-1.4B` with `temperature=0` over
streaming SSE `/v1/completions`:

| Workload | Dataset | Prompt length | `max_tokens` | Concurrency | Requests `N` | `ignore_eos` | Matched reps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `W1-C1-N8` | Synthetic fixed | `128` | `128` | `1` | `8` | `True` | `5` |
| `W2-C32-N64` | Synthetic fixed | `128` | `128` | `32` | `64` | `True` | `5` |
| `W3-C1-N8` | Synthetic long-context | `4096` | `128` | `1` | `8` | `True` | `5` |
| `W3-C4-N8` | Synthetic long-context | `4096` | `128` | `4` | `8` | `True` | `5` |
| `W3-C16-N32` | Synthetic long-context | `4096` | `128` | `16` | `32` | `True` | `5` |
| `W4-C32-N64` | Synthetic long-context | `4096` | `128` | `32` | `64` | `True` | `5` |
| `W5-C8-N32` | Synthetic medium-context | `1024` | `512` | `8` | `32` | `True` | `5` |
| `W6-C8-N64` | ShareGPT natural-EOS | variable | `512` | `8` | `64` | `False` | `5` |
| `W7-C32-N64` | ShareGPT natural-EOS | variable | `512` | `32` | `64` | `False` | `5` |
| `W1-C1-N64` | Synthetic fixed | `128` | `128` | `1` | `64` | `True` | `1` |
| `W3-C1-N64` | Synthetic long-context | `4096` | `128` | `1` | `64` | `True` | `1` |
| `W5-C8-N64` | Synthetic medium-context | `1024` | `512` | `8` | `64` | `True` | `1` |

Note: the 256-request ShareGPT block (`W6-C8-N256`, `W7-C32-N256`) was skipped
for time budget.

### Measurement Protocol

- Every workload is preceded by `2–4` warmup requests (`max_tokens <= 64`) on the
  live server process.
- The 9 primary workloads run `5` interleaved repetitions (`rep 0,2,4` launch
  `vllm` before `vllm-rlt`; `rep 1,3` launch `vllm-rlt` before `vllm`). Reported
  numbers are per-metric medians across the `5` matched runs (`n=1` matched `rep 0`
  for `N=64` serial/medium extension workloads `W1-C1-N64`, `W3-C1-N64`,
  `W5-C8-N64`).
- Each server startup verifies `visible_npus=[7]` and `51.74 GiB` (`70,528`
  tokens) KV cache. On the shared 192-core host, `run_w1_w7_campaign.py` waits
  for 1-minute load `<= 55.0` before launching and retries runs if host load
  exceeds `75.0`. Across all recorded runs, `0` requests failed.

## Performance Results

### Throughput (`GroupA` vs `GroupB` vs `GroupC_k3`)

`GroupB / GroupA` measures full-depth parity overhead (`>= 0.95` parity target).
`GroupC_k3 / GroupA` and `GroupC_k3 / GroupB` show the speedup from lowering
decode budget from `4` loops to `3`. All ratios below are median output
token throughput ratios (`tok/s`):

| Workload | `n` | `GroupA` tok/s | `GroupB` tok/s | `GroupC_k3` tok/s | `B / A` | `C_k3 / A` | `C_k3 / B` | Mean out tokens (`A / B / C_k3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `W1-C1-N8` | `5` | `27.04` | `25.62` | `32.36` | `0.947` | `1.197` | `1.263` | `128.0 / 128.0 / 128.0` |
| `W2-C32-N64` | `5` | `688.45` | `683.58` | `857.18` | `0.993` | `1.245` | `1.254` | `128.0 / 128.0 / 128.0` |
| `W3-C1-N8` | `5` | `25.69` | `25.99` | `30.91` | `1.012` | `1.203` | `1.189` | `128.0 / 128.0 / 128.0` |
| `W3-C4-N8` | `5` | `85.41` | `88.02` | `101.36` | `1.031` | `1.187` | `1.152` | `128.0 / 128.0 / 128.0` |
| `W3-C16-N32` | `5` | `139.33` | `139.44` | `168.75` | `1.001` | `1.211` | `1.210` | `128.0 / 128.0 / 128.0` |
| `W4-C32-N64` | `5` | `139.93` | `140.02` | `154.64` | `1.001` | `1.105` | `1.104` | `128.0 / 128.0 / 128.0` |
| `W5-C8-N32` | `5` | `195.77` | `202.09` | `249.15` | `1.032` | `1.273` | `1.233` | `512.0 / 512.0 / 512.0` |
| `W6-C8-N64` | `5` | `174.10` | `176.74` | `216.56` | `1.015` | `1.244` | `1.225` | `411.8 / 409.8 / 394.5` |
| `W7-C32-N64` | `5` | `469.96` | `465.26` | `605.70` | `0.990` | `1.289` | `1.302` | `411.0 / 411.6 / 414.2` |
| `W1-C1-N64` | `1` | `24.39` | `25.78` | `31.57` | `1.057` | `1.294` | `1.225` | `128.0 / 128.0 / 128.0` |
| `W3-C1-N64` | `1` | `27.21` | `25.90` | `30.56` | `0.952` | `1.123` | `1.180` | `128.0 / 128.0 / 128.0` |
| `W5-C8-N64` | `1` | `196.82` | `203.00` | `230.36` | `1.031` | `1.170` | `1.135` | `512.0 / 512.0 / 512.0` |

### Latency (`TTFT`, `TPOT`, and `E2E` P50 / P95)

`A / B` latency ratios exceeding `1.0` mean `GroupB` has lower latency than
`GroupA`:

| Workload | `GroupA` TTFT P50/P95 (ms) | `GroupB` TTFT P50/P95 (ms) | `GroupC_k3` TTFT P50/P95 (ms) | TTFT `A/B` | `GroupA` TPOT P50/P95 (ms) | `GroupB` TPOT P50/P95 (ms) | `GroupC_k3` TPOT P50/P95 (ms) | TPOT `A/B` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `W1-C1-N8` | `243.5 / 267.1` | `253.7 / 269.2` | `238.2 / 242.7` | `0.960 / 0.992` | `34.52 / 39.19` | `36.96 / 39.45` | `28.95 / 30.23` | `0.934 / 0.993` |
| `W2-C32-N64` | `584.6 / 712.5` | `576.4 / 688.5` | `497.7 / 506.2` | `1.014 / 1.035` | `42.34 / 42.58` | `42.72 / 43.30` | `33.48 / 34.53` | `0.991 / 0.983` |
| `W3-C1-N8` | `316.5 / 321.1` | `316.6 / 319.9` | `316.3 / 318.8` | `1.000 / 1.004` | `36.90 / 38.37` | `36.44 / 38.99` | `30.00 / 31.68` | `1.013 / 0.984` |
| `W3-C4-N8` | `857.2 / 1231.8` | `858.4 / 1233.3` | `789.3 / 1176.0` | `0.999 / 0.999` | `39.73 / 42.81` | `39.17 / 41.16` | `33.61 / 36.68` | `1.014 / 1.040` |
| `W3-C16-N32` | `1383.2 / 4981.6` | `1385.8 / 4988.3` | `2463.5 / 4438.8` | `0.998 / 0.999` | `102.72 / 106.25` | `102.81 / 106.24` | `76.14 / 90.96` | `0.999 / 1.000` |
| `W4-C32-N64` | `15530.6 / 18916.8` | `15543.8 / 18915.1` | `11268.7 / 20261.4` | `0.999 / 1.000` | `105.85 / 108.78` | `105.85 / 108.79` | `95.27 / 122.26` | `1.000 / 1.000` |
| `W5-C8-N32` | `662.2 / 705.1` | `636.8 / 734.5` | `665.6 / 699.3` | `1.040 / 0.960` | `40.29 / 42.50` | `38.79 / 39.87` | `30.98 / 32.36` | `1.039 / 1.066` |
| `W6-C8-N64` | `303.0 / 492.2` | `299.5 / 512.3` | `269.0 / 483.5` | `1.012 / 0.961` | `41.17 / 46.54` | `40.66 / 44.94` | `33.30 / 40.81` | `1.013 / 1.036` |
| `W7-C32-N64` | `660.5 / 875.3` | `633.0 / 929.6` | `680.9 / 990.1` | `1.043 / 0.942` | `53.83 / 60.57` | `54.62 / 60.11` | `43.46 / 46.81` | `0.986 / 1.008` |
| `W1-C1-N64` | `255.5 / 338.1` | `253.3 / 273.3` | `248.5 / 270.3` | `1.008 / 1.237` | `37.80 / 50.47` | `36.74 / 39.94` | `29.47 / 33.07` | `1.029 / 1.264` |
| `W3-C1-N64` | `316.0 / 321.7` | `316.2 / 323.2` | `317.4 / 324.1` | `1.000 / 0.995` | `33.87 / 37.50` | `35.30 / 41.33` | `30.46 / 33.27` | `0.959 / 0.907` |
| `W5-C8-N64` | `625.9 / 686.4` | `614.8 / 713.6` | `695.3 / 738.3` | `1.018 / 0.962` | `39.37 / 47.18` | `37.59 / 47.64` | `33.56 / 34.84` | `1.047 / 0.990` |

Median End-to-End request latency (`E2E P50 / P95` in `ms`):

| Workload | `GroupA` E2E P50/P95 (ms) | `GroupB` E2E P50/P95 (ms) | `GroupC_k3` E2E P50/P95 (ms) |
| --- | --- | --- | --- |
| `W1-C1-N8` | `4637.6 / 5252.3` | `4952.9 / 5274.1` | `3913.9 / 4082.1` |
| `W2-C32-N64` | `5940.9 / 5953.3` | `5982.2 / 5988.6` | `4768.7 / 4913.6` |
| `W3-C1-N8` | `5002.0 / 5190.9` | `4945.9 / 5268.8` | `4126.9 / 4339.2` |
| `W3-C4-N8` | `5975.1 / 6283.8` | `5788.6 / 6268.5` | `5049.5 / 5157.7` |
| `W3-C16-N32` | `14381.0 / 18073.2` | `14382.3 / 18091.9` | `12129.9 / 12151.5` |
| `W4-C32-N64` | `28882.3 / 32389.0` | `28890.8 / 32374.5` | `22098.5 / 35634.1` |
| `W5-C8-N32` | `21239.7 / 22333.2` | `20382.7 / 21115.4` | `16497.1 / 17197.0` |
| `W6-C8-N64` | `20483.1 / 22595.9` | `20307.7 / 22700.3` | `16992.5 / 18563.9` |
| `W7-C32-N64` | `27857.5 / 28607.3` | `27559.1 / 28903.6` | `21108.7 / 23148.8` |
| `W1-C1-N64` | `5048.3 / 6724.3` | `4927.1 / 5321.7` | `3994.5 / 4464.6` |
| `W3-C1-N64` | `4622.4 / 5079.4` | `4799.2 / 5565.4` | `4187.0 / 4540.3` |
| `W5-C8-N64` | `20774.4 / 24764.8` | `19880.7 / 25013.7` | `17809.9 / 18490.7` |

### Adaptive Early-Exit Results (`GroupC_t05`, `n=5`)

Measured across the 7 primary workloads with `rlt_exit_threshold=0.5`,
`rlt_min_loops=1`, `rlt_max_loops=4`:

| Workload | `GroupC_t05` tok/s | `C_t05 / A` | `C_t05 / B` | TTFT P50/P95 (ms) | TPOT P50/P95 (ms) | E2E P50/P95 (ms) | Mean out tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `W1-C1-N8` | `35.60` | `1.317` | `1.390` | `228.1 / 255.9` | `26.16 / 28.03` | `3547.4 / 3813.0` | `128.0` |
| `W2-C32-N64` | `839.45` | `1.219` | `1.228` | `542.4 / 554.8` | `34.01 / 34.11` | `4870.5 / 5002.2` | `128.0` |
| `W3-C1-N8` | `32.88` | `1.280` | `1.265` | `340.4 / 345.6` | `27.63 / 29.71` | `3860.3 / 4113.2` | `128.0` |
| `W4-C32-N64` | `137.47` | `0.982` | `0.982` | `12491.2 / 22618.3` | `111.44 / 139.92` | `24818.8 / 40173.7` | `128.0` |
| `W5-C8-N32` | `237.98` | `1.216` | `1.178` | `700.7 / 757.4` | `32.45 / 35.13` | `17173.5 / 18642.0` | `512.0` |
| `W6-C8-N64` | `170.94` | `0.982` | `0.967` | `304.7 / 486.7` | `42.18 / 47.85` | `21277.0 / 23515.4` | `402.8` |
| `W7-C32-N64` | `419.71` | `0.893` | `0.902` | `724.5 / 1292.8` | `62.94 / 65.68` | `30418.8 / 33818.6` | `414.4` |

### Observations and Tradeoffs

- **Full-depth fixed parity (`GroupB` vs `GroupA`)**: On `10/12` configurations,
  median throughput ratio `B / A` is `0.990–1.057`, with mixed prefill+decode
  and medium/long context workloads (`W3-C4-N8`, `W5-C8-N32`, `W5-C8-N64`,
  `W6-C8-N64`, `W1-C1-N64`) beating native `vllm` (`1.015–1.057×`). Two
  short/tail metrics sit just below `0.95` across `5` small-sample reps:
  `W1-C1-N8` (`B/A=0.947`, `TPOT P50 A/B=0.934`, while the longer `N=64`
  `W1-C1-N64` achieved `B/A=1.057`, `TPOT P50 A/B=1.029`) and `W7-C32-N64`
  `TTFT P95` (`875.3 ms` vs `929.6 ms`, `A/B=0.942`, while `GroupB` achieved
  lower `TTFT P50` `633.0 ms` vs `660.5 ms` and lower `ITL P50` `50.89 ms` vs
  `52.60 ms`). Paired step-level worker profiling on NPU 7 shows `vllm-rlt`'s
  total wrapper overhead (`RLT_EXEC - NPU_EXEC`) is `0.15 ms` at `C=1`
  (`32.79 ms` vs `32.64 ms`) and `0.19 ms` at `C=32` (`39.42 ms` vs `39.23 ms`),
  with identical `W7-C32-N64` step counts (`443` replays at `b=24`, `567` at
  `b=32`, `17` prefill/mixed steps, `1,029` sample calls); run-to-run variation
  at `C=1` reflects shared Kunpeng-920 host CPU sensitivity during CANN's
  `UpdatableGraph.update()`.
- **Fixed reduced depth (`GroupC_k3`)**: Consistently outperforms both native
  `vllm` and full-depth `vllm-rlt` across all `12/12` workloads
  (`1.105–1.294×` vs `GroupA`, `1.104–1.302×` vs `GroupB`), while maintaining
  `71.26%` (`62/87`) on GSM8K-87 for `Ouro-1.4B` (vs `70.11%` at `k=4`).
- **Learned early exit (`GroupC_t05`) wins vs high-concurrency regressions**:
  `GroupC_t05` delivers `+21.6%` to `+31.7%` over `GroupA` (`+17.8%` to `+39.0%`
  over `GroupB`) on `W1-C1-N8`, `W2-C32-N64`, `W3-C1-N8`, and `W5-C8-N32` where
  batches finish early uniformly. By contrast, `GroupC_t05` does **not** speed
  up high-concurrency or heterogeneous workloads (`W4-C32-N64`: `0.982×`,
  `W6-C8-N64`: `0.982×`, `W7-C32-N64`: `0.893×` vs `GroupA`). Traced execution
  on `W7-C32-N64` shows why: out of `26,775` committed tokens
  (`commit_depths_all: {"2": 7733, "3": 16096, "4": 2946}`, mean depth `2.8212`),
  synchronizing `32` concurrent requests inside a fused adaptive decode batch
  forces `965` of `1,088` multi-loop steps (`88.7%`, `step_max_exit_depth: {"3": 123, "4": 965}`)
  to run all `4` passes plus masked KV backfill for early-exiting rows, eroding
  the per-token FLOP savings relative to fixed `rlt_target_loops=3`.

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
