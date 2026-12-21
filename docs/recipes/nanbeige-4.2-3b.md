# Nanbeige4.2-3B

[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) is a compact
recurrent dense language model. All 22 decoder layers form the recurrent Core,
executed as two fixed passes per token; there is no Prelude and no Coda weights
in the checkpoint (an engine-side CODA span is optional — see Loop execution).
The checkpoint stores Llama-layout weights once and shares the projections
across both passes, so RLT executes 44 layer visits while loading 22 layers of
weights.

This recipe covers single-GPU text serving in BF16, fixed two-pass inference,
greedy-parity validation, and strict paired RFC #236 evaluation on an NVIDIA
RTX 5090 (CUDA 13 stack). For installation, see
[Getting Started](../getting-started.md).

## Model Overview

| Property | Value |
| --- | --- |
| Checkpoint | `Nanbeige/Nanbeige4.2-3B` |
| Architecture | Recurrent dense decoder (Llama-compatible weights) |
| Layers | 22, all in the Core (no Prelude; no checkpoint Coda — engine-side CODA span optional) |
| Core passes | 2 (fixed; no variable depth or early exit) |
| Total parameters | approximately 3.1B |
| Hidden size | 3,072 |
| Attention | 48 query heads, 8 KV heads, head dimension 128 |
| MLP intermediate size | 10,752 |
| RoPE theta | 7e7 |
| Final norm | applied at the end of each pass (`skip_loop_final_norm` false) |
| Weight precision | BF16 |

The adapter is `vllm_rlt.models.nanbeige.LoopNanbeigeForCausalLM`, registered
for the `NanbeigeForCausalLM` architecture. It inherits vLLM's
`LlamaForCausalLM` so weight loading needs no custom mapping. Per-pass
attention state is stored through one extra per-layer attention module per
additional pass (`model.layers.N.self_attn.pass1`).

### Loop execution

| Mode | Prefill and first output token | Subsequent decode tokens |
| --- | --- |
| Fixed depth (only mode) | 2 passes | 2 passes |

Each pass runs all 22 layers followed by the final norm, and reads attention
only from that pass's KV cache. A step whose spans share `(depth, last_core)`
executes as one batched forward over all rows; the model masks each depth
group's inactive rows. See [Scheduling Policy](../scheduling-policy.md) and
[KV Cache](../kv-cache.md).

An Inkling-style CODA span is optional: `VLLM_RLT_NANBEIGE_CODA=1` makes the
last CORE pass stash its hidden rows and a dedicated CODA span feed them to
the logits processor, letting `LoopAsyncScheduler` look ahead and pipeline the
next CORE while the current token's CODA is still in flight. The qualified
single-GPU configuration enables it.

## Quick Start

### Start the server

```bash
vllm-rlt serve ./Nanbeige4.2-3B \
  --served-model-name nanbeige \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --enforce-eager
```

**Execution mode**: Nanbeige implements the model-level loop CUDA-graph
contract (`LoopNanbeigeModelState.create_loop_graph_capture`, see
[CUDA Graphs](../cuda-graphs.md)), so `-cc.cudagraph_mode` has an effect for
this model. With `cudagraph_mode=PIECEWISE`, the CORE passes compile into
piecewise segments split at the attention break: each captured segment holds
only the row-wise projection/MLP kernels, while attention runs outside the
graphs and reads live forward-context metadata. Piecewise capture of the
prefill CORE passes additionally requires
`VLLM_RLT_NANBEIGE_PREFILL_GRAPHS=1`; decode graphs follow the standard
`decode_cudagraph_capture_request_sizes`. With `cudagraph_mode=NONE` the model
runs eager with fused custom ops, which remains the simplest configuration for
first-pass validation.

### Validate output

The fixed loop is a drop-in replacement for the checkpoint's reference
semantics. Compare greedy token ids against the same checkpoint running through
the transformers remote code, or against the plugin model with the loop
scheduler disabled (plain full-pass path). The repository test
`tests/plugin/test_nanbeige.py` drives this comparison through two `vllm-rlt
serve` endpoints:

```bash
RLT_NANBEIGE_PLUGIN_URL=http://localhost:8001 \
RLT_NANBEIGE_PLAIN_URL=http://localhost:8002 \
RLT_NANBEIGE_REFERENCE_TOKENS=<comma-separated ids> \
pytest tests/plugin/test_nanbeige.py -k reference
```

Validation completed for this port: 48/48 greedy tokens for the prompt
“请用一句话介绍你自己。” identical across four independent paths — vLLM 0.32
GPU with the `num_attn_module` patch, vLLM 0.35.0rc0 CPU, vLLM 0.34 GPU
fallback, and the plugin fixed-loop scheduler on GPU. The strict
qualification configuration was additionally rechecked on GPU against the
plain full-pass reference for sequential prompts of 7/32/128/600/881 tokens
and a four-request concurrent wave of 64/160/384/768-token prompts
(all exact greedy token matches; parity job 3251 on rebased head
`a688859`; see the scorecard).

## Performance notes

Fixed two-pass decode visits 44 layers per token, roughly doubling per-token
layer compute versus the 22-layer weight footprint, while attention reuses two
per-pass KV caches. The current strict paired single-GPU RFC #236 run (14
cases × 5 metrics, plugin vs native `vllm serve`, same job and physical GPU)
scores **70 / 70** checks passing. The full scorecard, per-case medians,
ratios, environment, and protocol are in
[nanbeige-5090-rfc-native-70-strict.md](nanbeige-5090-rfc-native-70-strict.md).

Highlights from the strict paired run (`A` = native vLLM, `B` = plugin):

- Throughput gate B/A ≥ 0.95 passes in all 14 cases, including W4 295.3 vs
  297.3 tok/s and W3d 279.0 vs 282.6 tok/s under KV pressure.
- TTFT p50/p95 gates A/B ≥ 0.95 pass in every case; long-prompt concurrent
  cases remain ahead of native (W3d p50 1920.3 vs 2015.1 ms, W5a 352.7 vs
  496.7 ms, W5b 346.4 vs 533.4 ms), and ShareGPT W6/W7 stay ahead on TTFT p95.
- TPOT p50/p95 gates A/B ≥ 0.95 pass in every case; the closest cells are W2
  TTFT p50 (275.9 vs 265.0 ms, ratio 0.961), W4 TPOT p95 (69.4 vs 66.7 ms,
  ratio 0.962), and W5b TPOT p50 (12.7 vs 12.3 ms, ratio 0.973).
- High-variance online cases W1a/W1b, W2, W6a/W6b, and W7a/W7b use 6 paired
  reps per arm; the other 7 cases use 3/3.

## Strict RFC #236 qualification (RTX 5090, 70/70)

The canonical qualification pairs native vLLM (`vllm serve`,
`VLLM_PLUGINS=""`) and the plugin (`vllm-rlt serve`) in the same Slurm job on
the same physical GPU with identical server arguments, compilation/CUDA Graph
configuration, KV budget, and client workload.

| Item | Value |
| --- | --- |
| GPU / driver | 1 × NVIDIA GeForce RTX 5090 (32 GB) / 595.99.02 |
| Stack | Python 3.12.16, `torch 2.14.0+cu130`, CUDA toolkit 13.2, `vllm 0.35.0rc0`, `transformers 5.24.1`, `flashinfer-python 0.7.6`, `triton 3.8.0` |
| Model | `Nanbeige/Nanbeige4.2-3B`, BF16, TP=1, block size 64, FlashAttention 2 |
| KV cache | `--kv-cache-memory-bytes 17179869184` (16 GiB); both arms report 95,296 tokens |
| Common args | `--trust-remote-code --dtype bfloat16 --max-model-len 32768 --async-scheduling --generation-config vllm --seed 0 --no-enable-prefix-caching --gpu-memory-utilization 0.95 --max-num-batched-tokens 8256` |
| Compilation | shared `FULL_AND_PIECEWISE`, decode request sizes `[1..32]`, prefill token sizes `[1,2,4,8,...,512]`, `max_prefill_cudagraph_capture_tokens=512` |
| Client | 14 RFC #236 cases, `vllm bench serve`, 8 warmups, seed 0, temperature 0, `request-rate inf`, P50/P95/P99; W1–W5 `--ignore-eos`, W6/W7 ShareGPT with EOS |
| Aggregation | per-metric median over all reps per arm; gate 0.95 per cell |
| Reps | W1a/W1b, W2, W6a/W6b, W7a/W7b: 6 paired reps per arm; W3a/W3b/W3c/W3d/W4/W5a/W5b: 3/3 |
| Scheduling / results | Slurm job `3252`, `--gres=gpu:1`, native then plugin on one RTX 5090; `/data/wym/bench-results/strict-paired-3252/` |
| Code head | `a688859` (`vllm-rlt-plugin2`, rebased onto upstream `7a4070d` / PR #263) |

Plugin runtime environment:

```bash
export VLLM_RLT_NANBEIGE_COMPILE=1
export VLLM_RLT_NANBEIGE_CODA=1
export VLLM_RLT_NANBEIGE_PREFILL_GRAPHS=1
export VLLM_RLT_FUSED_CORE=1
export VLLM_RLT_FUSED_CORE_CODA=1
export VLLM_RLT_FUSED_PREFILL=1
export VLLM_RLT_FUSED_CORE_AWAIT=1
export VLLM_RLT_EMIT_FIRST=1
export VLLM_RLT_EARLY_PIN=1
export VLLM_RLT_CACHE_FIRST=1
export VLLM_RLT_SMALL_PREFILL_PACK_CAP=256
export VLLM_RLT_ENTRY_LOOKAHEAD=-1
export VLLM_RLT_NO_CROSS_DEPTH=1
export VLLM_RLT_LATE_HOLD=0
export VLLM_RLT_DEFER_NEW_PREFILL=1
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS=2
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE=1
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES=24
export VLLM_RLT_PACK_TOKEN_CAP=5120
export VLLM_RLT_PACK_TOKEN_CAP_MAX_PROMPT=1024
export VLLM_RLT_PACK_TOKEN_CAP_LONG=4224
export VLLM_RLT_PACK_TOKEN_CAP_LONG_MIN_STATES=8
export VLLM_RLT_PACK_TOKEN_CAP_PRESSURE=0
export VLLM_RLT_PACK_TOKEN_CAP_PRESSURE_FULL=1
export VLLM_RLT_SHORT_PREFILL_PACK_CAP=640
export VLLM_RLT_PREFILL_TAIL_HOLD=3
export VLLM_RLT_PREFILL_TAIL_HOLD_MIN_STATES=16
export VLLM_RLT_SKIP_POS_RESYNC=1
export VLLM_RLT_NANBEIGE_COMPILE_LOWER=1
```

Result: **70 / 70 checks PASS**. W1a, W1b, W2, W6a, W6b, W7a, and W7b use
6 paired reps per arm; the other 7 cases use 3 paired reps per arm. All 14
cases verified identical `input_lens` across both arms and all repetitions.

| Case | reps A/B | A tok/s | B tok/s | B/A | TTFT p50 A/B (A/B) | TTFT p95 | TPOT p50 | TPOT p95 | pass |
|---|---|---|---|---|---|---|---|---|---|
| W1a | 6/6 | 103.4 | 103.8 | 1.00 | 18.5/19.0 (0.98) | 19.6/19.7 (1.00) | 9.6/9.6 (1.00) | 9.6/9.6 (1.00) | 5/5 |
| W1b | 6/6 | 103.4 | 103.9 | 1.00 | 18.5/18.2 (1.02) | 19.3/19.0 (1.02) | 9.6/9.6 (1.00) | 9.6/9.6 (1.00) | 5/5 |
| W2 | 6/6 | 2368.2 | 2370.2 | 1.00 | 265.0/275.9 (0.96) | 296.3/297.4 (1.00) | 11.5/11.4 (1.01) | 12.7/12.9 (0.99) | 5/5 |
| W3a | 3/3 | 81.0 | 80.9 | 1.00 | 311.0/314.9 (0.99) | 313.1/316.3 (0.99) | 10.0/10.0 (1.00) | 10.0/10.0 (1.00) | 5/5 |
| W3b | 3/3 | 81.0 | 80.8 | 1.00 | 312.4/316.4 (0.99) | 315.3/319.5 (0.99) | 10.0/10.0 (1.00) | 10.0/10.0 (1.00) | 5/5 |
| W3c | 3/3 | 179.4 | 179.1 | 1.00 | 911.9/918.4 (0.99) | 1212.6/1221.7 (0.99) | 15.3/15.2 (1.00) | 19.9/19.9 (1.00) | 5/5 |
| W3d | 3/3 | 282.6 | 279.0 | 0.99 | 2015.1/1920.3 (1.05) | 4634.9/4585.3 (1.01) | 39.8/37.7 (1.06) | 52.6/52.8 (1.00) | 5/5 |
| W4 | 3/3 | 297.3 | 295.3 | 0.99 | 4465.6/4512.3 (0.99) | 11495.6/11578.5 (0.99) | 64.0/64.0 (1.00) | 66.7/69.4 (0.96) | 5/5 |
| W5a | 3/3 | 599.3 | 599.3 | 1.00 | 496.7/352.7 (1.41) | 540.9/553.4 (0.98) | 12.4/12.7 (0.98) | 13.2/13.2 (1.00) | 5/5 |
| W5b | 3/3 | 599.2 | 600.2 | 1.00 | 533.4/346.4 (1.54) | 543.1/535.2 (1.01) | 12.3/12.7 (0.97) | 13.2/13.2 (1.00) | 5/5 |
| W6a | 6/6 | 655.9 | 658.2 | 1.00 | 99.2/75.0 (1.32) | 172.9/137.9 (1.25) | 11.8/11.8 (1.00) | 12.0/12.0 (1.00) | 5/5 |
| W6b | 6/6 | 663.9 | 664.0 | 1.00 | 51.1/47.8 (1.07) | 158.0/105.0 (1.50) | 11.7/11.7 (1.00) | 12.1/12.1 (1.00) | 5/5 |
| W7a | 6/6 | 2305.1 | 2317.1 | 1.01 | 501.0/406.0 (1.23) | 660.8/579.9 (1.14) | 12.7/12.8 (0.99) | 13.6/13.4 (1.02) | 5/5 |
| W7b | 6/6 | 2324.1 | 2338.1 | 1.01 | 305.8/226.9 (1.35) | 575.3/501.1 (1.15) | 12.8/12.8 (1.00) | 13.7/13.7 (1.00) | 5/5 |

## Deployment and troubleshooting notes

Notes from running this port in the current canonical environment (x86_64,
single RTX 5090 / sm_120, driver 595.99.02, CUDA toolkit 13.2,
`torch 2.14.0+cu130`, `vllm 0.35.0rc0`, Python 3.12.16, `transformers 5.24.1`,
`flashinfer-python 0.7.6`, `triton 3.8.0`).

### EngineCore exits 255 with no output

vLLM 0.35 spawns the EngineCore child through `vllm/utils/numa_wrapper.sh`
*inside the installed package* (the spawn executable is swapped via
`_VLLM_INTERNAL_NUMACTL_ARGS` / `_VLLM_INTERNAL_NUMACTL_PYTHON_EXECUTABLE`).
A wheel built from source can drop this shell data file; the child then
exec-fails instantly and exits 255 with zero output, which looks like a fork
problem but is not. Check that
`<venv>/lib/python3.12/site-packages/vllm/utils/numa_wrapper.sh` exists and is
executable, and copy it from the vLLM source tree if missing.

### Token-id prompts over HTTP

`/v1/completions` on vLLM 0.35 rejects a `prompt_token_ids` field with HTTP
400. Pass token ids as a JSON array in the standard `prompt` field instead.
The server prepends the tokenizer BOS, so strip the leading ids (166100,
152343 for this checkpoint) before comparing against a reference sequence.

### Newline escaping in the old engine's HTTP output

The vllm-rlt main standalone engine emits the literal six-character string
`<0x0A>` wherever a newline token appears in `/v1/completions` text, while
the plugin arm emits a real `\n`. When diffing outputs across engines,
normalize `'<0x0A>'` → newline first.

### Greedy parity gate

BF16 serving shows late-token argmax jitter on near-tied logits relative to
the transformers reference — stock vLLM matches only 42/48 tokens on the
validation prompt. Qualify the port as: **first 40 tokens exact and at least
42/48 total**. Both stock and plugin arms show the same jitter, so it is not
loop-specific. Always compare token ids numerically.

### Pinned CUDA 13 / sm_120 build note

The canonical environment uses `torch 2.14.0+cu130` with the CUDA 13.2
toolkit (`/usr/local/cuda-13.2`) and builds `vllm 0.35.0rc0` from its source
tag with `TORCH_CUDA_ARCH_LIST=12.0`. The earlier cu129 / driver 575.x
workaround is historical and is not used for qualification.

### Sizing max_num_seqs

vllm-rlt main's engine defaults to 8 concurrent sequences; vLLM 0.35 raises
the default to 256. Set the arm's concurrency budget explicitly when comparing
engines, or throughput numbers measure the cap rather than the engine.

### Shared hosts and small `/tmp`

Pin `TMPDIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, and
`TORCHINDUCTOR_CACHE_DIR` to a large workspace path. Under Slurm, let the
scheduler assign `CUDA_VISIBLE_DEVICES`; do not hardcode a GPU index in the
script.

## Reproduce the benchmarks

Set up the two servers sequentially on one GPU with identical common
arguments:

```bash
MODEL=/path/to/Nanbeige4.2-3B
VENV=/path/to/venv                 # e.g. /home/wym/venvs/nanbeige-rlt
export NANBEIGE_MODEL="$MODEL"
export RLT_BENCH_VENV="$VENV"
export RLT_SHAREGPT_PATH=/path/to/sharegpt.json
CFG='{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256,264,272,280,288,296,304,312,320,328,336,344,352,360,368,376,384,392,400,408,416,424,432,440,448,456,464,472,480,488,496,504,512],"max_prefill_cudagraph_capture_tokens":512}'
COMMON_ARGS=(
  --served-model-name nanbeige --trust-remote-code --dtype bfloat16
  --max-model-len 32768 --async-scheduling --generation-config vllm --seed 0
  --no-enable-prefix-caching --gpu-memory-utilization 0.95
  --max-num-batched-tokens 8256 --kv-cache-memory-bytes 17179869184
  --compilation-config "$CFG"
)

# Arm A: native vLLM
VLLM_PLUGINS="" "$VENV/bin/vllm" serve "$MODEL" "${COMMON_ARGS[@]}" --port 8022

# Arm B: plugin (final strict qualification environment)
export VLLM_RLT_NANBEIGE_COMPILE=1 VLLM_RLT_NANBEIGE_CODA=1 \
  VLLM_RLT_NANBEIGE_PREFILL_GRAPHS=1 VLLM_RLT_FUSED_CORE=1 \
  VLLM_RLT_FUSED_CORE_CODA=1 VLLM_RLT_FUSED_PREFILL=1 \
  VLLM_RLT_FUSED_CORE_AWAIT=1 VLLM_RLT_EMIT_FIRST=1 VLLM_RLT_EARLY_PIN=1 \
  VLLM_RLT_CACHE_FIRST=1 VLLM_RLT_SMALL_PREFILL_PACK_CAP=256 \
  VLLM_RLT_ENTRY_LOOKAHEAD=-1 VLLM_RLT_NO_CROSS_DEPTH=1 \
  VLLM_RLT_LATE_HOLD=0 VLLM_RLT_DEFER_NEW_PREFILL=1 \
  VLLM_RLT_DEFER_NEW_PREFILL_STEPS=2 \
  VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE=1 \
  VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES=24 \
  VLLM_RLT_PACK_TOKEN_CAP=5120 VLLM_RLT_PACK_TOKEN_CAP_MAX_PROMPT=1024 \
  VLLM_RLT_PACK_TOKEN_CAP_LONG=4224 \
  VLLM_RLT_PACK_TOKEN_CAP_LONG_MIN_STATES=8 \
  VLLM_RLT_PACK_TOKEN_CAP_PRESSURE=0 \
  VLLM_RLT_PACK_TOKEN_CAP_PRESSURE_FULL=1 \
  VLLM_RLT_SHORT_PREFILL_PACK_CAP=640 VLLM_RLT_SKIP_POS_RESYNC=1 \
  VLLM_RLT_PREFILL_TAIL_HOLD=3 VLLM_RLT_PREFILL_TAIL_HOLD_MIN_STATES=16 \
  VLLM_RLT_NANBEIGE_COMPILE_LOWER=1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$VENV/bin/vllm-rlt" serve "$MODEL" "${COMMON_ARGS[@]}" --port 8021
```

Run each case against the corresponding server and score the result directory:

```bash
RLT_BENCH_OUTPUT=<out-dir> bash scripts/run_serving_nanbeige.sh W2 main http://127.0.0.1:8022 3
RLT_BENCH_OUTPUT=<out-dir> bash scripts/run_serving_nanbeige.sh W2 plugin http://127.0.0.1:8021 3
"$VENV/bin/python" scripts/score70_rfc.py <out-dir>
```

Gate aggregation: median per metric across repetitions; throughput B/A ≥ 0.95;
TTFT A/B ≥ 0.95; TPOT A/B ≥ 0.95.

The current strict paired single-GPU result is **70/70** under the
configuration above; full details are in
[nanbeige-5090-rfc-native-70-strict.md](nanbeige-5090-rfc-native-70-strict.md).
