# Nanbeige4.2-3B

[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) is a compact
recurrent dense language model. All 22 decoder layers form the recurrent Core,
executed as two fixed passes per token; there is no Prelude and no Coda weights
in the checkpoint (an engine-side CODA span is optional — see Loop execution).
The checkpoint stores Llama-layout weights once and shares the projections
across both passes, so RLT executes 44 layer visits while loading 22 layers of
weights.

This recipe covers single-GPU text serving in BF16, fixed two-pass inference,
greedy-parity validation, and paired RFC #236 evaluation on an NVIDIA
RTX 5090 (CUDA 13 stack). For installation, see
[Getting Started](../getting-started.md).

Nanbeige passed **70/70 RFC #236 performance checks** on one RTX 5090.
[Per-workload results](#rfc-236-performance) · [GPU parity](#gpu-parity)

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
`tests/plugin/test_nanbeige.py` compares the plugin endpoint with a plain
full-pass reference endpoint.

```bash
RLT_NANBEIGE_PLUGIN_URL=http://localhost:8001 \
RLT_NANBEIGE_PLAIN_URL=http://localhost:8002 \
pytest tests/plugin/test_nanbeige.py -k reference
```

## RFC #236 performance

Native vLLM (A, `vllm serve` with `VLLM_PLUGINS=""`) and the plugin
(B, `vllm-rlt serve`) ran sequentially on the same physical GPU with
matching model settings, CUDA Graph configuration, KV budget, and client
workloads. The performance and GPU parity runs used a clean checkout of
`a68885938866cab4fcabc4b9d7c7ec2b09b78cc7` based on upstream `7a4070d`,
which includes PR #263.

| Item | Value |
| --- | --- |
| GPU / driver | 1 × NVIDIA GeForce RTX 5090 (32 GB) / 595.99.02 |
| Stack | Python 3.12.16, `torch 2.14.0+cu130`, CUDA toolkit 13.2, `vllm 0.35.0rc0`, `vllm-rlt 0.2.0`, `transformers 5.24.1`, `flashinfer-python 0.7.6`, `triton 3.8.0` |
| Model | `Nanbeige/Nanbeige4.2-3B`, BF16, TP=1, block size 64, FlashAttention 2 |
| KV cache | `--kv-cache-memory-bytes 17179869184` (16 GiB); both arms report 95,296 tokens |
| Common args | `--trust-remote-code --dtype bfloat16 --max-model-len 32768 --async-scheduling --generation-config vllm --seed 0 --no-enable-prefix-caching --gpu-memory-utilization 0.95 --max-num-batched-tokens 8256` |
| Compilation | shared `FULL_AND_PIECEWISE`, decode request sizes `[1..32]`, prefill token sizes `[1,2,4,8,...,512]`, `max_prefill_cudagraph_capture_tokens=512` |
| Client | `vllm bench serve`, 8 warmups, seed 0, temperature 0, `request-rate inf`, TTFT/TPOT/ITL P50/P95/P99. W1–W5 use `--ignore-eos` and W6/W7 allow EOS. |
| ShareGPT corpus | `sharegpt.json` (94,145 conversations), SHA-256 `014bcc3352fd62df5bbb7fb8af9b4fd12f87bb8a2b48a147789f245176ac8e4f` |

The benchmark used vLLM `0.35.0rc0` built from its source tag with
CUDA 13.2 and `TORCH_CUDA_ARCH_LIST=12.0` for the RTX 5090.

The 14 workloads passed **70/70 checks**. The scorer uses the median of
each per-run metric for each arm, then applies a threshold of 0.95 to
throughput (B/A) and to TTFT and TPOT P50/P95 (A/B). Ratios use unrounded
medians. The closest ratios were W2 TTFT P50 (0.9607) and W4 TPOT P95
(0.9616). Latency cells show A/B in milliseconds followed by the ratio.

All 126 repetitions completed the expected request count with zero failures.
Within each workload, the `input_lens` sequence matched across arms and
repetitions. The scorer requires at least three valid repetitions per arm
and fails a workload if any of its repetition files is invalid.

| Case | Reps A/B | A tok/s | B tok/s | B/A | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | Checks |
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

The native arm ended with W1b/W1a and the plugin arm began with W1a/W1b
to keep the short serial measurements close together. The measured plugin
configuration uses KV-pressure-aware prefill deferral for W4, a dedicated
pack cap for long prompts such as W3d, and short-prefill packing and tail
holding for variable-length bursts such as W6/W7.
[Reproduce the benchmarks](#reproduce-the-benchmarks)

## GPU parity

At the measured revision, the qualified plugin configuration matched the
plain full-pass adapter's greedy token IDs exactly across the following
real-checkpoint requests.

| Requests | Input lengths (tokens) | Output tokens per request |
| --- | --- | --- |
| Five sequential requests | 7, 32, 128, 600, 881 | 48 |
| Four concurrent requests | 64, 160, 384, 768 | 96 |

A reference request after the concurrent wave also matched in the
[endpoint test](../../tests/plugin/test_nanbeige.py). The optimized server
logged 297 per-op graphs covering FULL decode sizes 1–32 and PIECEWISE
prefill sizes up to 512.

Set `VLLM_RLT_NANBEIGE_STATS=1` to record execution-path counts or
set `VLLM_RLT_GRAPHTRACE` to a log file path to trace replay and fallback.
A separate diagnostic run recorded FULL decode and PIECEWISE prefill replays
as well as eager fallback for prefill spans above the 512-token capture cap.

## Reproduce the benchmarks

Run the servers sequentially on one GPU. Set these variables in the server
and client shells, then define the common arguments in the server shell.

```bash
export NANBEIGE_MODEL=/path/to/Nanbeige4.2-3B
export RLT_BENCH_VENV=/path/to/venv
export RLT_SHAREGPT_PATH=/path/to/sharegpt.json
```

```bash
CFG='{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256,264,272,280,288,296,304,312,320,328,336,344,352,360,368,376,384,392,400,408,416,424,432,440,448,456,464,472,480,488,496,504,512],"max_prefill_cudagraph_capture_tokens":512}'
COMMON_ARGS=(
  --served-model-name nanbeige --trust-remote-code --dtype bfloat16
  --max-model-len 32768 --async-scheduling --generation-config vllm --seed 0
  --no-enable-prefix-caching --gpu-memory-utilization 0.95
  --max-num-batched-tokens 8256 --kv-cache-memory-bytes 17179869184
  --compilation-config "$CFG"
)

VLLM_PLUGINS="" "$RLT_BENCH_VENV/bin/vllm" serve "$NANBEIGE_MODEL" \
  "${COMMON_ARGS[@]}" --port 8022
```

After the native benchmark finishes, stop the native server and start the
plugin server using the same common arguments.

```bash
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
  "$RLT_BENCH_VENV/bin/vllm-rlt" serve "$NANBEIGE_MODEL" \
    "${COMMON_ARGS[@]}" --port 8021
```

In the client shell, use the same fresh result directory for both arms.
Run each command while its corresponding server is live. The commands use
the measured case order and repetition counts.

```bash
export RLT_BENCH_OUTPUT=/path/to/new/nanbeige-results

run_arm() {
  local arm=$1 url=$2 case_id reps
  shift 2
  for case_id in "$@"; do
    case "$case_id" in
      W1a|W1b|W2|W6a|W6b|W7a|W7b) reps=6 ;;
      *) reps=3 ;;
    esac
    bash scripts/run_serving_nanbeige.sh "$case_id" "$arm" "$url" "$reps" || return
  done
}

# Native server on port 8022.
run_arm main http://127.0.0.1:8022 W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b W1b W1a

# After switching to the plugin server on port 8021.
run_arm plugin http://127.0.0.1:8021 W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b

"$RLT_BENCH_VENV/bin/python" scripts/score70_rfc.py "$RLT_BENCH_OUTPUT"
```
