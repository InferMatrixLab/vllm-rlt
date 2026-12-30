# Nanbeige4.2-3B

[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) is a compact
recurrent dense language model. All 22 decoder layers form the recurrent Core,
executed as two fixed passes per token; there is no Prelude, Coda, variable
depth, or learned exit. The checkpoint stores Llama-layout weights once and
shares the projections across both passes, so RLT executes 44 layer visits while
loading 22 layers of weights.

This recipe covers single-GPU BF16 text serving, paired RFC #236 evaluation on
an NVIDIA RTX 5090 (CUDA 13 stack), and greedy-parity validation. For
installation, see [Getting Started](../getting-started.md).

## Model Overview

| Property | Value |
| --- | --- |
| Checkpoint | `Nanbeige/Nanbeige4.2-3B` |
| Architecture | Recurrent dense decoder (Llama-compatible weights) |
| Layers | 22 physical, 2 fixed Core passes (no Prelude or Coda) |
| Total parameters | approximately 3.1B |
| Hidden size | 3,072 |
| Attention | 48 query heads, 8 KV heads, head dimension 128 |
| MLP intermediate size | 10,752 |
| RoPE theta | 7e7 |
| Final norm | applied at the end of each pass (`skip_loop_final_norm` false) |
| Weight precision | BF16 |

The adapter lives under `vllm_rlt/models/nanbeige/` (`layout.py`, `model.py`,
`model_state.py`) and registers `LoopNanbeigeForCausalLM` for the
`NanbeigeForCausalLM` architecture. It inherits vLLM's `LlamaForCausalLM` and
`LlamaDecoderLayer`, so weight loading needs no custom mapping. Each layer keeps
shared projections and one extra attention module per additional pass
(`model.layers.N.pass_caches.M`), giving every Core pass an independent KV
cache.

## Loop execution

Core 0 and Core 1 are scheduled separately through the shared RLT async
scheduler. The model preserves each span's intermediate hidden state between
passes and samples after Core 1. There is no fused Core path and no synthetic
Coda span. The adapter uses `CachedAttnMetadataMixin` and the default
`LoopGraphCapture` for loop CUDA Graphs: FULL graphs for decode and PIECEWISE
segments split at the attention break for prefill. Piecewise segments hold the
row-wise projection/MLP kernels, while attention runs eagerly against the live
forward-context metadata. With `cudagraph_mode=NONE` the model runs eager.

## Quick Start

### Start the server

```bash
vllm-rlt serve ./Nanbeige4.2-3B \
  --served-model-name nanbeige \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --enforce-eager
```

For graph execution, pass a `FULL_AND_PIECEWISE` compilation config:

```bash
vllm-rlt serve ./Nanbeige4.2-3B \
  --served-model-name nanbeige \
  --trust-remote-code --dtype bfloat16 \
  --max-model-len 32768 --async-scheduling \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

### Validate output

The fixed loop is a drop-in replacement for the checkpoint's reference
semantics. Compare greedy token IDs against the same checkpoint running through
the adapter's plain full-pass path (`execution` outside the loop scheduler):

```bash
# Plain full-pass reference server (eager).
vllm serve /path/to/Nanbeige4.2-3B \
  --served-model-name nanbeige --trust-remote-code --dtype bfloat16 \
  --max-model-len 4096 --enforce-eager --port 8022

# Optimized plugin server.
vllm-rlt serve /path/to/Nanbeige4.2-3B \
  --served-model-name nanbeige --trust-remote-code --dtype bfloat16 \
  --max-model-len 4096 --enforce-eager --port 8021

RLT_NANBEIGE_PLUGIN_URL=http://127.0.0.1:8021 \
RLT_NANBEIGE_PLAIN_URL=http://127.0.0.1:8022 \
RLT_NANBEIGE_MODEL=nanbeige \
pytest tests/plugin/test_nanbeige.py -k reference
```

## RFC #236 performance

Native vLLM (A, `vllm serve` with `VLLM_PLUGINS=""`) and the plugin
(B, `vllm-rlt serve`) ran sequentially on the same physical GPU with matching
model settings, CUDA Graph configuration, KV budget, and client workloads.
The table records a clean checkout at revision `e8a9ef8` (adapter commit;
a typing-only follow-up `48db441` does not change execution).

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

The 14 workloads completed with **61/70 checks passing**. All 126
repetitions completed the expected request count with zero failures, and
within each workload the `input_lens` sequence matched across arms and
repetitions. The scorer uses the median of each per-run metric for each arm
and applies a threshold of 0.95 to throughput (B/A) and to TTFT and TPOT
P50/P95 (A/B). Latency cells show A/B in milliseconds followed by the ratio;
bold ratios are below 0.95.

| Case | Reps A/B | A tok/s | B tok/s | B/A | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | Checks |
|---|---|---|---|---|---|---|---|---|---|
| W1a | 6/6 | 103.6 | 104.1 | 1.005 | 18.8/18.9 (0.998) | 20.0/19.8 (1.008) | 9.6/9.5 (1.005) | 9.6/9.5 (1.005) | 5/5 |
| W1b | 6/6 | 103.6 | 104.1 | 1.005 | 18.6/18.5 (1.011) | **19.6/20.7 (0.947)** | 9.6/9.5 (1.005) | 9.6/9.5 (1.005) | 4/5 |
| W2 | 6/6 | 2382.2 | 2383.2 | 1.000 | 260.5/263.3 (0.989) | 299.8/297.9 (1.007) | 11.5/11.3 (1.015) | 12.9/12.9 (1.000) | 5/5 |
| W3a | 3/3 | 81.3 | 80.9 | 0.996 | 310.4/316.8 (0.980) | 313.1/319.0 (0.981) | 10.0/10.0 (0.999) | 10.0/10.0 (0.999) | 5/5 |
| W3b | 3/3 | 81.1 | 80.9 | 0.997 | 313.1/317.6 (0.986) | 316.5/321.1 (0.986) | 10.0/10.0 (0.999) | 10.0/10.0 (0.999) | 5/5 |
| W3c | 3/3 | 179.6 | 179.4 | 0.999 | 916.4/921.5 (0.994) | 1217.1/1225.6 (0.993) | 15.2/15.2 (1.000) | 19.9/18.6 (1.065) | 5/5 |
| W3d | 3/3 | 282.7 | 281.2 | 0.995 | 2467.6/2105.2 (1.172) | 4643.5/4717.8 (0.984) | 37.4/38.7 (0.967) | 51.3/50.5 (1.016) | 5/5 |
| W4 | 3/3 | 296.2 | 286.3 | 0.967 | **4489.8/5309.9 (0.846)** | 11539.8/11670.7 (0.989) | 64.2/65.2 (0.984) | **66.9/75.9 (0.882)** | 3/5 |
| W5a | 3/3 | 602.8 | 602.8 | 1.000 | 535.4/541.6 (0.988) | 548.5/544.9 (1.007) | 12.3/12.2 (1.002) | 13.1/12.3 (1.070) | 5/5 |
| W5b | 3/3 | 602.9 | 603.0 | 1.000 | 531.2/539.8 (0.984) | 545.1/543.5 (1.003) | 12.3/12.2 (1.003) | 13.1/12.3 (1.070) | 5/5 |
| W6a | 6/6 | 660.1 | 662.3 | 1.003 | **89.7/142.4 (0.630)** | **172.9/230.4 (0.750)** | 11.7/11.6 (1.004) | 12.0/11.8 (1.011) | 3/5 |
| W6b | 6/6 | 668.6 | 668.1 | 0.999 | **48.3/53.7 (0.899)** | **160.1/200.9 (0.797)** | 11.7/11.7 (1.000) | 12.0/12.0 (1.004) | 3/5 |
| W7a | 6/6 | 2307.7 | 2318.6 | 1.005 | **506.4/538.0 (0.941)** | 665.5/666.8 (0.998) | 12.6/12.7 (0.997) | 13.5/13.4 (1.006) | 4/5 |
| W7b | 6/6 | 2334.8 | 2342.2 | 1.003 | **303.4/336.0 (0.903)** | 664.0/642.3 (1.034) | 12.7/12.6 (1.009) | 13.7/13.6 (1.006) | 4/5 |

All 14 throughput gates and all 14 TPOT P50 gates passed. TPOT P95 passed
except W4. The nine failing gates are W1b TTFT P95, W4 TTFT P50 and TPOT P95,
W6a/W6b TTFT P50 and P95, W7a TTFT P50, and W7b TTFT P50. This scoped adapter
intentionally uses the shared scheduler without the former PR-specific
admission, deferral, packing-cap, or auxiliary caches, which account for the
burst-prefill latency differences.

## GPU parity

At revision `e8a9ef8`, GPU parity validation compared the optimized plugin
configuration (`FULL_AND_PIECEWISE`, 16 GiB KV budget, `max-model-len=32768`)
against the adapter's plain full-pass reference server under the upstream
worker and scheduler. Greedy token IDs matched exactly for five sequential
prompt lengths (`7, 32, 128, 600, 881` tokens, generating 48 tokens each),
four concurrent prompt lengths (`64, 160, 384, 768` tokens, generating 96
tokens each), and a post-wave reference request. The endpoint test
`pytest tests/plugin/test_nanbeige.py -k reference` passed.

Startup logs recorded 198 per-op graphs (two Core depths across 32 FULL decode
sizes and 67 PIECEWISE prefill sizes from 1 to 512).

## Reproduce the benchmarks

Use `vllm bench serve` directly with the common arguments and the 14-case
workload matrix. Run native and plugin servers sequentially on the same GPU.

```bash
export NANBEIGE_MODEL=/path/to/Nanbeige4.2-3B
export SHAREGPT_PATH=/path/to/sharegpt.json
export BENCH_VENV=/path/to/venv
export RESULTS_DIR=/path/to/new/nanbeige-results

CFG='{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256,264,272,280,288,296,304,312,320,328,336,344,352,360,368,376,384,392,400,408,416,424,432,440,448,456,464,472,480,488,496,504,512],"max_prefill_cudagraph_capture_tokens":512}'
COMMON_ARGS=(
  --served-model-name nanbeige --trust-remote-code --dtype bfloat16
  --max-model-len 32768 --async-scheduling --generation-config vllm --seed 0
  --no-enable-prefix-caching --gpu-memory-utilization 0.95
  --max-num-batched-tokens 8256 --kv-cache-memory-bytes 17179869184
  --compilation-config "$CFG"
)

VLLM_PLUGINS="" "$BENCH_VENV/bin/vllm" serve "$NANBEIGE_MODEL" \
  "${COMMON_ARGS[@]}" --port 8022
```

After the native arm finishes, stop the native server and start the plugin
server with the same common arguments.

```bash
"$BENCH_VENV/bin/vllm-rlt" serve "$NANBEIGE_MODEL" \
  "${COMMON_ARGS[@]}" --port 8021
```

Run each command while its corresponding server is live. Native order is
`W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b W1b W1a`; plugin order is
`W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b`. W1a/W1b, W2,
W6a/W6b, and W7a/W7b use six repetitions per arm; the other seven cases use
three.

```bash
run_case() {
  local case_id=$1 arm=$2 url=$3 reps=${4:-3}
  local prompt="" output="" concurrency="" requests="" dataset=()
  case "$case_id" in
    W1a) prompt=128;  output=128; concurrency=1;  requests=8  ;;
    W1b) prompt=128;  output=128; concurrency=1;  requests=64 ;;
    W2)  prompt=128;  output=128; concurrency=32; requests=64 ;;
    W3a) prompt=4096; output=128; concurrency=1;  requests=8  ;;
    W3b) prompt=4096; output=128; concurrency=1;  requests=64 ;;
    W3c) prompt=4096; output=128; concurrency=4;  requests=8  ;;
    W3d) prompt=4096; output=128; concurrency=16; requests=32 ;;
    W4)  prompt=4096; output=128; concurrency=32; requests=64 ;;
    W5a) prompt=1024; output=512; concurrency=8;  requests=32 ;;
    W5b) prompt=1024; output=512; concurrency=8;  requests=64 ;;
    W6a) concurrency=8;  requests=64  ;;
    W6b) concurrency=8;  requests=256 ;;
    W7a) concurrency=32; requests=64  ;;
    W7b) concurrency=32; requests=256 ;;
  esac
  if [[ $case_id == W6* || $case_id == W7* ]]; then
    dataset=(--dataset-name sharegpt --dataset-path "$SHAREGPT_PATH" --sharegpt-output-len 512)
  else
    dataset=(--dataset-name random --random-input-len "$prompt" --random-output-len "$output" --random-range-ratio 0 --ignore-eos)
  fi
  for rep in $(seq 1 "$reps"); do
    "$BENCH_VENV/bin/vllm" bench serve --backend openai --base-url "$url" --endpoint /v1/completions \
      --model "$NANBEIGE_MODEL" --tokenizer "$NANBEIGE_MODEL" \
      --served-model-name nanbeige --seed 0 --temperature 0 --num-warmups 8 \
      --max-concurrency "$concurrency" --request-rate inf --num-prompts "$requests" \
      --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
      --save-result --save-detailed --result-dir "$RESULTS_DIR" \
      --result-filename "$case_id-$arm-$rep.json" \
      "${dataset[@]}"
  done
}

# Native server on port 8022.
for c in W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b W1a W1b; do
  case "$c" in
    W1a|W1b|W2|W6a|W6b|W7a|W7b) reps=6 ;;
    *) reps=3 ;;
  esac
  run_case "$c" main http://127.0.0.1:8022 "$reps"
done

# After switching to the plugin server on port 8021.
for c in W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b; do
  case "$c" in
    W1a|W1b|W2|W6a|W6b|W7a|W7b) reps=6 ;;
    *) reps=3 ;;
  esac
  run_case "$c" plugin http://127.0.0.1:8021 "$reps"
done
```

For each case and metric, take the per-arm median across valid repetitions
(require zero failed requests and finite positive metrics). Throughput uses
plugin/native and latency uses native/plugin; every ratio must reach 0.95.
