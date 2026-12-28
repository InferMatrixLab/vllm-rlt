# Ouro on CUDA

Ouro runs four recurrent passes through shared transformer weights. This
recipe covers single-GPU BF16 serving, request-level decode budgets and the
benchmark settings qualified on H20e. [Getting started](../getting-started.md)

| Checkpoint | Qualified revision |
| --- | --- |
| [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) | `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` |
| [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking/tree/3aaa2224253a92ca45cf2e3d427c360e1ef9c93d) | `3aaa2224253a92ca45cf2e3d427c360e1ef9c93d` |
| [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) | `1ed04250da1a9936042725d302e81c8fa2ab5abd` |
| [Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/tree/f1edd81e7ac41355db670500ceaf204e0f73af68) | `f1edd81e7ac41355db670500ceaf204e0f73af68` |

## Quick start

`vllm-rlt serve` defaults to per-pass async scheduling, which returns to the
scheduler after every Ouro Core pass and pipelines terminal Core receipts
across prompt chunks and deterministic decode tokens. Start with eager
serving, then use the [graph launch settings](#launch-settings) for
performance runs.

```bash
model_repo=ByteDance/Ouro-1.4B
revision=574fa66cb8bf5abdc979642d01cf2b79b16bfab1
checkpoint="$PWD/Ouro-1.4B"
hf download "$model_repo" --revision "$revision" --local-dir "$checkpoint"

VLLM_PLUGINS=rlt vllm-rlt serve "$checkpoint" \
  --served-model-name ouro --trust-remote-code --dtype bfloat16 \
  --attention-backend TRITON_ATTN --max-model-len 8192 --enforce-eager
```

Prefill and the first output token use four passes. Subsequent tokens use
four passes by default. Set `vllm_xargs.rlt_target_loops` to 1–4 for a fixed
decode budget. The learned gate instead takes `rlt_exit_threshold` and
optional `rlt_min_loops` and `rlt_max_loops`. The gate backfills deeper KV
when a later token may use it. Under KV pressure, reserve enough slots for
the working set of shorter-budget or learned-gate requests, which cannot
be replayed at full depth. [Loop options](../serving.md#request-level-loop-options) ·
[KV cache](../kv-cache.md#ouro-early-exit)

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouro","prompt":"What is six times three?",
       "temperature":0,"max_tokens":128,
       "vllm_xargs":{"rlt_target_loops":3}}'
```

On a Thinking checkpoint, use `/v1/chat/completions` with
`chat_template_kwargs.enable_thinking` set to `true` to include the
checkpoint's opening reasoning marker.

## Online sparse decode

Sparse decode defaults to `off`. For fixed, full-loop decode on one CUDA GPU,
use BF16 weights and KV, TP1, full causal attention (no sliding window), and
at least three passes. Keep the default loop budget and disable prefix caching.

```bash
VLLM_PLUGINS=rlt VLLM_KV_CACHE_LAYOUT=LBNHC vllm-rlt serve "$checkpoint" \
  --trust-remote-code --dtype bfloat16 --attention-backend TRITON_ATTN \
  --no-enable-prefix-caching --tensor-parallel-size 1 \
  --additional-config '{"rlt_ouro_sparse_mode":"online","rlt_ouro_sparse_ratio":0.1}'
```

Pass 2 selects the highest-scoring fraction of visible tokens per head.
Passes 3 and 4 recompute attention on that set and reuse the remaining
contribution. The ratio defaults to `0.1` and accepts values in `(0, 1]`.
Prefill, mixed-depth batches and batches with missing references or adaptive
exits use dense attention. Uniform decode supports FULL CUDA Graphs.
Smaller fractions can reduce KV reads and change generated text. Selection
and reference storage cost time and memory, especially for short contexts.

## Launch settings

The reference setup uses vLLM 0.35.0rc0 and one H20e per server. Build the
restored native A′ registration using the
[appendix](#appendix-for-the-native-reference). The startup logs show
the effective KV capacity for each server.
Reuse the same checkpoint, BF16 and Triton attention settings throughout.

Keep default async scheduling in both services to match native vLLM A′ and
enable per-pass Core receipt pipelining with per-pass CUDA Graphs. FULL
handles uniform decode and PIECEWISE handles eligible prefill. Pass
`--no-async-scheduling` on both services only when collecting synchronous
controls. The evaluation set `VLLM_USE_RUST_FRONTEND=0` to use the Python
frontend and `VLLM_USE_FLASHINFER_SAMPLER=0` to use the same native sampler
in both services. All arms used greedy generation with these same settings.

```bash
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_USE_RUST_FRONTEND=0 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1
results="$PWD/bench-results/ouro"
mkdir -p "$results"
graph_config='{
  "mode":0,
  "cudagraph_mode":"FULL_AND_PIECEWISE",
  "use_breakable_cudagraph":true,
  "prefill_cudagraph_capture_token_sizes":[1,64,128,256,512,1024],
  "decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32],
  "max_prefill_cudagraph_capture_tokens":1024,
  "max_decode_cudagraph_capture_requests":32
}'
common=(
  --host 127.0.0.1 --port 8000 --served-model-name ouro --trust-remote-code
  --dtype bfloat16 --generation-config vllm --seed 0
  --attention-backend TRITON_ATTN --compilation-config "$graph_config"
  --enable-chunked-prefill --no-enable-prefix-caching
  --enable-prompt-tokens-details --disable-log-requests
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 1024
  --gpu-memory-utilization 0.4 --kv-cache-memory-bytes "$((104 * 1024 * 1024 * 1024))"
  --kernel-config '{"enable_jit_warmup":false,"enable_flashinfer_autotune":false}'
)

# Restored native A′
PYTHONPATH="$reference_dir${PYTHONPATH:+:$PYTHONPATH}" \
  VLLM_PLUGINS=ouro_reference vllm serve "$checkpoint" --model-impl vllm "${common[@]}"

# RLT (stop A′ first if reusing its address)
VLLM_PLUGINS=rlt vllm-rlt serve "$checkpoint" "${common[@]}"
```

## Serving benchmark

Run this W2 same-shape CLI example from a second shell with the same
`checkpoint` and `results` paths. Both services use four passes for the
fixed-depth comparison. Adjust `repetitions` to suit the observed variation.
The H20e results below used frozen prompt token IDs and three measured
waves after a single warmup.

```bash
arm=native # Use rlt-fixed when measuring RLT
repetitions=2
mkdir -p "$results"
for ((repetition = 1; repetition <= repetitions; repetition++)); do
  vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model "$checkpoint" --tokenizer "$checkpoint" \
    --served-model-name ouro --trust-remote-code \
    --dataset-name random --random-input-len 128 --random-output-len 128 \
    --random-range-ratio 0 --ignore-eos --num-prompts 64 \
    --request-rate inf --max-concurrency 32 --num-warmups 32 --temperature 0 --seed 0 \
    --percentile-metrics ttft,tpot --metric-percentiles 50,95 \
    --save-result --save-detailed --result-dir "$results" \
    --result-filename "$arm-W2-$repetition.json"
done
```

| Workload | Prompt / output tokens | (concurrency, requests) |
| --- | --- | --- |
| W1 | 128 / 128 | (1, 8), (1, 64) |
| W2 | 128 / 128 | (32, 64) |
| W3 | 4,096 / 128 | (1, 8), (1, 64), (4, 8), (16, 32) |
| W4 | 4,096 / 128 | (32, 64) |
| W5 | 1,024 / 512 | (8, 32), (8, 64) |
| W6 | ShareGPT / 512 | (8, 64), (8, 256) |
| W7 | ShareGPT / 512 | (32, 64), (32, 256) |

For W6 and W7, use the same local ShareGPT-format JSON and seed in both
arms. Replace the random dataset options with
`--dataset-name sharegpt --dataset-path "$sharegpt_json" --sharegpt-output-len 512`
and allow EOS. Keep the 32 client slots in W4 even under KV pressure.
[ShareGPT source revision](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)

For a single shorter budget on RLT, add
`--extra-body '{"vllm_xargs":{"rlt_target_loops":3}}'`.
The CLI applies that body to the whole run. The mixed-budget experiments
sent budgets per request, cycling `3,4,4,4` for Ouro-1.4B Base and
`2,3,4,4` for the other checkpoints. They paired frozen prompt tokens across
arms. Compare TTFT and TPOT at P50/P95, output tok/s, and request/s when
EOS changes output length. Keep step tracing off for timings.
[Performance protocol](../performance.md)

## GSM8K regression

Use the existing 87-question fixture for the Ouro-1.4B Base fixed-depth
regression. Start a separate synchronous eager RLT service (`--no-async-scheduling`
matches the `benchmarks.gsm8k` fixed-depth metadata and reference baseline)
with the environment settings above and step tracing enabled.

```bash
VLLM_PLUGINS=rlt vllm-rlt serve "$checkpoint" \
  --host 127.0.0.1 --served-model-name ouro --trust-remote-code --dtype bfloat16 \
  --attention-backend TRITON_ATTN --generation-config vllm --seed 0 \
  --max-model-len 2048 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling --enforce-eager \
  --additional-config '{"rlt_trace_steps":true}' > "$results/rlt-trace.log" 2>&1
```

Prepare and score from the repository root in the
[accuracy environment](../accuracy.md#evaluate).

```bash
python -m benchmarks.gsm8k prepare --model "$checkpoint" \
  --model-repo "$model_repo" --model-revision "$revision" \
  --output "$results/gsm8k-87-protocol.json"

python -m benchmarks.gsm8k run --backend native \
  --endpoint http://127.0.0.1:8000 --served-model ouro --step-log "$results/rlt-trace.log" \
  --protocol "$results/gsm8k-87-protocol.json" --output "$results/gsm8k-fixed"
```

The historical 87-question fixed-depth check scored 61/87 on RLT (59/87
Transformers reference). For a Thinking checkpoint, prepare a separate sample
with `--prompt-mode thinking` and an explicit `--limit`. Keep the question
selection and generation cap paired across comparisons. The paired 256-question
`Ouro-2.6B-Thinking` fixed-depth check on H20e (C8, `max_tokens=2048`) scored
179/256 (69.92%) synchronous and 178/256 (69.53%) with default async (-0.39 pp,
within the two-percentage-point drop limit).

## H20e qualification

On single-GPU H20e BF16 with the launch settings above (104 GiB KV,
`FULL_AND_PIECEWISE` per-pass graphs), default per-pass async improved
over `--no-async-scheduling` on fixed-depth W1 (+5.7% tok/s), W2 (+7.4%
tok/s), and W4 (+1.4% tok/s; TTFT P50 1,234 ms vs 1,250 ms) while passing
the paired 256-question `Ouro-2.6B-Thinking` GSM8K check (-0.39 pp).

The W1–W7 three-arm summary below compares native default async (A′), RLT
fixed 4-loop async (B), and RLT mixed-budget async (C: `3,4,4,4` on 1.4B,
`2,3,4,4` on 2.6B), taking medians across three measured waves per arm. Fixed
B/A′ gate totals use the paired same-GPU W1–W7 baseline runs (including paired
W2 gates of 94.1% on 1.4B and 98.5% on 2.6B); W4 and W7 C reflect post-review
re-verification.

| Checkpoint | Fixed B/A′ passed (paired ≥95% on all 5 metrics) | Mixed C tok/s beating both A′ and B | W1 / W4 / W7 C vs A′ tok/s |
| --- | ---: | ---: | ---: |
| Ouro-1.4B | 6/7 (paired W2 throughput 99.7%, TPOT P50 94.1%) | 5/7 | +14.6% / +1.1% / -0.7% (+1.7% req/s) |
| Ouro-2.6B | 7/7 (paired W2 min 98.5%) | 7/7 | +23.5% / +0.6% / +2.5% |

The [qualification PR](https://github.com/InferMatrixLab/vllm-rlt/pull/256)
records the per-workload async tables, GSM8K receipts, and the earlier
four-checkpoint synchronous baseline (56/56 fixed, 41/56 mixed-budget
wins, 4/4 GSM8K).

## Appendix for the native reference

<details>
<summary>Restore the native Ouro registration into vLLM 0.35.0rc0</summary>

[Upstream PR #49786](https://github.com/vllm-project/vllm/pull/49786)
removed the native registration. A′ restores the model from its parent
and adapts the imports, rotary embedding and weight loader to the pinned
wheel. The reference still uses vLLM's native scheduler, worker and
operators. Run the following in the launch shell.

```bash
reference_dir=$(mktemp -d)
revision_before_removal=a82f1b388fe625038502eaa593690ed055fc4dd1
curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$revision_before_removal/vllm/model_executor/models/ouro.py" \
  -o "$reference_dir/upstream_ouro.py"
patch -s "$reference_dir/upstream_ouro.py" <<'PATCH'
--- a/vllm/model_executor/models/ouro.py
+++ b/upstream_ouro.py
@@ -57,2 +57,2 @@
-from .interfaces import SupportsLoRA
-from .utils import (
+from vllm.model_executor.models.interfaces import SupportsLoRA
+from vllm.model_executor.models.utils import (
@@ -168 +167,0 @@
-            dual_chunk_attention_config=dual_chunk_attention_config,
@@ -444,4 +443 @@
-        loader = AutoWeightsLoader(
-            self,
-            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
-        )
+        loader = AutoWeightsLoader(self)
PATCH
cat > "$reference_dir/ouro_reference.py" <<'PY'
def register():
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model("OuroForCausalLM", "upstream_ouro:OuroForCausalLM")
PY
metadata="$reference_dir/ouro_reference-1.0.dist-info"
mkdir "$metadata"
printf 'Metadata-Version: 2.1\nName: ouro-reference\nVersion: 1.0\n' > "$metadata/METADATA"
printf '[vllm.general_plugins]\nouro_reference = ouro_reference:register\n' > "$metadata/entry_points.txt"
```

</details>
