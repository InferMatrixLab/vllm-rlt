# SenseNova-Loop-9B

Use a local BF16 or [official 4-bit AWQ checkpoint](https://huggingface.co/sensenova/SenseNova-Loop-9B-AWQ)
on one GPU with vLLM and the RLT plugin installed. Each token traverses 4 Prelude layers, 24 shared Core
layers twice, then 4 Coda layers. Sampling follows Coda. Each visit has its
own attention KV and Gated DeltaNet state. Requests can specify a depth of
two or omit the depth. The default adapter is text-only. Prefix caching,
speculation, offload and LoRA are unsupported.

## Run one service at a time

Set `MODEL` to the directory containing the tokenizer and weight shards.
The settings below use a 32 GiB GPU, an 11 GiB KV cache and CUDA Graph
buckets of 1, 2, 4, 8, 16 and 32 decode requests. For eager execution,
omit the three compilation options and add `--enforce-eager`.

```bash
export VLLM_PLUGINS=rlt CUDA_VISIBLE_DEVICES=0
MODEL=./SenseNova-Loop-9B
common=(
  "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name sensenova
  --dtype bfloat16 --generation-config vllm --seed 0 --async-scheduling
  --async-scheduling-depth 3
  --enable-chunked-prefill --no-enable-prefix-caching --attention-backend TRITON_ATTN
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 32
  --kv-cache-memory-bytes 11811160064 --long-prefill-token-threshold 256
  --long-prefill-token-threshold-adaptive
  -cc.mode=NONE -cc.cudagraph_mode=FULL_DECODE_ONLY
  '-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32]'
)
vllm-rlt serve "${common[@]}"
# Native baseline with the same adapter and configuration.
# vllm serve "${common[@]}"
```

For AWQ, set `MODEL=./SenseNova-Loop-9B-AWQ` before constructing `common`.
vLLM detects the AWQ configuration from the checkpoint. The decoder reuses
vLLM's AutoAWQ linear kernels for the fused projections and language-model
head. The token embedding dequantizes the requested rows. Both Core visits
share the repacked projection modules and use their own attention KV and GDN
state. The vision tower, mHC routers and GDN A/B projections use their
checkpoint precision.

RLT schedules Prelude, Core 0, Core 1 and Coda as separate operations.
At queue depth 3, the engine can queue fixed-depth Core work using the
previous token on the device while its sample is still being read back.
The host processes the sample in submission order, including stop and EOS.
With FCFS, the scheduler prioritizes requests already running in Core.
The prefill wavefront and
cross-depth batching share Core work across compatible visits. Mixed-depth
decode tries Packed Core when the visit caches share a compatible page layout
and uses per-visit GDN and attention metadata otherwise. With the vLLM 0.36.0
batch-invariant GDN kernel, aligned multi-token prompt chunks can also use
Packed Core.
Uniform decode can pad to the next captured graph size. Stable text decode
batches can reuse their prepared inputs across Core passes.

For BF16 greedy and sampled logprob comparisons, use vLLM 0.36.0 with
`VLLM_BATCH_INVARIANT=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0` in both services.
When a prompt is split, RLT aligns non-final GDN prefill chunks to 64 tokens
and keeps at least two tokens in the final chunk. The mHC router uses the
same FP32 projection reduction for all batch widths in this mode. For the
two-stream SenseNova-Loop-9B checkpoint, the last projection reduction and
the gates share a kernel. With `FULL_DECODE_ONLY`, prefill and mixed
prefill/decode batches execute eagerly with live attention and GDN metadata.
The GDN backend in vLLM 0.35.0rc0 requires the
batch width and prefill boundaries to match for exact comparisons.
For AWQ throughput, leave `VLLM_BATCH_INVARIANT` unset so AutoAWQ can choose
Marlin on supported CUDA devices. Compare output agreement separately from
latency and throughput.

With the adaptive threshold enabled, a single unfinished request can use
512 prompt tokens and batches of two or more use a limit of 256 tokens per
chunk. See [prefill admission](../scheduling-policy.md#prefill-admission-and-progress).

## Image and video input

The vision adapter uses the same checkpoint and decoder with the Qwen3.5
vision tower. RLT runs the encoder and gathers the embeddings in Prelude.
The staged service uses chunked media input and a local encoder cache.
Video timestamp tokens can enter Prelude before the chunk that needs the
visual embeddings.

```bash
vllm-rlt serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name sensenova \
  --dtype bfloat16 --seed 0 --generation-config vllm --async-scheduling \
  --attention-backend TRITON_ATTN --max-num-batched-tokens 512 \
  -cc.mode=NONE -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --hf-overrides '{"architectures":["SenseNovaLoopVLForConditionalGeneration"]}' \
  --limit-mm-per-prompt '{"image":2,"video":1}' \
  --max-model-len 4096 --max-num-seqs 4 --kv-cache-memory-bytes 6442450944 \
  '-cc.decode_cudagraph_capture_request_sizes=[1,2,4]' --skip-mm-profiling
```

Use OpenAI chat content items with `image_url` or `video_url` alongside
text. Replace `vllm-rlt serve` with `vllm serve` for the native comparison.
Run the optional checkpoint smoke test against both schedulers.

```bash
SENSENOVA_TEST_CKPT="$MODEL" CUDA_VISIBLE_DEVICES=0 VLLM_PLUGINS=rlt \
  python -m pytest -q --run-gpu tests/plugin/test_sensenova_vision_checkpoint.py
```

## Compare serving performance

Run each service with the same checkpoint, async queue depth, seed, greedy
sampling and inputs. Use the existing vLLM benchmark CLI for the short
prompt workload.

```bash
mkdir -p bench-results
for run in 1 2 3; do
  vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model "$MODEL" --served-model-name sensenova \
    --dataset-name random --random-input-len 128 --random-output-len 128 \
    --random-range-ratio 0 --ignore-eos --num-prompts 64 --max-concurrency 32 \
    --seed 0 --temperature 0 --num-warmups 8 --request-rate inf \
    --percentile-metrics ttft,tpot --metric-percentiles 50,95 \
    --save-result --result-dir bench-results --result-filename "native-$run.json"
done
```

Restart with the RLT service and run the same command with a different
result filename. Compare median output throughput, TTFT P50/P95 and
TPOT P50/P95 across at least three paired repetitions. For BF16, verify
long-prompt outputs and sampled log probabilities with batch invariance enabled.
Include prompts that exercise different chunk boundaries and batch widths.
Disable tracing for timing.
