# GLM-5.4 on Ascend

Use this experimental text-only path for a ModelSlim W4A8 checkpoint on one
node with eight 64 GB Ascend 910B3 devices. It runs TP8 with EP8 and DP1.
Both Core passes run for every token. Each stage can replay its own ACLGraph
for uniform decode. Prefill runs eagerly unless you specify prompt layouts.
On Ascend, GLM uses the scheduler's existing `prefer_running_core` policy
under FCFS. Priority scheduling keeps its own ordering.

## Runtime

The reference environment used the `quay.io/ascend/vllm-ascend:glm5.4` image
on AArch64. Its recorded build identifiers were vLLM `65ada0c40`,
vLLM-Ascend `c6b4ce634`, torch-npu `2.10.0.post7` and CANN `9.3.0.P253`.
The image tag is mutable. Check the installed versions when reproducing a run.
The upstream CPU test pin alone lacks the Ascend GLM implementation.

Start with a local [GLM-5.4 W4A8 checkpoint](https://www.modelscope.cn/models/gpuworks/GLM-5.4-w4a8-Ascend)
that loads with native vLLM-Ascend. Install the plugin from the checkout with
`python -m pip install --no-deps --no-build-isolation -e .` in that environment
to preserve the image's vLLM build. The image must expose
`vllm_ascend.models.glm54` and its SFA and indexer backends.

## Launch configuration

The following CLI example maps the offline AsyncLLM test settings to a
loopback server. HTTP serving still needs separate validation. Set `MODEL`
to the local checkpoint and run on an idle eight-device node.

```bash
export MODEL=/path/to/GLM-5.4-w4a8-Ascend
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_ENABLE_STARTUP_PLAN=0 HF_HUB_OFFLINE=1
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,rlt

vllm-rlt serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --distributed-executor-backend mp --async-scheduling \
  --language-model-only --quantization ascend --dtype bfloat16 \
  --kv-cache-dtype int8 --block-size 128 --gpu-memory-utilization 0.96 \
  --max-model-len 4224 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --enable-chunked-prefill --no-enable-prefix-caching --no-enforce-eager \
  --generation-config vllm --seed 0 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32]}'
```

Use the image's `ascend_model` plugin in place of `rlt` with `vllm serve`
for a native comparison. Keep other flags and the checkpoint fixed. Let
each engine profile its KV capacity and record the resolved block count.
Memory utilization of 0.96 is specific to the reference setup.

## What to verify

1. The outer and nested GLM models use the RLT Ascend adapter. Check for
   `LoopNPUWorker`, `LoopNPUModelRunner` and `LoopGlmAscendModelState`.
2. The stage order is Prelude, Core 0, Core 1 and Coda. Each Core applies
   its native DampGate. Core 1 consumes the logical Top-K rows saved at
   slots 26, 30, 34, 38, 42, 46 and 50. These rows must follow the request
   when a batch changes order.
3. All TP ranks must agree on the capture plan. Six decode sizes give 24
   stage graphs per rank. Check actual replay counts separately from capture.
   A single 16-token generation with a single prefill and 15 uniform decode
   steps should replay each stage 15 times.

Keep the hybrid KV cache manager enabled. This recipe excludes multimodal
inputs, prefix caching, DP or PP above one, context parallelism, speculative
decoding, LoRA, KV transfer and variable depth. Numerical parity, full
workload qualification and service-level recovery remain separate checks.

## Opt-in Ascend prefill graphs

Native dispatch stays in `FULL_DECODE_ONLY`. The GLM stage manager can also
capture prompt steps. Start with a small plan and check the auto-sized KV
cache and measured peak HBM before adding layouts.

```bash
--additional-config '{"rlt_ascend_prefill_buckets":[64,128,256,512],"rlt_ascend_prefill_layouts":[[512,4,0,256],[1024,8,0,128],[129,2,1],[132,5,4]]}'
```

Each single-query bucket or layout adds four graphs. Use
`{"rlt_ascend_prefill_tokens":128}` alone for one exact-length capture.
A layout specifies **total token capacity, exact request count, exact number
of one-token decodes**. The remaining requests must be fresh prompts of at
least two tokens. Enable chunked prefill for mixed layouts.
The optional fourth integer limits each physical query, including padding.
For example, `[1024,8,0,128]` only accepts eight 128-token prompts. This
lets the graph reuse fixed offsets. Omit the limit to allow ragged shapes
up to the largest legal query. Use a single limit per layout.

| Layout | Example live queries in MRv2 order |
| --- | --- |
| `[512,4,0,256]` | 101, 102, 103 and 182 tokens, with 24 causal padding rows |
| `[1024,8,0,128]` | Eight 128-token prompts |
| `[129,2,1]` | One decoder with history and one new 128-token prompt |
| `[132,5,4]` | Four decoders with history and one new 128-token prompt |
| `[260,6,4,128]` | Four decoders and two new 128-token prompts |

All TP ranks must have the same complete stage inventory for a shape.
Following [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293), the
worker chooses the smallest compatible capacity. Multi-request replay allows
at most as many padded tokens as live tokens. Only the last, longest prompt
can grow, within its last allocated page in every KV group. With 128-token
pages, 511 can use 512 while 257 cannot. Intermediate lengths can use extra
buckets such as 384 if memory permits. No request rows are invented.

The native SFA and indexer receive updated query boundaries and sequence
lengths through stable buffers. Padded rows have disabled slot writes.
MRv2 keeps its live slot, logit and sampling offsets. Continuations, one-token
prompts, irregular Core groups and unmatched shapes retain eager prefill.
The two Core passes still save and restore their own Top-K state.

Tune a high-concurrency layout such as `[2048,16,0,128]` separately. Count
the observed stage batches, since 32 concurrent clients can produce several
different row splits. Compare TTFT with the time between tokens for streams
already in progress. Validate longer single prompts such as 1024 separately
from eight prompts of length 128, even though both use 1024 token rows.

Check `stage_replay_stats(prefill=True)` on every rank. Use the Prelude delta
for hit counts and compare each subsequent stage separately, since admission
can change between stages. Verify prompt boundaries and both directions of
mixed rebatching with real weights. The CPU tests simulate replay using FX
and cover page safety, metadata reuse and poisoned anchor restoration.
