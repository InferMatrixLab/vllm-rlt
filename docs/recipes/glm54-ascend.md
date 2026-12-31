# GLM-5.4 on Ascend

Use this experimental text-only path for a ModelSlim W4A8 checkpoint on one
node with eight 64 GB Ascend 910B3 devices. It runs TP8 with EP8 and DP1.
Both Core passes run for every token. Each stage can replay its own ACLGraph
for uniform decode. Prefill graphs are opt-in.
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

Keep the engine in `FULL_DECODE_ONLY`. To enable prefill replay inside
each stage, append the following flag to the example above.

```bash
--additional-config '{"rlt_ascend_prefill_buckets":[64,128,256,512,1024],"rlt_ascend_prefill_layouts":[[256,2,0,254],[512,4,0,256],[1024,8,0,256]],"rlt_ascend_prefill_row_padding":true,"rlt_ascend_piecewise_sizes":[128,256,512,1024]}'
```

This example adds 32 FULL prefill graphs and 16 PIECEWISE stage
recordings per rank. Each PIECEWISE recording can contain several graph
segments. Start with fewer widths on devices with limited free memory.
The largest capture width and the scheduler's token budget are independent.

### Dispatch order

1. Uniform decode keeps the existing decode graphs. For a direct prefill
   group, the worker first looks for the smallest compatible FULL layout.
   The single-request buckets cover fresh prompts. Use
   `{"rlt_ascend_prefill_tokens":128}` alone for an exact-length capture.
2. When no FULL layout fits, the worker can use a PIECEWISE recording.
   The width covers all live tokens, including any ongoing decodes.
   Omit `rlt_ascend_piecewise_sizes` to disable this path.
3. Ineligible groups and groups larger than all compatible captures run
   eagerly. The worker never splits a request to force a graph hit.

### FULL layout constraints

A layout gives the token capacity, physical request count, number of
one-token decodes and an optional per-query limit including padding.
For example, `[512,4,0,256]` accepts four fresh prompts of lengths
101, 102, 103 and 182. The longest prompt can take the 24 extra tokens
within its final KV page. This check applies to every KV group.

With `rlt_ascend_prefill_row_padding`, the same layout can also accept
three 128-token prompts and one dummy row. Dummy slots cannot write to
the cache. Row padding applies only to groups of multiple fresh prompts.
Mixed FULL layouts require an exact split and chunked prefill. For
example, `[260,6,4,128]` fits four decodes and two 128-token prompts.
The native SFA and indexer use stable buffers for updated sequence
lengths and query boundaries. Sampling and Top-K restoration use live rows.

### Breakable graph requirements

PIECEWISE uses Ascend MRv2's `BreakableACLGraphWrapper` and eager breaks
in `mla_forward`. Attention reads live positions, query splits, pages
and slot mappings. This handles mixed batches and continuation chunks
without a separate capture for each request count. Capture fails if the
required attention breaks are missing.

Normally capacity cannot exceed twice the live token count. A group of
single-token rows containing a cached prefill tail may use the smallest
bucket even above this ratio. A fresh one-token prompt is ineligible.
Check tail latency separately because padding can dominate these calls.

Check `stage_replay_stats(prefill=True)` and `piecewise_replay_stats()`
on every rank. Compare deltas separately for Prelude, each Core pass
and Coda, since the scheduler can regroup requests between stages.
Verify TTFT, inter-token latency, output alignment and peak HBM under
the intended workload before expanding the graph inventory.
