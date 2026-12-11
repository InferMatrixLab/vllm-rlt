# Inkling-2 Mini VarLoop

[Inkling-2 Mini VarLoop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) is a recurrent MoE language model with three Core passes at full depth. vLLM-RLT supports request-level loop budgets and continuous depth batching (CDB), allowing requests at different loop depths to share a Core batch when their execution layouts are compatible.

This recipe covers single-GPU text serving on NVIDIA B300, fixed- and variable-depth inference, and performance benchmarks. For installation, see [Getting Started](../getting-started.md).

## Model Overview

| Property | Value |
| --- | --- |
| Checkpoint | `thinkingmachines/TML-d24-varloop-research` |
| Architecture | Recurrent MoE decoder |
| Layers | 24 (6 Prelude + 12 Core + 6 Coda) |
| Maximum Core passes | 3 |
| Total / effective active parameters | 26.4B / approximately 5.4B at three passes |
| Hidden size | 2,304 |
| Attention | 24 query heads, 8 KV heads, head dimension 128 |
| Attention types | Global and sliding-window attention (1,024 tokens) |
| Routed experts | 8 of 128 per token |
| Weight precision | NVFP4, MXFP8, BF16 |
| Main checkpoint tensor storage | 18.18 GiB |

The model stores 24 layers of weights and executes 48 layer visits at full depth (`6 + 3 × 12 + 6`). The Core weights are shared across passes. See the [model card and checkpoint revision](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2/README.md) for model details.

### Loop execution

| Mode | Prefill and first output token | Subsequent decode tokens |
| --- | --- | --- |
| Fixed full depth | 3 passes | 3 passes |
| Request-level dynamic depth | 3 passes | 1, 2 or 3 passes per request |

With per-pass KV storage, RLT can batch compatible Core work at the same or different loop depths, including eligible prefill and decode work. Each request retains its own loop depth and state. See [Scheduling Policy](../scheduling-policy.md) and [KV Cache](../kv-cache.md#inkling-attention-and-convolution-layouts).

## Quick Start

### Download the model

```bash
hf download thinkingmachines/TML-d24-varloop-research \
  --revision 657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2 \
  --local-dir ./inkling-varloop
```

### Start the server

```bash
vllm-rlt serve ./inkling-varloop \
  --served-model-name inkling \
  --language-model-only \
  --dtype bfloat16
```

For the benchmark settings, see [Benchmark Configuration](#benchmark-configuration).

### Full-depth inference

By default, the VarLoop checkpoint executes all three Core passes.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling",
    "prompt": "Explain continuous batching in LLM inference.",
    "temperature": 0,
    "max_tokens": 128
  }'
```

### Request-level dynamic loop inference

Set `vllm_xargs.rlt_target_loops` per request. Requests with different budgets can share the same server without restarting it.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling",
    "prompt": "Explain continuous batching in LLM inference.",
    "temperature": 0,
    "max_tokens": 128,
    "vllm_xargs": {"rlt_target_loops": 2}
  }'
```

Valid loop budgets are `1`, `2`, and `3`. The budget applies to subsequent decode tokens; prefill and the first output token always use three passes. Requests with shorter budgets may produce different outputs.

### Optional batch-invariant controller down projection

For single-node BF16 Inkling2 Mini VarLoop TP2/TP4 Direct execution on SM86
or SM90, set `--additional-config '{"rlt_inkling_batch_invariant_bmm":true}'`
to use the vLLM #69655 batch-invariant kernel for controller down projections.
Use three passes, independent per-pass KV and disable prefix caching. This option
defaults to false. Global batch invariance, speculative decoding, LoRA and KV
transfer are unsupported in this mode. The up projection still writes FP32.
Other operators, including TP reductions, can produce shape-dependent results.

This option works independently of TP padding (#257). The production binding
was tested on RTX 3080 TP2. Earlier kernel and experimental integration tests
covered RTX 3080 TP2 and H100 TP4. SM90 TP4 is allowed, with validation of the
production binding on H100 still outstanding. The backport assumes homogeneous
devices with one GPU per worker.

Across six fixed-KV workloads the median throughput change versus the historical
integration was −0.57%. Dynamic C64 client ITL P95 rose from 120.83 to 214.91 ms.
The cause of this latency difference remains open. Of the 54 planned 90% memory
budget windows, 18 were measured and 36 are NOT RUN.

The pinned vLLM predates the optimized kernel from caa1f515b05381754146a8a7db68a2012f903431.
When upgrading, verify equivalent upstream code before replacing the local kernel
behind the same RLT interface. Older releases already export a function with the
same name. Recheck BF16 output bits, CUDA graph replay and the native blend
implementation before switching.

## Benchmark Configuration

### Comparison groups

All three groups use the same VarLoop checkpoint. RLT Fixed and RLT Dynamic run on the same server with identical runtime settings; only the per-request decode budget changes.

| Group | Engine | Prefill / first output | Subsequent decode |
| --- | --- | --- | --- |
| Native vLLM | vLLM, plugin disabled | 3 | 3 |
| RLT Fixed | vLLM-RLT | 3 | 3 |
| RLT Dynamic | vLLM-RLT | 3 | 1 / 2 / 3 (25% / 25% / 50% of requests) |

Native vLLM results are historical references from a different software revision and, for some cases, a different physical B300. The two RLT groups are paired on the same GPU for each case. Only the RLT-to-RLT comparison is a same-environment comparison of depth policies; it includes reduced computation as well as mixed-depth scheduling.

### Hardware and software

| Item | Native vLLM (historical) | vLLM-RLT |
| --- | --- | --- |
| GPU | 1 × NVIDIA B300 | 1 × NVIDIA B300 SXM6 AC |
| vLLM | `0.34.0rc1.dev1149+g3146a9df4` | `0.35.0rc0` |
| vLLM commit | `3146a9df41403b8fc30234259444d205974982dd` | `6b013f57739fd3d7d3d009921b5391b27825cc49` |
| RLT commit | — | `e1f4369a7abbe54ca13f090a39cf9b48599e2f0e` |
| FlashInfer | `0.7.4` | `0.7.6` |
| Python | Not verified per run | `3.12.3` |
| PyTorch | Not verified per run | `2.14.0+cu130` |
| CUDA Toolkit (vLLM build) | Not verified per run | `13.4.46` (SM 10.3) |
| GPU driver | Not verified per run | `610.43.02` |

**Checkpoint:** `thinkingmachines/TML-d24-varloop-research`, revision `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`.

W3-C1, W3-C16, and W6-C8 used the same physical GPU in both campaigns. The other five cases used different cards. The [archived throughput comparison](https://github.com/InferMatrixLab/vllm-rlt/pull/228#issuecomment-7376944136) includes the case-level results.

### Common runtime settings

The following settings are shared by the three groups. RLT Fixed and RLT Dynamic use the same server instance per workload.

| Setting | Value |
| --- | --- |
| Serving mode | Text only |
| Model dtype | BF16 |
| Quantization | `inkling2` (checkpoint-native mixed precision) |
| TP / PP / DP | 1 / 1 / 1 |
| Attention backend | `FLASH_ATTN` |
| Convolution backend | `INKLING_SCONV_SWA` |
| KV storage | Per-pass; cross-loop KV sharing disabled |
| Cache layout | `LBNHC` |
| Cache entries | 48 attention / 24 convolution |
| KV cache dtype | `auto` |
| KV cache budget | 80 GiB (85,899,345,920 bytes) |
| Reported cache capacity | 291,018 tokens |
| KV group block sizes | 16 / 64 |
| GPU memory utilization flag | 0.40 (explicit KV budget takes precedence) |
| Maximum model length | 8,192 |
| Maximum sequences | 32 |
| Maximum batched tokens | 1,024 |
| Chunked prefill | Enabled |
| Async scheduling | Enabled |
| Prefix caching | Disabled |
| Speculative decoding | Disabled |
| CUDA Graph mode | `FULL_AND_PIECEWISE` |
| Breakable CUDA Graph | Enabled |
| Compilation mode | 0 |
| JIT warmup | Disabled |
| FlashInfer autotune | Disabled |
| Configured fusion paths | `norm_quant`, `act_quant` |
| Generation config | `vllm` |
| Temperature / seed | 0 / 0 |

### Execution differences

| Setting | Native vLLM | vLLM-RLT |
| --- | --- | --- |
| Scheduler | Native FCFS | `LoopAsyncScheduler`, FCFS / `policy_a` |
| Scheduling granularity | Token-level | Loop-level (Prelude / Core / Coda) |
| Core execution | Native model forward | Direct and eligible packed Core paths |
| CUDA Graph capture | 7 FULL, 12 PIECEWISE | 95 per-operation graphs (5 per FULL decode batch size) |

RLT uses a dispatch aging interval of 16, decode reservation, async prefill lookahead, and eligible Core/Coda merge paths in the benchmarked implementation. Peak sampled device memory in the RLT campaign was approximately 100.1 GiB.

The groups share backend identifiers, cache settings and graph mode. Per-shape kernel and fusion parity, effective cache dtype beyond `auto`, and per-workload graph replay/fallback counts have not been fully verified. The runtime reports these fusion flags while running with compilation mode 0. Graph capture counts come from startup logs.

### Workloads

| Case ID | Workload | Prompt tokens | Output cap | Concurrency | Requests/wave | EOS |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `W1-C1` | Short prompt, serial | 128 | 128 | 1 | 8 | Ignore |
| `W2-C32` | Short prompt, concurrent | 128 | 128 | 32 | 64 | Ignore |
| `W3-C1` | Long prompt, serial | 4,096 | 128 | 1 | 8 | Ignore |
| `W3-C16` | Long prompt, moderate concurrency | 4,096 | 128 | 16 | 32 | Ignore |
| `W4-C32` | Long prompt, high concurrency | 4,096 | 128 | 32 | 64 | Ignore |
| `W5-C8` | Medium prompt, long generation | 1,024 | 512 | 8 | 32 | Ignore |
| `W6-C8` | ShareGPT, moderate concurrency | 16–2,505 | 512 | 8 | 64 | Allow |
| `W7-C32` | Same ShareGPT prompts, high concurrency | 16–2,505 | 512 | 32 | 64 | Allow |

W1–W5 replay fixed-length token-ID sequences derived from ShareGPT and ignore EOS. W6 and W7 replay the same 64 first human turns, allowing natural EOS. All three groups replay the same tokenized corpus and request order.

### Dynamic loop distribution

| Decode passes | Share of requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| 1 | 25% | 2 | 8 | 16 |
| 2 | 25% | 2 | 8 | 16 |
| 3 | 50% | 4 | 16 | 32 |

Half of the three-pass requests explicitly specify `rlt_target_loops=3`; the other half omit the field. The replay client balances the assignments by prompt length in groups of four, rotating the target order between groups, then submits requests in the original prompt order. Both fixed-depth groups omit the request field. No learned early-exit policy or speculation is enabled.

### Measurement protocol

RLT: one warmup and three measured waves per group. Native: two warmups and three measured waves, except W2 (five warmups and five measured waves). Throughput is reported as the median of the measured waves; latency percentiles are the medians of the per-wave percentiles. See [Performance and Evaluation](../performance.md).

## Performance

- **Fixed full depth:** RLT reaches 97.58–100.43% of historical native throughput in seven of eight cases. W4-C32 reaches 93.93%.
- **Dynamic depth:** throughput improves by 26.72% in W1-C1, 22.92% in W3-C1, and 3.36% in W7-C32 compared with RLT Fixed. Long-prompt concurrent cases show little throughput improvement.

The historical native reference is not a controlled performance qualification. In addition to the W4-C32 throughput gap, the long-prompt concurrent cases show TTFT regressions. A same-card, same-version rerun is needed to establish baseline parity.

### Throughput

Output tokens/s (higher is better). Ratios are relative to the historical native reference; the last column compares the two RLT groups directly.

| Workload | Native vLLM | RLT Fixed | RLT Dynamic | Fixed / Native | Dynamic / Native | Dynamic vs. Fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1-C1 | 260.04 | 258.12 | 327.10 | 99.26% | 125.79% | +26.72% |
| W2-C32 | 3,767.35 | 3,717.49 | 3,834.68 | 98.68% | 101.79% | +3.15% |
| W3-C1 | 226.94 | 224.63 | 276.11 | 98.98% | 121.67% | +22.92% |
| W3-C16 | 986.90 | 963.05 | 967.54 | 97.58% | 98.04% | +0.47% |
| W4-C32 | 1,204.37 | 1,131.27 | 1,132.14 | 93.93% | 94.00% | +0.08% |
| W5-C8 | 1,354.09 | 1,356.61 | 1,384.88 | 100.19% | 102.27% | +2.08% |
| W6-C8 | 1,416.60 | 1,422.65 | 1,461.66 | 100.43% | 103.18% | +2.74% |
| W7-C32 | 3,733.63 | 3,704.80 | 3,829.40 | 99.23% | 102.56% | +3.36% |

### Latency

All values are P50 / P95 in milliseconds (lower is better).

#### Time to first token (TTFT)

| Workload | Native vLLM | RLT Fixed | RLT Dynamic |
| --- | ---: | ---: | ---: |
| W1-C1 | 11.88 / 13.04 | 12.21 / 12.85 | 12.46 / 13.23 |
| W2-C32 | 58.52 / 104.60 | 59.07 / 101.07 | 60.70 / 109.95 |
| W3-C1 | 81.96 / 82.57 | 81.45 / 82.69 | 81.59 / 82.21 |
| W3-C16 | 171.35 / 1,254.30 | 277.33 / 1,359.81 | 260.95 / 1,374.24 |
| W4-C32 | 207.89 / 2,569.47 | 310.59 / 2,778.43 | 301.19 / 2,852.02 |
| W5-C8 | 75.31 / 155.10 | 61.77 / 165.28 | 62.82 / 168.98 |
| W6-C8 | 42.22 / 67.83 | 39.89 / 71.23 | 40.59 / 71.44 |
| W7-C32 | 85.16 / 252.80 | 76.73 / 274.56 | 85.20 / 249.00 |

#### Time per output token (TPOT)

| Workload | Native vLLM | RLT Fixed | RLT Dynamic |
| --- | ---: | ---: | ---: |
| W1-C1 | 3.78 / 3.78 | 3.81 / 3.81 | 3.25 / 3.81 |
| W2-C32 | 8.07 / 8.19 | 8.21 / 8.44 | 7.88 / 8.08 |
| W3-C1 | 3.80 / 3.80 | 3.84 / 3.85 | 3.29 / 3.84 |
| W3-C16 | 13.60 / 14.33 | 13.50 / 14.57 | 13.51 / 14.56 |
| W4-C32 | 21.86 / 22.58 | 23.69 / 24.63 | 23.55 / 24.85 |
| W5-C8 | 5.76 / 5.84 | 5.72 / 5.84 | 5.62 / 5.72 |
| W6-C8 | 5.58 / 5.64 | 5.57 / 5.61 | 5.41 / 5.46 |
| W7-C32 | 8.34 / 8.45 | 8.41 / 8.53 | 8.07 / 8.20 |

For W7-C32, the dynamic group generated 32,508 tokens per wave versus 32,768 in the fixed group due to natural EOS. All other RLT comparisons have equal output counts. Reduced-depth task accuracy is not reported for these runs.

## Reproduce the Benchmarks

The RLT run used the launch command below in the pinned environment from the hardware and software table. Both RLT arms use this server configuration.

```bash
graph_config='{
  "mode": 0,
  "cudagraph_mode": "FULL_AND_PIECEWISE",
  "use_breakable_cudagraph": true,
  "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 64, 128, 256, 512, 1024],
  "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 24, 32]
}'

vllm-rlt serve ./inkling-varloop \
  --host 127.0.0.1 --port 8000 --served-model-name inkling \
  --language-model-only --dtype bfloat16 --generation-config vllm --seed 0 \
  --async-scheduling --enable-chunked-prefill --no-enable-prefix-caching \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 1024 \
  --kv-cache-memory-bytes 85899345920 --gpu-memory-utilization .40 \
  --disable-log-requests \
  --kernel-config '{"enable_jit_warmup":false,"enable_flashinfer_autotune":false}' \
  -cc "$graph_config"
```

For the historical Native configuration, use the Native vLLM revision and `VLLM_PLUGINS="" vllm serve` with the same limits and kernel switches. Pass `--tensor-parallel-size 1` and `--hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}'`. The Native command omits the explicit seed flag (the log confirms seed 0) and passes the same token-size list as `prefill_cudagraph_capture_token_sizes`, with `max_prefill_cudagraph_capture_tokens` set to 1,024.

The client sends token IDs to the streaming `/v1/completions` endpoint at temperature 0, with `return_token_ids` and usage enabled. For each workload, start the specified number of concurrent requests and refill a slot as soon as its stream finishes. Use the stopping rules and loop distribution above. Reproducing the exact historical inputs requires the frozen tokenized replay corpus (SHA-256 `402a7edbcc3019ef0897cbcd64da5329e0d5475b81a48f995b9c48dc77f845e2`).

## Additional Results

### End-to-end latency

P50 / P95 (ms).

| Workload | Native vLLM | RLT Fixed | RLT Dynamic |
| --- | ---: | ---: | ---: |
| W1-C1 | 492.27 / 493.03 | 495.78 / 496.60 | 426.22 / 496.22 |
| W2-C32 | 1,073.82 / 1,129.77 | 1,094.22 / 1,128.80 | 1,058.02 / 1,107.20 |
| W3-C1 | 563.98 / 565.02 | 569.71 / 570.62 | 499.36 / 570.51 |
| W3-C16 | 1,922.78 / 3,062.47 | 1,990.87 / 3,068.18 | 1,963.97 / 3,097.84 |
| W4-C32 | 2,988.47 / 5,436.59 | 3,284.24 / 5,777.39 | 3,252.27 / 5,832.38 |
| W5-C8 | 3,014.93 / 3,099.42 | 3,011.42 / 3,075.92 | 2,943.76 / 3,025.29 |
| W6-C8 | 2,899.21 / 2,927.66 | 2,884.69 / 2,913.74 | 2,812.28 / 2,834.95 |
| W7-C32 | 4,359.99 / 4,508.39 | 4,395.90 / 4,562.06 | 4,217.81 / 4,367.05 |

## Further Reading

- [Scheduling Policy](../scheduling-policy.md)
- [KV Cache and Inkling State](../kv-cache.md#inkling-attention-and-convolution-layouts)
- [CUDA Graphs](../cuda-graphs.md)
- [Self-speculative Decoding](../speculative-decoding.md)
- [Compatibility](../compatibility.md#feature-gates)
