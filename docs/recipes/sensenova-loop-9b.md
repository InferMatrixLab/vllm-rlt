# SenseNova-Loop-9B

Use the local BF16 text checkpoint on one GPU with vLLM 0.35.0rc0 and the
RLT plugin installed. Each token traverses 4 Prelude layers, 24 shared Core
layers twice, then 4 Coda layers. Sampling follows Coda. Each visit has its
own attention KV and Gated DeltaNet state. Requests can specify a depth of
two or omit the depth. Images, video, prefix caching, speculation, offload,
LoRA and quantized weights are unsupported.

## Run one service at a time

Set `MODEL` to the directory containing the tokenizer and weight shards.
The commands below use a 32 GiB GPU. For a smaller test without graphs,
replace the three compilation options with `--enforce-eager`.

```bash
export VLLM_PLUGINS=rlt CUDA_VISIBLE_DEVICES=0
MODEL=./SenseNova-Loop-9B
common=(
  "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name sensenova
  --dtype bfloat16 --generation-config vllm --seed 0 --async-scheduling
  --enable-chunked-prefill --no-enable-prefix-caching --attention-backend TRITON_ATTN
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 32
  --kv-cache-memory-bytes 11811160064 --long-prefill-token-threshold 256
  --long-prefill-token-threshold-adaptive
  -cc.mode=NONE -cc.cudagraph_mode=FULL_DECODE_ONLY
  '-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32]'
)
vllm-rlt serve "${common[@]}" --rlt-sensenova-full-forward
```

The full-forward option submits one operation for both visits and the outer
layers. MRv2 captures one complete decode graph per configured batch size.
For the native baseline run `vllm serve "${common[@]}"` using the same plugin.

With the settings above, one unfinished request can use 512 prompt tokens.
With two or more requests the chunk limit is 256. Full-forward execution
also lets a sole request use 512 tokens when adaptive prefill is disabled.
Staged execution and CDB retain the 256-token limit in that case.
See [prefill admission](../scheduling-policy.md#prefill-admission-and-progress).

Omitting the full-forward flag on `vllm-rlt serve` gives separate Prelude,
Core 0, Core 1 and Coda operations. Add `--rlt-sensenova-cdb` to batch
compatible Core rows across visits. The two switches are mutually exclusive.
CDB shares mHC and MLP work and uses separate attention metadata per visit.
Uniform decode batches can replay four stage graphs at exact sizes. Mixed
Core batches use eager execution. To inspect actual batches, use
`--rlt-trace-steps` and look for both depths in one Core step. Disable tracing
for timing. CDB is experimental. Batched greedy outputs can differ from the
native baseline, including on the Chinese comparison prompt.

With CDB, optionally add `--rlt-sensenova-packed-core` to route compatible
mixed batches through shared views of the per-visit KV and GDN pages. The
adapter falls back to per-depth attention if the storage cannot be shared.
Use a separate benchmark directory for packed runs.

## Check outputs and performance

Use one new output directory per revision. Freeze the inputs once. Supply the
pinned ShareGPT corpus with `freeze --sharegpt PATH` to include W6 and W7.

```bash
url=http://127.0.0.1:8000
out=artifacts/sensenova-$(git rev-parse --short HEAD)
mkdir -p "$out"
bench=(python benchmarks/sensenova-serving.py "$MODEL" "$out/frozen.json")
"${bench[@]}" freeze
# Run with the native service first.
python benchmarks/compare-sensenova.py "$url" "$MODEL" "$out/native.json"
"${bench[@]}" run native "$url" "$out/raw" --workload W2-C32-N64
# Restart with the corresponding RLT option before measuring each candidate.
candidate=rlt-full  # or rlt-cdb
python benchmarks/compare-sensenova.py "$url" "$MODEL" "$out/$candidate.json" \
  --reference "$out/native.json"
"${bench[@]}" run "$candidate" "$url" "$out/raw" --workload W2-C32-N64
"${bench[@]}" summarize "$out/raw" --candidate "$candidate"
```

Compare serial, batched and concurrent requests separately. The benchmark
reports the median of at least three paired runs. Throughput uses candidate
over native and latency uses native over candidate. Each of the five ratios
must reach 95% in a workload for that workload to pass. Pending cases have
insufficient paired data.


## RTX 5090 validation

The following measurements used the fixed-depth adapter at `5e8aa0e` before
the optional packed CDB path was added. The vLLM checkout was `6b013f5`,
with PyTorch 2.14.0+cu132. Both services used the settings above with the
adaptive prefill threshold and identical frozen inputs. The first three
runs per arm passed 13 of 14 cases. W6-C8-N64 reached 90.0% on P95 TTFT.
We added three runs for each arm on that case and included all six in the
median. All 6,672 requests across 90 runs completed.

| Case | Runs/arm | Native tok/s | rlt-full tok/s | Throughput | TTFT P50/P95 | TPOT P50/P95 | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| W1-C1-N8 | 3 | 51.19 | 51.18 | 100.0% | 99.7% / 100.3% | 100.0% / 100.0% | Pass |
| W1-C1-N64 | 3 | 51.19 | 51.20 | 100.0% | 99.9% / 100.0% | 100.0% / 100.0% | Pass |
| W2-C32-N64 | 3 | 1089.47 | 1089.99 | 100.0% | 99.8% / 99.6% | 99.8% / 99.8% | Pass |
| W3-C1-N8 | 3 | 40.51 | 40.50 | 100.0% | 99.9% / 100.1% | 100.0% / 100.0% | Pass |
| W3-C1-N64 | 3 | 40.38 | 40.42 | 100.1% | 100.3% / 100.5% | 100.0% / 100.0% | Pass |
| W3-C4-N8 | 3 | 93.34 | 93.26 | 99.9% | 99.9% / 99.9% | 100.0% / 100.0% | Pass |
| W3-C16-N32 | 3 | 156.45 | 156.63 | 100.1% | 100.0% / 100.1% | 100.2% / 100.2% | Pass |
| W4-C32-N64 | 3 | 167.47 | 167.75 | 100.2% | 100.1% / 99.9% | 100.6% / 100.1% | Pass |
| W5-C8-N32 | 3 | 328.13 | 327.93 | 99.9% | 100.0% / 100.9% | 99.9% / 99.9% | Pass |
| W5-C8-N64 | 3 | 325.53 | 325.15 | 99.9% | 99.1% / 99.5% | 99.9% / 99.8% | Pass |
| W6-C8-N64 | 6 | 333.40 | 331.54 | 99.4% | 100.0% / 100.4% | 100.1% / 99.6% | Pass |
| W6-C8-N256 | 3 | 340.81 | 340.01 | 99.8% | 99.7% / 99.6% | 100.0% / 99.4% | Pass |
| W7-C32-N64 | 3 | 976.33 | 982.94 | 100.7% | 101.2% / 95.4% | 99.8% / 100.8% | Pass |
| W7-C32-N256 | 3 | 1057.27 | 1060.49 | 100.3% | 99.5% / 96.5% | 100.4% / 98.5% | Pass |

With identical offline batches, both engines produced the same 4,064 token
IDs and sampled logprobs across 127 requests. In an additional HTTP test
with the adaptive threshold disabled, 11 of 16 long completions matched.
Online outputs can vary with batching. At the measured revision, disabling
the adaptive threshold left 9 of 14 full-forward cases passing. That revision
still capped a lone request when adaptive prefill was off.

In a separate screen without the adaptive threshold, CDB achieved 94.6%,
85.8% and 89.4% of native throughput on W2-C32-N64, W3-C16-N32 and
W4-C32-N64 respectively. Each missed the gate. W4 median TTFT fell
from 11.93 s to 9.36 s while P95 TPOT increased to 136.57 ms.
These measurements exclude packed Core.
