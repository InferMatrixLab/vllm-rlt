# Ouro ordinary sparse decode: reference and H20 probes

These standalone tools support the [FlashLoop discussion](https://github.com/InferMatrixLab/vllm-rlt/issues/156#issuecomment-7449723667). They do not modify Plugin2, depend on its runtime, or implement sparse serving. The shared Plugin2 base for the planned integration is `cf7e2bb9922a377ec9f217259f7554bb47e1bdb5`.

## CPU oracle and fixed replay

Run from this directory, using the standard library:

```sh
python -B -m unittest discover -v
python -B replay.py
python -B replay.py --manifest > workload.json
```

The one-layer oracle computes causal attention over absolute positions. Pass 2 selects legal keys and records their probability mass, the full reference output, and their weighted contribution. Passes 3 and 4 reuse the same record: subtract the weighted contribution from the full reference output and add the consuming pass's selected-only attention output scaled by the saved mass. Ties favor lower positions as a deterministic test convention. Tests cover masking, tie order, full retention, recorded selection, and request/head isolation. The two sparse modes matched all 512 consumed key records and had zero output difference on the small fixed replay. Six tests passed.

The separate manifest contains synthetic 512/2,048/8,192-token prompts at 1/4 requests, with 64 fixed continuation IDs per request. Use one manifest for all three future serving arms. It is not a quality corpus.

## Independent H20 probes

Measured on one H20 (97,871 MiB, driver 580.65.06), Python 3.12.3, PyTorch 2.8.0+cu128, and (real-weight probe only) Transformers 4.57.6. With that stack in an isolated CUDA environment, run from this directory; see the [official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/) if setting up PyTorch:

```sh
python -B h20_oracle_probe.py > /tmp/ouro-sparse-h20.jsonl
python -B dense_flash_control.py > /tmp/ouro-fused-dense-h20.jsonl

# Real-weight probe: obtain the official, pinned model and tokenizer locally.
hf download ByteDance/Ouro-1.4B \
  --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --local-dir ./model
sha256sum ./model/model.safetensors
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B ouro_hf_decode_probe.py \
  > /tmp/ouro-real-weight-h20.jsonl
```

The expected safetensors SHA-256 is `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`. The real-weight probe loads the official checkpoint's model code with `trust_remote_code=True`; use the pinned revision above. The local `real_indices.pt` emitted by the probe is not needed in the repository.

### Observations

The small CUDA oracle uses BF16 Q/K/V and FP32 scores, softmax, and accumulation. Maximum sparse output difference against the CPU float64 oracle was `4.64e-7`; with all keys retained, maximum difference against CUDA dense was `3.58e-7`. A separate synthetic K/V page-table remapping and batch-row reorder check matched the contiguous gather exactly. The full one-layer synthetic suite matched 86,160 selected IDs across six shapes; the two sparse paths returned identical outputs.

The table reports **four-pass, one-layer CUDA-event p50 in ms**, not serving TPOT. The synthetic probe holds the four Q/K/V triples fixed at each shape. Precomputed IDs are device resident in the timed interval; copies and preparation are excluded. Phase timings and p90 are in the raw data. Fused dense is a separately timed PyTorch Flash SDPA control, not Plugin2 Triton attention. Its BF16 output rounding differs from the FP32-accumulation probe.

| Context | Requests | Eager dense | Precomputed | Online | Fused dense |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 0.284 | 0.433 | 0.501 | 0.081 |
| 512 | 4 | 0.284 | 0.438 | 0.510 | 0.101 |
| 2,048 | 1 | 0.290 | 0.441 | 0.509 | 0.106 |
| 2,048 | 4 | 0.961 | 0.662 | 0.695 | 0.284 |
| 8,192 | 1 | 0.955 | 0.662 | 0.756 | 0.289 |
| 8,192 | 4 | 3.507 | 2.231 | 2.374 | 0.949 |

The unoptimized online path was slower than fused dense in every shape. The real-weight probe used HF eager, fixed four loops, one 512-token prompt and 16 fixed output positions, including 15 actual decode steps. It matched 302,208 selected IDs and produced identical logits for the two sparse arms. At 10% retention, sparse and dense agreed at 15/16 top-1 positions, with mean KL 0.03764. In one free-generation smoke prompt both paths answered correctly and hit the same stop string; this is not a task-quality estimate. The short all-key check matched 4/4 top-1 positions, not exact logits, in the mixed-arithmetic HF probe.

Raw observations, from before formatting-only cleanup and removal of unused probe locals: [synthetic](results/probe.jsonl), [fused dense](results/dense-flash.jsonl), [real weights](results/real.jsonl). The packaged Python was rechecked on CPU, not rerun on H20.

## Remaining Plugin2 work

The pinned vLLM dependency installation timed out on this H20; no Plugin2 engine, serving TPOT, real paged-cache scheduling or formal task quality was tested. Use the shared runtime and actual consuming row/pass page table when wiring the three arms. Freeze checkpoint, replay IDs, loop count, runtime/backend and cache constraints. Record actual prefill/decode boundaries, cache preemption and index residency/copies. Separate no-profiler TPOT, TTFT and throughput from the profiling of reference stats, selection and K/V gather. Measure free-generation quality and long-context retrieval separately from forced replay.
