# ARLoop on Ascend A5

Use the Ascend MRv2 worker with a local ARLoop checkpoint on one Ascend
950DT. This recipe uses asynchronous scheduling for both BF16 eager
inference and ACLGraph decode. The model has three fixed passes in both
prefill and decode.
Leave per-request loop overrides and early exit unset.

| Model | Snapshot | Blocks | Head dimension | KV layers |
| --- | --- | ---: | ---: | ---: |
| osunlp/ARLoop-0.6B | `5cd28f3dbf0d46a7f82f9d34b62aca42ac0ab039` | 18 | 96 | 54 |
| osunlp/ARLoop-1.2B | `a29f310ac46646edf5c462425dc546b2ce7ea985` | 24 | 128 | 72 |

## Serving environment

The tested base image is `quay.io/ascend/cann:9.2.0-950-ubuntu22.04-py3.12-devel`.
The serving environment was provisioned separately in this container with
CANN 9.2.0, Python 3.12, torch 2.10.0+cpu, torch-npu 2.10.0.post7,
vLLM 0.34.0, vllm-ascend 0.34.0rc1 and Transformers 5.19.0. The torch-npu
extension supplies the device backend. The optional `vllm_ascend_C`
extension was unavailable in this environment.

Use a dedicated environment with the matching vLLM and Ascend packages
already installed. The repository's default vLLM pin is 0.35.0rc0.
Keep the tested A5 pair together. If the plugin entry points are absent,
install this checkout with `python -m pip install --no-deps -e .` inside
that dedicated environment. Leave both platform and general plugins enabled.
When a matching editable RLT install already exists, point `PYTHONPATH` at
this checkout for the server process and its children.

## Start the server

Run from the checkout in a shell with the Ascend environment loaded.
Set `MODELS` to the directory containing the two checkpoint directories.
Select one model at a time. Run the other size after the first server exits.

```bash
export REPO="$PWD"
export MODELS=/absolute/path/to/models
export SIZE=0.6B  # or 1.2B
export ASCEND_RT_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export RUN="$(mktemp -d)"
cd "$RUN"
bash "$REPO/examples/serve.sh" arloop-ascend "$MODELS/ARLoop-$SIZE" \
  --served-model-name "arloop-$SIZE" --rlt-trace-steps >service.log 2>&1
```

The example binds to loopback port 18341. It uses a 512-token model limit,
512 scheduled tokens per batch, at most two sequences, memory utilization
0.25, seed 0, and a 30-second shutdown timeout. It sets `--async-scheduling`
and disables graph capture and prefix caching. The RLT server reads the local
checkpoint using its registered adapter without executing model repository
code. Stop the foreground process with Ctrl+C.

## Enable ARLoop ACLGraph decode

Keep the same environment and choose `arloop-ascend-graph` in place of
`arloop-ascend`. Start each run in a fresh directory with the previous
server stopped.

```bash
export RUN="$(mktemp -d)"
cd "$RUN"
bash "$REPO/examples/serve.sh" arloop-ascend-graph "$MODELS/ARLoop-$SIZE" \
  --served-model-name "arloop-$SIZE" --rlt-trace-steps >service.log 2>&1
```

This variant uses memory utilization 0.20 and passes
`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2]}'`.
The CLI uses vLLM's CUDA-named options on Ascend. The RLT worker captures
one NPU graph per depth and exact batch size, plus a packed graph for each
eligible size of at least two. The outer scheduler, sampling,
prefill and execution groups containing any prefill work stay eager. The original
`arloop-ascend` variant sets `--enforce-eager` to disable graph execution.

Both variants use the same `LoopAsyncScheduler`, `LoopNPUWorker` and
`LoopNPUModelRunner` as Ouro on Ascend. Each token takes three CORE steps.
The scheduler can submit a known successor while a previous result is still
in flight. The device executes depths 0, 1 and 2 in order. Only depth 2
samples. When the output budget permits, the scheduler can also queue
depth 0 of the next token while waiting for the sample.

On one NPU, the scheduler can admit an independent prompt at depth 0
alongside work at depth 1 or 2. Requests arriving at different times can
then share a CORE dispatch while decoding at different depths. The ready
queues and scheduling policy still prefer a full same-depth batch. Each
request contributes at most one span to a dispatch. Requests that start
together may stay at the same depth throughout generation.

### Packed cross-depth decode

The same ready queues and packed decode plan used by Ouro can combine
ARLoop requests with the same fixed limit of three. The Worker checks
`can_pack_decode()` for a mixed-depth batch with one decode token per
request. `ARLoopPackedDecode` walks the 18 or 24 physical blocks **once**
for the batch. The depth vector selects each row's AttnRes weights,
active slots and block transitions. Depth 0 initializes its token embedding.
Continuing rows resume their own residual slots and value embeddings.
The Worker selects only depth-2 rows for logits and sampling, even when
those rows are non-contiguous.

For example, three rows at depths `[2, 0, 1]` share the same layer traversal.
Only the first row is sampled. The other rows save state at their request ID
and token position for depths 1 and 2. Each token still needs three passes.

The Ascend backend uses separate K and V tensors. At cache initialization
each physical layer binds three regions of one K allocation and one V
allocation. Ordinary per-pass attention and packed attention share these
pages. For a row at depth `d`, with `B` blocks per pass and block size `S`,
the read page is `page + d * B` and the write slot is `slot + d * B * S`.
Padding stays invalid. The adapter retains the original host sequence
lengths. No cache data moves between passes during decode.

Packed ACLGraph stages fresh depths, positions, token IDs, state, block
tables and slots before replay. The updatable attention tasks see the
same routed tables as the cache writer and the current sequence lengths.
Missing exact-size packed captures use packed eager computation.
Single-depth groups keep the per-depth path. Prefill and unsupported KV
layouts use ordinary execution groups. The packed path requires one
Ascend attention group on one device with async scheduling, a compatible
unquantized cache and no speculative decoding, LoRA or KV transfer.

After running the checks below, inspect the trace in the run directory.

```bash
grep 'rlt arloop aclgraph capture .*profile=False' service.log
grep -E 'rlt arloop packed (capture|forward|replay)' service.log | head
grep -m 3 'rlt step core .*prefill=False' service.log
grep 'rlt arloop aclgraph replay ' service.log | \
  sed -E 's/^.*replay //; s/ request_ids=.*//' | sort | uniq -c
grep -m 3 'rlt arloop aclgraph eager .*reason=prefill' service.log
```

Expect six per-depth captures for sizes 1 and 2 and one packed capture
for size 2 when all captures are available. Stagger requests during a long
generation. Match each mixed `rlt step core` containing only single-token
`prefill=False` spans to one `rlt arloop packed forward` with the same
request IDs. In graph mode, also check for one `rlt arloop packed replay`
per captured mixed batch. Match completion IDs to request ID prefixes.
Check the returned token IDs against the eager run and a local reference.
Capture alone cannot establish that a request used the graph. A warning
about unsupported configuration or a stream resource limit can leave
some or all batches running eagerly.

## Check the endpoint

In a second shell in the same container, run from the checkout after
`Application startup complete`. Use the same `SIZE` and a fresh output
directory. The command saves each request and response including token IDs.

```bash
SIZE=0.6B
python examples/arloop_check.py --model "arloop-$SIZE" --output "checks-$SIZE"
```

This probes health and model discovery, sends three distinct prompts
(5, 8 and 166 input tokens), repeats the first, then batches the second
and first together. The greedy output budgets are 32, 8 and 4 tokens.
For reference comparison, add `--reference /path/to/reference.json`.
The default smoke check alone establishes repeatability and batch consistency.

## Generate an independent reference

Run this optional step separately with the server stopped, in the repository
root using a dedicated Transformers 5.22.0 environment with the same torch
and torch-npu builds. Review the pinned checkpoint's custom Python code
first. Only this reference uses `trust_remote_code=True` for those local files.

```bash
export SIZE=0.6B MODELS=/absolute/path/to/models ASCEND_RT_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
python - <<'PY'
import json
import os
from pathlib import Path

import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
from examples.arloop_check import CASES

torch.npu.set_device(0)
path = Path(os.environ["MODELS"]) / ("ARLoop-" + os.environ["SIZE"])
opts = dict(local_files_only=True, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(path, **opts)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **opts)
model = model.eval().to("npu:0")
reference = {}
for name, (prompt, count) in CASES.items():
    batch = tok(prompt, return_tensors="pt").to("npu:0")
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=count, do_sample=False, use_cache=True)
    reference[name] = dict(prompt=prompt, input_ids=batch.input_ids.tolist(),
                           generated_ids=out[0, batch.input_ids.shape[1]:].tolist())
with open("reference-" + os.environ["SIZE"] + ".json", "x") as f:
    json.dump(reference, f)
PY
```

## Follow a single request

```mermaid
flowchart TD
    A[OpenAI completions] --> S[LoopAsyncScheduler]
    S --> W[LoopNPUWorker and LoopNPUModelRunner]
    W --> N[LoopARLoopAscendModelState]
    N -->|Ascend attention metadata| M[LoopARLoopForCausalLM]
    M --> P0[Depth 0]
    P0 -->|next CORE step| P1[Depth 1]
    P1 -->|next CORE step| P2[Depth 2]
    P0 --> K0[KV pass0]
    P1 --> K1[KV pass1]
    P2 --> K2[KV pass2]
    P2 --> L[Final norm, tied LM head and sampling]
    L -->|next token| S
    L -->|done| E[Response]
```

The Ascend and CUDA runners share `LoopARLoopForCausalLM`, including the
weight loader, AttnRes schedule and per-request state. Each pass runs the
same block weights. In a single-depth group each block selects
`pass_attns[depth]`, which owns
its own logical KV layer. NPU uses the PyTorch AttnRes path and performs
RoPE in FP32 before casting back to the activation dtype for Q/K RMSNorm.
`ARLoopAscendGraphManager` captures per-depth and packed functions.
vLLM-Ascend supplies attention and paged KV management. Using the GPU
model state here can fail on missing host sequence lengths during the
first real request even if server startup succeeds.

Inspect `rlt arloop npu kv` in the trace for distinct layer names per pass.
The expected per-pass counts are 18 or 24. Match the first prompt's HTTP
completion ID to `rlt step core`, replay and commit lines. For 32 outputs
and one prefill chunk, expect 32 commits at depth 3 in either mode.

| Mode | Prefill spans | Decode spans | Graph replays |
| --- | ---: | ---: | ---: |
| Eager | 3 | 93 | 0 |
| ACLGraph, one request and all captures available | 3 | 93 | 93 |

Prefill emits the first token. For each subsequent token, check that its
`token_start` appears at depths 0, 1 and 2 with `prefill=False`. Only
the final depth has `last_core=True` and `sample=True`. With async
scheduling, trace lines for the next token can precede the commit line
for the current one. Use the request ID and token position to group them.

This recipe covers the two listed checkpoints on a single device.
Speculative decoding, LoRA, prefix reuse, distributed inference and other
checkpoint revisions are outside its scope. Disable step tracing for
timing measurements.
