# ARLoop on Ascend A5

Use the Ascend MRv2 worker with a local ARLoop checkpoint on one Ascend
950DT. This recipe covers synchronous BF16 eager inference and ACLGraph
decode. The model has three fixed passes in both prefill and decode.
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
0.25, seed 0, and a 30-second shutdown timeout. It disables async
scheduling, graph capture and prefix caching. The RLT server reads the local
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
one NPU graph per depth and exact batch size. The outer scheduler, sampling,
prefill and batches containing any prefill work stay eager. The original
`arloop-ascend` variant sets `--enforce-eager` to disable graph execution.

After running the checks below, inspect the trace in the run directory.

```bash
grep 'rlt arloop aclgraph capture .*profile=False' service.log
grep 'rlt arloop aclgraph replay ' service.log | \
  sed -E 's/^.*replay //; s/ request_ids=.*//' | sort | uniq -c
grep -m 3 'rlt arloop aclgraph eager .*reason=prefill' service.log
```

Expect six captures and replay counts for depths 0, 1 and 2 at batch
sizes 1 and 2. The counts depend on request scheduling. Match the ID in
each saved completion to the prefixes in `request_ids` and `rlt step core`.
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
    A[OpenAI completions] --> S[LoopScheduler]
    S --> W[LoopNPUWorker and LoopNPUModelRunner]
    W --> N[LoopARLoopAscendModelState]
    N -->|Ascend attention metadata| M[LoopARLoopForCausalLM]
    M --> P0[Depth 0]
    P0 -->|slots and value embeddings| P1[Depth 1]
    P1 -->|slots and value embeddings| P2[Depth 2]
    P0 --> K0[KV pass0]
    P1 --> K1[KV pass1]
    P2 --> K2[KV pass2]
    P2 --> L[Final norm, tied LM head and sampling]
    L -->|next token| S
    L -->|done| E[Response]
```

Each pass runs the same block weights. Every block selects
`pass_attns[depth]`, which owns its own logical KV layer. AttnRes and
RoPE with Q/K normalization use the adapter's PyTorch paths on NPU.
vLLM-Ascend supplies attention and paged KV management. Using the GPU
model state here can fail on missing host sequence lengths during the
first real request even if server startup succeeds.

Inspect `rlt arloop npu kv` in the trace for distinct layer names per pass.
The expected per-pass counts are 18 or 24. For the first prompt, match its
HTTP completion ID against `rlt step core` lines. Each group has depths
0, 1 and 2. Only depth 2 has `sample=True`. Each `rlt commit` reports
depth 3, the number of completed passes. With 32 outputs there are 96 core
spans, including the prefill that emits the first token. A mixed batch
can contain multiple spans on the same line.

This recipe covers the two listed checkpoints on a single device.
Async scheduling, speculative decoding, LoRA, prefix reuse, distributed
inference and other checkpoint revisions are outside its scope. Disable
step tracing for timing measurements.
