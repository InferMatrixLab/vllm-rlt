# Getting Started

Install vLLM-RLT, serve an Inkling-2 Mini checkpoint, and send a
completion request to vLLM's OpenAI-compatible API.

Use Linux with Git, curl, `uv`, an NVIDIA GPU, and the CUDA toolkit.
vLLM-RLT supports Python 3.11–3.14. These steps use Python 3.12.

## 1. Create a Python environment

Start in your workspace directory. Replace `.rlt-env` with your preferred
environment name in both commands.

```bash
uv venv --python 3.12 .rlt-env
source .rlt-env/bin/activate
```

Keep the environment active through installation and server startup.

## 2. Install vLLM

Build vLLM `v0.35.0rc0` for its native Inkling-2 Mini backend.

```bash
git clone --branch v0.35.0rc0 --depth 1 https://github.com/vllm-project/vllm.git vllm-0.35.0rc0
uv pip install --torch-backend=auto ./vllm-0.35.0rc0
```

## 3. Install vLLM-RLT

From the same source workspace, clone and install the plugin.

```bash
git clone --branch vllm-rlt-plugin2 https://github.com/InferMatrixLab/vllm-rlt.git
uv pip install --torch-backend=auto -e ./vllm-rlt
```

Verify the vLLM version, plugin registration metadata, and CLI before serving.

```bash
python - <<'PYTHON'
from importlib.metadata import entry_points, version

assert version("vllm") == "0.35.0rc0"
assert any(
    ep.name == "rlt" and ep.value == "vllm_rlt.plugin:register"
    for ep in entry_points(group="vllm.general_plugins")
)
print("vLLM", version("vllm"), "with the RLT entry point installed")
PYTHON
vllm-rlt serve --help=all | grep -- --rlt-trace-steps
```

See the [compatibility matrix](compatibility.md) for the GPU and feature scope.

## 4. Serve Inkling-2 Mini

Download a checkpoint with the Hugging Face CLI. Use the command for your
checkpoint below, or substitute the path to weights you already have.
The CLI selects the RLT scheduler and worker and defaults to eager
execution and asynchronous scheduling.

### Fixed Loop

The fixed checkpoint runs three loops for prefill and decode. [Fixed model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./inkling-fixed
vllm-rlt serve ./inkling-fixed \
  --served-model-name inkling --language-model-only
```

### VarLoop

The VarLoop checkpoint runs three loops by default and supports per-request
decode depth. [VarLoop model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)

```bash
hf download thinkingmachines/TML-d24-varloop-research --local-dir ./inkling-varloop
vllm-rlt serve ./inkling-varloop \
  --served-model-name inkling --language-model-only
```

## 5. Send your first request

In a second terminal, check that the server reports healthy. Then send a
text completion request.

```bash
curl --fail --silent --show-error http://localhost:8000/health
```

```bash
curl http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","prompt":"The capital of France is","max_tokens":16,
       "temperature":0}'
```

With VarLoop, add `"vllm_xargs":{"rlt_target_loops":1}` to the request body to
use one loop for subsequent decode tokens. The prompt and first output token
still use all three loops.

## Use the vLLM CLI directly

```bash
VLLM_PLUGINS=rlt vllm serve /path/to/inkling-varloop \
  --served-model-name inkling --language-model-only \
  --enforce-eager --generation-config vllm --async-scheduling \
  --scheduler-cls vllm_rlt.core.async_scheduler.LoopAsyncScheduler \
  --worker-cls vllm_rlt.worker.gpu_worker.LoopWorker
```
