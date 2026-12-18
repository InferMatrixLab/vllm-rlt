# Run single-host Inkling 1P1D

Install the plugin following the [getting started guide](../../docs/getting-started.md). Use the pinned vLLM revision, a local Inkling-2 Mini VarLoop checkpoint, BF16 CUDA devices, Safetensors and Python requests. The NIXL backend also needs native vLLM's NIXL bindings and UCX with CUDA IPC support. Both services and the client must run as the same trusted user with access to the same private directory. The example binds to loopback.

Run from the repository root in Bash. Select either backend and create a fresh directory on tmpfs. The single-host TP1 example uses two GPUs.

```bash
export MODEL_DIR=/path/to/Inkling-2-Mini-VarLoop
export RLT_PD_ROOT=$(mktemp -d /dev/shm/inkling-pd.XXXXXX)
backend=nixl  # or tmpfs
export TP_SIZE=1
CUDA_VISIBLE_DEVICES=0 bash examples/inkling_pd/serve.sh prefill 8000 "$backend" &
prefill_pid=$!
CUDA_VISIBLE_DEVICES=1 bash examples/inkling_pd/serve.sh decode 8001 "$backend" &
decode_pid=$!
```

Wait for both local endpoints to return HTTP 200 on `/health`. The native pull side channels use ports 8100 and 8101. Send one prompt with 32 token IDs, requesting eight output tokens.

```bash
python examples/inkling_pd/bench.py --prefill http://127.0.0.1:8000 \
  --decode http://127.0.0.1:8001 --root "$RLT_PD_ROOT" --backend "$backend" \
  --tp "$TP_SIZE" --modes pd --cases 32/8 --concurrency 1 --output pd-requests.jsonl
kill "$decode_pid" "$prefill_pid"
```

For equal TP2, use four GPUs, set `TP_SIZE=2`, and select `0,1` for prefill and `2,3` for decode. The host-staged path has device results at TP2. Native NIXL has device results at TP1 and CPU descriptor coverage at TP2. See the [execution contract and limitations](../../docs/inkling-pd.md).
