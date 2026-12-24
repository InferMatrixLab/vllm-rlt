# Inkling 1P1D with vLLM NIXL

Use two private vLLM endpoints with identical Inkling loop weights,
the pinned vLLM build and NIXL/UCX installed on both hosts. The router
requires Python and httpx. See the [state and lifetime contract](../../docs/inkling-pd.md).

## Start both services

Set `MODEL_DIR` to the local checkpoint path on each host. The model supplies
its layer count, Core range and loop depth. Set `TP_SIZE` to the same value
on both sides. Expose the corresponding local GPU IDs in each terminal.
Both services use the alias `inkling` by default. To change it, export
`SERVED_MODEL_NAME` in both terminals and pass the same name to `bench.py --model`.

```bash
export MODEL_DIR=/path/to/inkling
CUDA_VISIBLE_DEVICES=0 bash examples/inkling_pd/serve.sh prefill 8100
```

```bash
export MODEL_DIR=/path/to/inkling
CUDA_VISIBLE_DEVICES=1 bash examples/inkling_pd/serve.sh decode 8101
```

The examples use HTTP ports 8100 and 8101 and NIXL side channels 8200 and
8201. All four listeners bind to loopback by default. For
separate hosts, set `HTTP_HOST` and `VLLM_NIXL_SIDE_CHANNEL_HOST` to a
reachable private address on each host. Set `VLLM_NIXL_SIDE_CHANNEL_PORT`
when the default (HTTP port + 100) is unavailable. Choose the UCX transport
and interface through `UCX_TLS` and `UCX_NET_DEVICES` for your deployment.
Protect all endpoints from untrusted clients.

### Optional graph modes

Leave `RLT_GRAPH_SIZES` unset on either role to keep that instance eager.
Set it before the corresponding launch for exact replay. On P the values
count **tokens** in PIECEWISE graphs. On D they count **requests** in
FULL_DECODE_ONLY graphs. To also allow padding to the next captured size,
set `RLT_GRAPH_PADDING=true` on that role. Run the following exports in
the corresponding terminals **before** starting the services.

```bash
# P
export RLT_GRAPH_SIZES=128,512 RLT_GRAPH_PADDING=true
# D
export RLT_GRAPH_SIZES=1,2,4,8 RLT_GRAPH_PADDING=true
```

On D, set `RLT_FIRST_PRELUDE_GRAPH=true` with `RLT_GRAPH_SIZES` to replay
the first Prelude after a completed READ. This works with exact widths
and with padding. The first Prelude runs eagerly by default.

P and D can use different policies. Sizes above the largest shared bucket
stay eager. Review the [replay constraints](../../docs/inkling-pd.md#decode-graphs)
before enabling graphs.

## Run the trusted router

```bash
python examples/inkling_pd/bench.py \
  --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8101 \
  --model inkling --cases 128/32 513/32 --concurrency 1 4 --output results.jsonl
```

`proxy.py` implements the routing step inside the trusted client. It takes
token IDs and a fixed output budget. Pass `model="my-alias"` to `generate()`
if the services use a custom alias. The client forwards only parameters
returned by P and never exposes them in the output. With a budget of one
it skips D.

The example runs colocated generation on P and 1P1D on the same prompts.
TTFT and TPOT use client time in seconds. Each event stores the arrival
time relative to submission and the number of tokens received together.
A grouped arrival does not provide individual inter-token intervals.
Use this example for smoke testing. Warm up both instances and record
repeated windows before drawing performance conclusions.
