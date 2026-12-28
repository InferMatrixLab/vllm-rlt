# Inkling prefill and decode disaggregation

Run one prefill engine (P) and one decode engine (D) with the pinned vLLM
build and native NIXL. Both engines need identical weights, loop depth,
TP degree and cache layout. They can have different numbers of KV blocks.

## Engine configuration

Use `vllm-rlt serve` on both sides with these options. This example sets up P.
On D, replace `kv_producer` with `kv_consumer`. The pinned vLLM build resolves
`NixlConnector` and `NixlPullConnector` to the same pull implementation.

```bash
vllm-rlt serve "$MODEL_DIR" --host "$HTTP_HOST" --port "$HTTP_PORT" \
  --language-model-only --dtype bfloat16 --enforce-eager --no-async-scheduling \
  --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --scheduler-cls vllm_rlt.core.pd_nixl.InklingNixlScheduler \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail"}'
```

Give each engine its own GPU set and HTTP endpoint. Set
`VLLM_NIXL_SIDE_CHANNEL_HOST` and `VLLM_NIXL_SIDE_CHANNEL_PORT` on each
engine to an address reachable by the peer. Use the same
`VLLM_KV_CACHE_LAYOUT` on both sides.

## Request boundary

An Inkling prompt crosses engines only after its final Coda. At that point
all passes have committed their attention and Short Conv state, so D can
continue without the prompt's intermediate activations or residual stack.

For an output budget of one the router uses ordinary generation on P and
never opens a lease. For a larger budget it follows three steps.

1. Send the prompt of length L to P with `max_tokens=1` and
   `kv_transfer_params={"do_remote_decode": true}`. P finishes all prompt
   chunks and returns the first sampled token T0 with native NIXL pull parameters.
2. Deliver T0 to the client and send `prompt + [T0]` to D with the remaining
   budget. Forward the parameters from P unchanged, exactly once.
3. D reads the L committed positions, then computes position L from T0. Its
   first sample is T1. Reserving T0's slot separately keeps its new page out
   of the READ when L falls on a block boundary.

## State and ownership

The Inkling adapter reads the attention and Short Conv names from the loaded
layers. It checks each Core pass and each outer layer against the native
allocator's shape, stride, dtype, storage, offset and bounds. Multiple views
may share storage. The layout fingerprint covers the ordered cache groups
and depth, while a checksum ties the prompt and T0 to the source request,
registration generation, capacity and block IDs.

vLLM's NIXL connector registers the regions, maps TP ranks, clips sliding
windows and builds the READ descriptors. D uses its own block IDs. The two
engines handle the lifetimes independently.

- **P** can retire the worker slot as soon as sampling finishes. It returns
  pages outside the final sliding window before exporting the live blocks.
  When `request_finished_all_groups()` grants a lease, the scheduler keeps
  those blocks until the aggregate `finished_sending` notification, including
  native lease expiry. If validation fails before publication, P returns an
  error and waits for the control step that discards the unpublished route.
- **D** holds the request in `WAITING_FOR_REMOTE_KVS` until all ranks finish
  the READ. Only then does it mark L tokens computed and admit the request
  with full destination block tables. A failed load or an invalid page
  rejects the request.

D respects `max_async_kv_loads_per_step` for new READs and
`max_num_inflight_kv_loads` for outstanding loads. Only an explicit
in-flight limit permits a READ while all worker slots are occupied, and
only if the pool can still serve earlier decodes. A completed import
counts until installation, and a canceled READ counts until completion.
`PAUSED_NEW` stops new READs while allowing requests that already hold KV
to finish. `PAUSED_ALL` defers installation until resume.

One logical loop step can issue several physical forwards. To avoid submitting
the same transfer twice, the runner consumes connector metadata once in a
zero-token `no_forward()` call. A control step carrying model work or request
updates fails before dispatch. Native worker polling continues between steps
and vLLM owns connector shutdown. With stats enabled, D exposes completed
transfers, bytes and elapsed times through the `vllm:nixl_*` metrics.

## Failure and trust boundary

Keep both HTTP and NIXL endpoints private. The checksum detects accidental
mismatches but cannot authenticate a route. Accept transfer parameters only
from the trusted router, forward promptly to a single D and restart from P
with a fresh request ID on retry. Drain requests and outstanding leases before
replacing an engine, then use a fresh engine ID.

NIXL checks the remote lease using its own clock offset and renewals. D also
limits how long it will wait with `rlt_receive_timeout_s` in
`kv_connector_extra_config` (90 seconds by default). A cancellation before
allocation sends an empty notification. After submission, cancellation or
timeout keeps destination pages reserved until every rank drains the READ.
If the second timeout expires first, the engine stops and needs a restart.

## Execution limits

Use greedy, full-depth text generation, independent BF16 pass caches, static
device KV and the hybrid cache manager. The scheduler requires synchronous
dispatch because publication and page release rely on committed receipts.
Async lookahead, prefix reuse, speculation and shared pass caches can
change the committed frontier. LoRA, bidirectional transfer, host buffering,
sleep, hot reload and mixed parallel topologies are outside this path.
Cross-host RDMA still needs validation.

The command above starts both engines eagerly. To enable CUDA Graphs on
either role, replace `--enforce-eager` as shown below. The scheduler can
require eager execution for the current dispatch. Otherwise, workers use
the common RLT graph path to choose the smallest compatible capture from
the shared inventory. If none fits, all ranks run eagerly. A rank that
cannot bind its local rows after selection stops execution to avoid
mismatched collectives.

### Decode graphs

On D, replace `--enforce-eager` with
`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8]}'`.

By default, D runs the first Prelude eagerly after the READ. Once the
worker confirms one-token decode geometry, Core and Coda can replay while
T0 retains its prompt position. Ordinary decode can replay from Prelude.

To include the first Prelude, set `"rlt_first_prelude_graph": true` in D's
`kv_connector_extra_config`. All ranks must finish the READ first. MRv2
installs the request and its block tables outside the graph. Only the
forward for the last prompt token over a nonempty imported prefix can join
existing decode rows. Recomputed requests and other prompt chunks stay eager.

With captures at 1, 2, 4 and 8, five requests use the eight-row graph.
Only the five live rows receive positions, KV slots and logits.

### Prefill graphs

On P, replace `--enforce-eager` with
`--compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[128,512]}'`.

Choose token capacities within the scheduler budget. At a 512-token chunk
limit, a 513-token prompt has a one-token tail. That tail can use the
128-token capture, but only one token advances the cache.
The transfer still covers 513 positions.

Only remote-decode prefills at one depth with committed start positions can
replay. Mixed batches, local generation and recomputed prefills run eagerly.
P publishes once after the last Coda, so partial chunks and padding never
enter the transfer descriptors.
