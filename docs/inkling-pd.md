# Inkling prefill and decode disaggregation

[Start one prefill engine (P) and one decode engine (D)](../examples/inkling_pd/README.md)
with the pinned vLLM build. Both engines need identical weights, loop depth,
TP degree and cache layout. They can have different numbers of KV blocks.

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

- **P** can retire the worker slot as soon as sampling finishes. When
  `request_finished_all_groups()` grants a lease, the scheduler keeps the
  source pages until the aggregate `finished_sending` notification, including
  native lease expiry. If validation fails before publication, P returns an
  error and waits for the control step that discards the unpublished route.
- **D** holds the request in `WAITING_FOR_REMOTE_KVS` until all ranks finish
  the READ. Only then does it mark L tokens computed and admit the request
  with full destination block tables. A failed load or an invalid page
  rejects the request.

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
device KV and the hybrid cache manager. The example ignores EOS to serve a
fixed token budget. The scheduler requires synchronous dispatch because
publication and page release rely on committed receipts. Async lookahead,
prefix reuse, speculation and shared pass caches can change the committed
frontier. LoRA, bidirectional transfer, host buffering, sleep, hot reload
and mixed parallel topologies are outside this path. HTTP and NIXL addresses
are independently configurable. Cross-host RDMA still needs validation.

Each role starts eager so a basic deployment needs no graph inventory.
Opt in separately on P or D. The scheduler authorizes the whole logical
step and each worker chooses a width from the common capture inventory.
Exact replay is the default with graphs enabled. Set `"rlt_graph_padding": true`
in that role's `kv_connector_extra_config` to allow the next larger capture.
A missing width falls back to eager before selection. If a rank cannot honor
a selected width, the engine stops to avoid mismatched collectives.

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

With padding enabled, three requests can use the four-row graph while
only three rows get positions, KV slots and logits.

### Prefill graphs

On P, replace `--enforce-eager` with
`--compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[128,512]}'`.

Choose token capacities within the scheduler budget. At a 512-token chunk
limit, a 513-token prompt has a one-token tail. With padding enabled the
tail can use the 128-token capture, but only one token advances the cache.
The transfer still covers 513 positions.

Only remote-decode prefills at one depth with committed start positions can
replay. Mixed batches, local generation and recomputed prefills run eagerly.
P publishes once after the last Coda, so partial chunks and padding never
enter the transfer descriptors.
