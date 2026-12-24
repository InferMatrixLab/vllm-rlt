# Inkling prefill and decode disaggregation

[Run the example](../examples/inkling_pd/README.md) with the vLLM version pinned by
the plugin. Start one prefill instance (P) and one decode instance (D). Each
instance can use tensor parallelism. The two instances must load identical
weights, use the same TP degree and agree on the cache layout.

## Request boundary

For a prompt of length L and an output budget of N tokens, the trusted router
sends P the prompt, a budget of one and `kv_transfer_params={"do_remote_decode": true}`.
P finishes every chunk, including the final Coda. It samples T0 and returns
the native NIXL pull parameters with the result. The parameters also carry an
Inkling layout fingerprint, the source block capacity and a
checksum binding the token history (including T0) to the producer request,
registration generation and block IDs. P and D can have different capacities.

The router delivers T0 and forwards the parameters unchanged to D, with
`prompt + [T0]` and a budget of N − 1. D imports the L-token prefix and
computes **one** new position at L. Its first output is T1. This works because
every pass has committed by the handoff. The intermediate activations and
the residual stack belong to the completed prompt. A one-token request
runs locally on P and never establishes a lease.

## State and ownership

- The model adapter derives all logical attention and Short Conv owners
  from the checkpoint's Core range and configured depth. Each Core layer
  contributes one pair per pass. Each outer layer contributes one pair.
  The adapter compares the real views against the native allocator's
  shapes, strides, element types, offsets, backing storage and bounds.
  Hybrid groups may legally share backing storage.
- vLLM's NIXL connector registers the regions, resolves TP rank mapping,
  clips sliding windows, builds the READ descriptors and tracks leases.
  `request_finished_all_groups()` tells P when to defer freeing its pages.
  P can release its worker slot immediately. Pages stay pinned until the
  aggregated `finished_sending` response, including native lease expiry.
- D allocates its own blocks and reserves space for T0. Only the imported
  prefix is visible to the READ. At a page boundary the new page belongs
  to D alone. No source block ID is used as a local address.
- While waiting for the READ, D keeps the request in
  `WAITING_FOR_REMOTE_KVS`. Successful completion on every rank advances the
  prefix to L. Normal scheduler admission then installs the request and its
  full block tables on the worker. The first D step cannot race the READ.
- A loop dispatch can issue multiple physical forwards. Connector metadata
  is consumed once on a separate zero-token `no_forward()` dispatch.
  The model runner uses a scheduler capability and an adapter hook for
  this purpose. It does not import the PD scheduler or inspect the model type.

The scheduler forwards native transfer statistics to vLLM's metrics path.
With stats enabled, inspect the `vllm:nixl_*` counters on D for completed
transfers, bytes and elapsed times.

## Failure and trust boundary

Run the endpoints on a trusted private network. Only the router may supply
transfer parameters. Never forward such fields from a public request. The
checksums detect accidental mismatch and provide no authentication. The
router must forward each successful response **once**, immediately, to a
single D. Start a fresh prefill on retry. Use fresh engine and request IDs.
Never replay an old descriptor. Drain active requests and outstanding leases
before replacing an engine. In-place sleep, remapping and hot reload are
outside this protocol.

NIXL maintains its own clock offset, renewals and READ expiry checks. D's
local timeout (`rlt_receive_timeout_s` in `kv_connector_extra_config`,
default 90 seconds) is separate. A failed load or invalid destination page
fails the request. Cancellation before allocation sends the native empty
notification. Once submitted, a READ retains its destination pages through
cancellation or timeout until all ranks are quiescent. If a second timeout
elapses without completion, the engine fails closed and requires restart.

## Execution limits

Use greedy full-depth text generation with independent BF16 pass caches,
static device KV, hybrid cache management and equal TP. Direct pull is
unidirectional. The example uses a fixed output budget and ignores EOS.
Prefix reuse and speculative decoding would change the imported frontier.
Adapters would require matching adapter identities across the two engines.

The scheduler uses synchronous dispatch so the publication and release
decisions see committed step receipts. Each engine starts eagerly by default. The producer
supports PIECEWISE graphs and the consumer supports FULL_DECODE_ONLY.
Connector actions stay outside capture and replay. Async lookahead,
shared pass caches, bidirectional transfer, host buffering and mixed
parallel topologies are unsupported. Configure a separate network endpoint
for each service and side channel. A configurable network endpoint alone
does not establish multi-host transport qualification.

### Decode graphs

On D, replace `--enforce-eager` with a native
`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8]}'`.
Choose widths appropriate to the service concurrency. In exact mode a missing
width takes the eager path before a graph is selected.

The READ runs on a separate control step. By default D runs the first
Prelude eagerly. The imported one-token suffix can then use Core and
Coda graphs if MRv2 classifies it as decode.
It keeps its prompt identity for positions, sampling and cache accounting.
Ordinary decode can replay from Prelude. The worker checks the captured
widths across TP ranks at startup. A worker-local miss after a shared replay
decision stops the engine to avoid mismatched collective execution.

To replay the first Prelude as well, set `"rlt_first_prelude_graph": true`
in D's `kv_connector_extra_config` with `FULL_DECODE_ONLY`. All ranks must
finish the READ first. MRv2 installs each request and its block tables
outside the graph. Only the forward for the final prompt token over a
nonempty imported prefix can join existing decode rows. Recomputed
requests and other prompt chunks stay eager.

To let D use the next captured size, set `"rlt_graph_padding": true` in
the consumer's `kv_connector_extra_config`. The default is exact replay
when graphs are requested. With sizes 1, 2, 4 and 8, three live rows can
use the four-row graph. Only three rows get positions, KV slots and logits.
Requests wider than the largest shared capture run eagerly. The scheduler
sends the policy with the plan, so a worker cannot widen a batch locally.


### Prefill graphs

On P, replace `--enforce-eager` with
`--compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[128,512]}'`.
Choose token capacities within the scheduler budget. The same connector
option, `"rlt_graph_padding": true`, enables padding on P independently of D.
With a 512-token chunk limit, a 513-token prompt uses 512 and 1 real tokens.
The last token can borrow capacity 128 but remains a prefill token. Only the
real spans update attention, convolution state and sampling positions.

The scheduler authorizes a pure remote-decode prefill at one depth with
committed start positions. Local generation, mixed batches and recomputed
prefills run eagerly. No transfer sees partial chunks. P exports the actual
prompt length and samples once after the last Coda. The connector retains
source pages until completion and D uses its own page IDs. Extra graph
capacity never enters the transfer descriptor list.
