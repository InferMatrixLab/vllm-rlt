# ADR 0001: Same-host Ascend HCCL PD transfer

- Status: Accepted
- Scope: plugin2 V1 worker connector

## Decision

RLT exposes `HcclConnector` through vLLM's V1 `KVConnectorBase_V1`. A Prefill
rank and its paired Decode rank communicate through a two-rank HCCL subgroup.
The subgroup is warmed with a one-byte `batch_isend_irecv` before request work.
Every generation is serialized by transfer ID because Ascend P2P matching uses
pair operation order in addition to the tag.

Decode reserves its KV blocks and staging slot before Prefill queues a transfer.
The receive plan allocates device buffers without posting `irecv`. The control
plane sends `start_receive` after the source has submitted the matching sequence.
Completed receives copy into the destination KV and hidden state, record a device
event, and emit the receipt only after that event is queryable. Commit counts,
acknowledgements, transfer generations, cancellation and both local and remote
release conditions are validated by `PDTransferConnector`.

The initial NPU profile is same-host 2P2D with equal pools, full BF16 prefill,
fixed loop depth and `last_exited` KV. Prefix imports, prefix caching, chunked or
wavefront prefill, FP8 scales, cross-host groups and unsupported attention
backends are rejected before worker launch.

## Configuration

Pass vLLM's `--kv-transfer-config` with
`{"kv_connector":"HcclConnector","kv_role":"kv_both","kv_connector_module_path":"vllm_rlt.kv_transfer.hccl_connector"}`
and set RLT PD options through `additional_config`, or use the corresponding
`--rlt-pd-*` flags exposed by `vllm-rlt serve`.
