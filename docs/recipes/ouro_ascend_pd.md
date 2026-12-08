# Ouro Ascend 2P2D PD

The deployment uses one vLLM process per NPU. For a two-Prefill/two-Decode
layout, use ranks 0 and 1 for Prefill and ranks 2 and 3 for Decode. Configure
`rlt_pd_prefill_devices=0,1`, `rlt_pd_decode_devices=2,3`, and
`rlt_pd_device_type=npu`. Set `rlt_pd_role=prefill` on the Prefill launch and
`rlt_pd_role=decode` on the Decode launch so scheduler delayed-free ownership
is explicit.

The KV connector configuration is

```json
{"kv_connector":"HcclConnector","kv_role":"kv_both","kv_connector_module_path":"vllm_rlt.kv_transfer.hccl_connector"}
```

Run the benchmark entry point with `--help` for launcher-specific process
arguments. The configuration checker can be run directly as

```bash
python benchmarks/ascend_pd_2p2d.py \
  --model /models/ouro-1.4b \
  --output /tmp/ascend-pd-manifest.json \
  --prefill-devices 0 1 --decode-devices 2 3
```

It validates the selected devices and writes the contract manifest before the
four-rank vLLM launch. Transfer counters are emitted by the connector through
the worker metrics endpoint after the serving run.
