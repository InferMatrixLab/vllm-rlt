# Ouro Ascend 2P2D

This recipe runs four independent vLLM V1 services on four Ascend devices.
Each Prefill/Decode pair owns a two-rank HCCL process group. The request
protocol is standard PD handoff. Prefill computes the prompt KV and samples
the first token. Decode receives the KV and runs the remaining decode steps.
No hidden-state transfer is used.

## Start

Use the source checkouts in the current environment and keep the launcher in
the foreground so `Ctrl-C` closes all four workers.

The matching vLLM-Ascend package must be installed in the active environment
so its generated hardware build metadata and platform entry point are present.
The checkout path is added to `PYTHONPATH` for the source modules.

```bash
cd /data/disk/lh/vllm-rlt
export PYTHONPATH=/data/disk/lh/vllm-rlt:/data/disk/lh/vllm-ascend:${PYTHONPATH}
export VLLM_PLUGINS=rlt,ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model
export VLLM_HOST_IP=192.168.0.130
export HCCL_IF_IP=192.168.0.130
export HCCL_SOCKET_IFNAME=enp67s0f5
export GLOO_SOCKET_IFNAME=enp67s0f5
export TP_SOCKET_IFNAME=enp67s0f5
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=400
export TEST_MF_TRANSPORT_FULL_MESH=1

python benchmarks/ascend_pd_2p2d.py \
  --model /data/disk/lh/models/Ouro-1.4B \
  --served-model-name ouro \
  --prefill-devices 0 1 --decode-devices 2 3 \
  --hccl-if-ip 192.168.0.130 --hccl-socket-ifname enp67s0f5 \
  --master-addr 127.0.0.1 --master-port 29600 \
  --prefill-ports 8100 8101 --decode-ports 8200 8201 \
  --proxy-port 8000 \
  --output /tmp/ouro-ascend-pd.json \
  --log-dir /tmp/ouro-ascend-pd
```

The launcher passes the following connector configuration to every service.

```json
{
  "kv_connector": "HcclConnector",
  "kv_role": "kv_both",
  "kv_connector_module_path": "vllm_rlt.kv_transfer.hccl_connector"
}
```

The pair index selects `master_port + pair_index` for the stateless HCCL
rendezvous. A request is assigned to a pair in round-robin order. The proxy
uses one stable `request_id` and `transfer_id` for both services.

## Request

The proxy accepts non-streaming OpenAI completions. Greedy output can be
compared with a single-service baseline using the returned `token_ids`.

```bash
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'content-type: application/json' \
  -d '{"model":"ouro","prompt":"The capital of France is","max_tokens":32,"temperature":0,"return_token_ids":true}' \
  | tee /tmp/ouro-ascend-pd-response.json
```

For a baseline, launch one `vllm-rlt serve` process with the same model,
`--dtype bfloat16`, `--enforce-eager`, `--no-enable-prefix-caching`, and
`--max-model-len` settings, then send the same request. Compare
`choices[0].token_ids` exactly. The first ID in the PD response comes from
Prefill and the remaining IDs come from Decode.

## Stress and shutdown

Send more than `--max-num-seqs` requests concurrently to exercise remote
waiting and destination slot reuse. Every request must complete before the
launcher is stopped. `Ctrl-C` sends SIGTERM to all four services and then
forcibly terminates any process that does not exit within 30 seconds. Logs are
written to `--log-dir`.

To only validate the four-device contract and write a manifest, add
`--no-launch`.
