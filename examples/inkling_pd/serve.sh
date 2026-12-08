#!/usr/bin/env bash
set -euo pipefail
role=${1:?usage: serve.sh prefill-or-decode port [tmpfs|nixl]}
port=${2:?set a loopback port}
: "${MODEL_DIR:?set the local Inkling-2 Mini VarLoop checkpoint path}"
: "${RLT_PD_ROOT:?set the same private shared directory for both instances and the client}"
: "${CUDA_VISIBLE_DEVICES:?select the GPUs for this instance}"
backend=${3:-tmpfs}
tp=${TP_SIZE:-1}
case "$role" in prefill) native_role=kv_producer ;; decode) native_role=kv_consumer ;; *) exit 2 ;; esac
case "$tp" in 1|2) ;; *) echo "TP_SIZE must be 1 or 2" >&2; exit 2 ;; esac
extra=()
case "$backend" in
  tmpfs) scheduler=vllm_rlt.core.pd.InklingPDScheduler ;;
  nixl)
    scheduler=vllm_rlt.core.pd_nixl.InklingNixlScheduler
    export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=$((port+100))
    export VLLM_KV_CACHE_LAYOUT=LBNHC UCX_TLS=${UCX_TLS:-cuda_ipc,cuda_copy,sm,self,tcp}
    export UCX_NET_DEVICES=${UCX_NET_DEVICES:-lo} UCX_PROTO_ENABLE=y
    config='{"kv_connector":"NixlConnector","kv_buffer_device":"cuda","kv_role":"ROLE","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"rlt_receive_timeout_s":90}}'
    extra=(--kv-transfer-config "${config/ROLE/$native_role}")
    ;;
  *) echo "Unknown transport: $backend" >&2; exit 2 ;;
esac
export RLT_PD_ROLE="$role" VLLM_PLUGINS=rlt
exec vllm-rlt serve "$MODEL_DIR" --host 127.0.0.1 --port "$port" --language-model-only \
  --served-model-name inkling --tensor-parallel-size "$tp" --dtype bfloat16 --enforce-eager \
  --no-async-scheduling --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --max-model-len 4608 --max-num-seqs 12 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.89 --seed 0 --generation-config vllm \
  --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' \
  --scheduler-cls "$scheduler" "${extra[@]}"
