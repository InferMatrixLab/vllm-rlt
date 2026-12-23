#!/usr/bin/env bash
set -euo pipefail
role=${1:?usage: serve.sh prefill-or-decode port}
port=${2:?set an HTTP port}
: "${MODEL_DIR:?set the Inkling-2 loop checkpoint path}"
: "${CUDA_VISIBLE_DEVICES:?select the GPUs for this instance}"
case "$role" in
  prefill) native_role=kv_producer ;;
  decode) native_role=kv_consumer ;;
  *) echo "expected prefill or decode" >&2; exit 2 ;;
esac

export VLLM_PLUGINS=rlt
export VLLM_NIXL_SIDE_CHANNEL_HOST=${VLLM_NIXL_SIDE_CHANNEL_HOST:-127.0.0.1}
export VLLM_NIXL_SIDE_CHANNEL_PORT=${VLLM_NIXL_SIDE_CHANNEL_PORT:-$((port + 100))}
export VLLM_KV_CACHE_LAYOUT=${VLLM_KV_CACHE_LAYOUT:-LBNHC}
config='{"kv_connector":"NixlConnector","kv_buffer_device":"cuda","kv_role":"ROLE","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"]}}'
exec vllm-rlt serve "$MODEL_DIR" --host "${HTTP_HOST:-127.0.0.1}" --port "$port" \
  --language-model-only --served-model-name inkling --tensor-parallel-size "${TP_SIZE:-1}" \
  --dtype bfloat16 --enforce-eager --no-async-scheduling \
  --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --max-model-len "${MAX_MODEL_LEN:-4608}" --max-num-seqs "${MAX_NUM_SEQS:-12}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-512}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.89}" --seed 0 --generation-config vllm \
  --scheduler-cls vllm_rlt.core.pd_nixl.InklingNixlScheduler \
  --kv-transfer-config "${config/ROLE/$native_role}"
