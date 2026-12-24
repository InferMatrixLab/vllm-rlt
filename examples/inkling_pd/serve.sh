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
# Configure each role independently. Keep the native eager launch by default.
execution=(--enforce-eager)
padding=${RLT_GRAPH_PADDING:-false}
if [[ $padding != true && $padding != false ]]; then
  echo "RLT_GRAPH_PADDING must be true or false" >&2
  exit 2
fi
first_prelude=${RLT_FIRST_PRELUDE_GRAPH:-false}
if [[ $first_prelude != true && $first_prelude != false ]]; then
  echo "RLT_FIRST_PRELUDE_GRAPH must be true or false" >&2
  exit 2
fi
if [[ $first_prelude == true && ( $role != decode || -z ${RLT_GRAPH_SIZES:-} ) ]]; then
  echo "RLT_FIRST_PRELUDE_GRAPH requires decode with RLT_GRAPH_SIZES" >&2
  exit 2
fi
if [[ -n ${RLT_GRAPH_SIZES:-} ]]; then
  if ! [[ $RLT_GRAPH_SIZES =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
    echo "RLT_GRAPH_SIZES expects comma-separated positive integers" >&2
    exit 2
  fi
  if [[ $role == prefill ]]; then
    graph='{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[SIZES]}'
  else
    graph='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[SIZES]}'
  fi
  execution=(--compilation-config "${graph/SIZES/$RLT_GRAPH_SIZES}")
elif [[ $padding == true ]]; then
  echo "RLT_GRAPH_PADDING requires RLT_GRAPH_SIZES" >&2
  exit 2
fi
extra='{"backends":["UCX"],"rlt_graph_padding":'"$padding"
if [[ $role == decode ]]; then
  extra+=',"rlt_first_prelude_graph":'"$first_prelude"
fi
extra+='}'
config='{"kv_connector":"NixlConnector","kv_buffer_device":"cuda","kv_role":"ROLE","kv_load_failure_policy":"fail","kv_connector_extra_config":EXTRA}'
config=${config/EXTRA/$extra}
exec vllm-rlt serve "$MODEL_DIR" --host "${HTTP_HOST:-127.0.0.1}" --port "$port" \
  --language-model-only --served-model-name "${SERVED_MODEL_NAME:-inkling}" \
  --tensor-parallel-size "${TP_SIZE:-1}" \
  --dtype bfloat16 "${execution[@]}" --no-async-scheduling \
  --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --max-model-len "${MAX_MODEL_LEN:-4608}" --max-num-seqs "${MAX_NUM_SEQS:-12}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-512}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.89}" --seed 0 --generation-config vllm \
  --scheduler-cls vllm_rlt.core.pd_nixl.InklingNixlScheduler \
  --kv-transfer-config "${config/ROLE/$native_role}"
