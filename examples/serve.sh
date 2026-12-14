#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s <fixed|varloop|ouro|arloop-ascend|arloop-ascend-graph> <checkpoint-directory> [serve flags...]\n' "$0" >&2
  exit 2
fi

variant=$1
checkpoint=$2
shift 2
case "$variant" in
  arloop-ascend|arloop-ascend-graph)
    mode=(--enforce-eager)
    memory=0.25
    if [[ "$variant" == arloop-ascend-graph ]]; then
      mode=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2]}')
      memory=0.20
    fi
    exec vllm-rlt serve "$checkpoint" --host 127.0.0.1 --port 18341 \
      --dtype bfloat16 "${mode[@]}" --no-async-scheduling --no-enable-prefix-caching \
      --max-model-len 512 --max-num-batched-tokens 512 --max-num-seqs 2 \
      --gpu-memory-utilization "$memory" --shutdown-timeout 30 --seed 0 "$@"
    ;;
  fixed|varloop)
    exec vllm-rlt serve "$checkpoint" --served-model-name inkling --language-model-only "$@"
    ;;
  ouro)
    exec vllm-rlt serve "$checkpoint" --served-model-name ouro --trust-remote-code \
      --dtype bfloat16 --attention-backend TRITON_ATTN --no-async-scheduling --enforce-eager "$@"
    ;;
  *)
    printf 'Unknown model variant: %s\n' "$variant" >&2
    exit 2
    ;;
esac
