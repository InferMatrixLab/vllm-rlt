#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s <fixed|varloop|ouro|arloop-ascend> <checkpoint-directory> [serve flags...]\n' "$0" >&2
  exit 2
fi

variant=$1
checkpoint=$2
shift 2
case "$variant" in
  arloop-ascend)
    exec vllm-rlt serve "$checkpoint" --host 127.0.0.1 --port 18341 \
      --dtype bfloat16 --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
      --max-model-len 512 --max-num-batched-tokens 512 --max-num-seqs 2 \
      --gpu-memory-utilization 0.25 --shutdown-timeout 30 --seed 0 "$@"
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
