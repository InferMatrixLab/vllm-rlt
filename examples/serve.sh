#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  printf 'Usage: %s <fixed|varloop|ouro> <checkpoint-directory> [serve flags...]\n' "$0" >&2
  exit 2
fi

variant=$1
checkpoint=$2
shift 2
case "$variant" in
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
