#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
  printf 'Usage: %s <base-url> <served-model-name> [target-loops]\n' "$0" >&2
  exit 2
fi

endpoint=${1%/}
payload=$(python - "$2" "${3:-}" <<'PYTHON'
import json
import sys

model, target = sys.argv[1:]
request = {
    "model": model,
    "prompt": "The capital of France is",
    "max_tokens": 16,
    "temperature": 0,
}
if target:
    depth = int(target)
    if depth < 1:
        raise SystemExit("target-loops must be a positive integer")
    request["vllm_xargs"] = {"rlt_target_loops": depth}
print(json.dumps(request))
PYTHON
)
curl --fail-with-body --silent --show-error \
  -H 'Content-Type: application/json' --data "$payload" \
  "$endpoint/v1/completions"
