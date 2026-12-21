#!/usr/bin/env bash
# RFC 001 /70 campaign on Thor: 14 cases x 2 arms x 3 reps, sequential per arm.
set -uo pipefail
export NANBEIGE_MODEL=/home/weiyiming/models/Nanbeige4.2-3B
export RLT_SHAREGPT_PATH=/home/weiyiming/bench/sharegpt.json
export RLT_BENCH_OUTPUT=/home/weiyiming/bench-results
export RLT_BENCH_VENV=/home/weiyiming/venvs/vllm
cd /home/weiyiming/bench
CASES=${CASES:-W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b}
for arm in main plugin; do
  case $arm in
    main) url=http://127.0.0.1:8002 ;;
    plugin) url=http://127.0.0.1:8001 ;;
  esac
  for c in $CASES; do
    echo "=== $arm $c start $(date +%T) ==="
    bash run_serving_nanbeige.sh "$c" "$arm" "$url" 3
    echo "=== $arm $c done $(date +%T) rc=$? ==="
  done
done
echo ALL_DONE
