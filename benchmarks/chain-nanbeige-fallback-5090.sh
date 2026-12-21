#!/bin/bash
# Arm C chain: stock vLLM transformers backend (RFC Group A baseline) vs plugin results.
export RLT_BENCH_OUTPUT=/workspace/wym/bench-results/C-native
export RLT_BENCH_VENV=/workspace/wym/venvs/rlt-gpu
export RLT_SHAREGPT_PATH=/workspace/wym/sharegpt.json
mkdir -p $RLT_BENCH_OUTPUT
for CASE in W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b; do
  echo "=== case $CASE $(date -u) ==="
  bash /workspace/wym/scripts/run_serving_nanbeige.sh $CASE native http://127.0.0.1:8007 3
done
echo C_V2_DONE > /workspace/wym/bench-results/C-native/C_V2_DONE
