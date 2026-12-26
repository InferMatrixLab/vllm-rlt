export NANBEIGE_MODEL=/home/weiyiming/models/Nanbeige4.2-3B
export RLT_SHAREGPT_PATH=/home/weiyiming/bench/sharegpt.json
export RLT_BENCH_OUTPUT=/home/weiyiming/bench-results/C-fallback
export RLT_BENCH_VENV=/home/weiyiming/venvs/vllm
mkdir -p $RLT_BENCH_OUTPUT
for CASE in W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b; do
  echo "=== case $CASE $(date -u) ==="
  bash ~/vllm-rlt/scripts/run_serving_nanbeige.sh $CASE native http://127.0.0.1:8003 3
done
echo C_FALLBACK_DONE
