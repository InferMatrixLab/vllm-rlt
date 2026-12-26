#!/usr/bin/env bash
# Nanbeige4.2-3B adaptation of benchmarks/run-serving.sh (RFC #236 W1-W7, fixed-loop arms).
# Covers the 14-case matrix: W1a..W5b are the 10 synthetic cases; W6/W7 need ShareGPT.
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
  printf 'Usage: %s <case> <native|rlt-full> <base-url> [repetitions]\n' "$0" >&2
  printf 'Cases: W1a W1b W2 W3a W3b W3c W3d W4 W5a W5b W6a W6b W7a W7b\n' >&2
  exit 2
fi

case_id=$1
arm=$2
url=${3%/}
reps=${4:-3}
MODEL=${NANBEIGE_MODEL:-${HOME}/models/Nanbeige4.2-3B}
SHAREGPT=${RLT_SHAREGPT_PATH:-${HOME}/bench/sharegpt.json}
output_dir=${RLT_BENCH_OUTPUT:-${HOME}/bench-results}
VENV=${RLT_BENCH_VENV:-${HOME}/venvs/vllm}

case "$case_id" in
  W1a) prompt=128;  output=128; concurrency=1;  requests=8  ;;
  W1b) prompt=128;  output=128; concurrency=1;  requests=64 ;;
  W2)  prompt=128;  output=128; concurrency=32; requests=64 ;;
  W3a) prompt=4096; output=128; concurrency=1;  requests=8  ;;
  W3b) prompt=4096; output=128; concurrency=1;  requests=64 ;;
  W3c) prompt=4096; output=128; concurrency=4;  requests=8  ;;
  W3d) prompt=4096; output=128; concurrency=16; requests=32 ;;
  W4)  prompt=4096; output=128; concurrency=32; requests=64 ;;
  W5a) prompt=1024; output=512; concurrency=8;  requests=32 ;;
  W5b) prompt=1024; output=512; concurrency=8;  requests=64 ;;
  W6a) concurrency=8;  requests=64  ;;
  W6b) concurrency=8;  requests=256 ;;
  W7a) concurrency=32; requests=64  ;;
  W7b) concurrency=32; requests=256 ;;
  *)
    printf 'Unknown case: %s\n' "$case_id" >&2
    exit 2
    ;;
esac

case "$arm" in
  native|rlt-full|main|plugin) request_options=() ;;
  *)
    printf 'Unknown benchmark arm: %s\n' "$arm" >&2
    exit 2
    ;;
esac

if [[ $case_id == W6* || $case_id == W7* ]]; then
  if [[ ! -f $SHAREGPT ]]; then
    printf 'ShareGPT corpus not found at %s\n' "$SHAREGPT" >&2
    exit 2
  fi
  dataset=(--dataset-name sharegpt --dataset-path "$SHAREGPT" --sharegpt-output-len 512)
else
  dataset=(--dataset-name random --random-input-len "$prompt" --random-output-len "$output"
    --random-range-ratio 0 --ignore-eos)
fi

mkdir -p "$output_dir"
for repetition in $(seq 1 "$reps"); do
  $VENV/bin/vllm bench serve --backend openai --base-url "$url" --endpoint /v1/completions \
    --model "$MODEL" --tokenizer "$MODEL" \
    --served-model-name nanbeige --seed 0 --temperature 0 --num-warmups 8 \
    --max-concurrency "$concurrency" --request-rate inf --num-prompts "$requests" \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir "$output_dir" \
    --result-filename "$case_id-$arm-$repetition.json" \
    "${dataset[@]}" "${request_options[@]}"
done
