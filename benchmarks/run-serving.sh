#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 || $# > 5 )); then
  printf 'Usage: %s <W1..W7> <native|rlt-full|rlt-variable> <base-url> <varloop-checkpoint> [decode-loops]\n' "$0" >&2
  exit 2
fi

workload=$1
arm=$2
url=${3%/}
checkpoint=$4
depth=${5:-2}
corpus=${RLT_SHAREGPT_PATH:-}
output_dir=${RLT_BENCH_OUTPUT:-bench-results}
repetitions=${RLT_BENCH_REPETITIONS:-2}

if [[ ! $repetitions =~ ^[1-9][0-9]*$ ]]; then
  printf 'Expected a positive integer for RLT_BENCH_REPETITIONS.\n' >&2
  exit 2
fi

case "$workload" in
  W1) prompt=128; output=128; concurrency=1; requests=64 ;;
  W2) prompt=128; output=128; concurrency=32; requests=64 ;;
  W3) prompt=4096; output=128; concurrency=1; requests=64 ;;
  W4) prompt=4096; output=128; concurrency=32; requests=64 ;;
  W5) prompt=1024; output=512; concurrency=8; requests=32 ;;
  W6) concurrency=8; requests=64 ;;
  W7) concurrency=32; requests=64 ;;
  *)
    printf 'Unknown workload: %s\n' "$workload" >&2
    exit 2
    ;;
esac

case "$arm" in
  native|rlt-full) request_options=() ;;
  rlt-variable)
    case "$depth" in
      1|2) request_options=(--extra-body "{\"vllm_xargs\":{\"rlt_target_loops\":$depth}}") ;;
      *) printf 'Use decode depth 1 or 2 for the variable arm.\n' >&2; exit 2 ;;
    esac
    ;;
  *)
    printf 'Unknown benchmark arm: %s\n' "$arm" >&2
    exit 2
    ;;
esac

if [[ $workload == W6 || $workload == W7 ]]; then
  if [[ ! -f $corpus ]]; then
    printf 'Set RLT_SHAREGPT_PATH to a local ShareGPT-format JSON file.\n' >&2
    exit 2
  fi
  dataset=(--dataset-name sharegpt --dataset-path "$corpus" --sharegpt-output-len 512)
else
  dataset=(--dataset-name random --random-input-len "$prompt" --random-output-len "$output"
    --random-range-ratio 0 --ignore-eos)
fi

mkdir -p "$output_dir"
for ((repetition = 1; repetition <= repetitions; repetition++)); do
  vllm bench serve --backend openai --base-url "$url" --endpoint /v1/completions \
    --model "$checkpoint" --tokenizer "$checkpoint" --tokenizer-mode inkling \
    --served-model-name inkling --seed 0 --temperature 0 --num-warmups 8 \
    --max-concurrency "$concurrency" --request-rate inf --num-prompts "$requests" \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir "$output_dir" \
    --result-filename "$workload-$arm-$repetition.json" \
    "${dataset[@]}" "${request_options[@]}"
done
