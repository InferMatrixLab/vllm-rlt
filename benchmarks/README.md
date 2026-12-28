# Benchmarks

Run the clients from the repository root with the pinned vLLM environment
active. Save configuration and raw results next to the report. Performance
measurement, output agreement, and task accuracy are separate checks.
[Performance protocol](../docs/performance.md) · [Testing](../docs/testing.md)

## Serving Benchmarks

The native and RLT examples use one local Inkling VarLoop checkpoint
and a common eager configuration. The servers can run on different GPUs.
Recording the model and tokenizer revisions, GPU model and count, and
effective KV budget helps readers compare the results.

```bash
checkpoint=/path/to/inkling-varloop
common=(--served-model-name inkling --language-model-only --enforce-eager
  --async-scheduling --generation-config vllm --no-enable-prefix-caching
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096
  --kv-cache-memory-bytes 4294967296)

VLLM_PLUGINS="" vllm serve "$checkpoint" "${common[@]}"
```

For arms B and C, start RLT with the same checkpoint and flags.
If you reuse the native server's address, stop that server first.

```bash
vllm-rlt serve "$checkpoint" "${common[@]}"
```

Wait for `/health` after each startup. The benchmark script uses the
upstream `vllm bench serve` client and requests the server alias
`inkling`. For the full-depth arms it uses the checkpoint's default
three loops. For the variable arm it sends a single per-request decode
depth, which defaults to two.

| Workload | Prompt → max output | Concurrency cap | Requests |
| --- | --- | --- | --- |
| W1 | 128 → 128 | 1 | 64 |
| W2 | 128 → 128 | 32 | 64 |
| W3 | 4096 → 128 | 1 | 64 |
| W4 | 4096 → 128 | 32 | 64 |
| W5 | 1024 → 512 | 8 | 32 |
| W6 | ShareGPT → 512 | 8 | 64 |
| W7 | Same ShareGPT selection → 512 | 32 | 64 |

W1–W5 use fixed lengths and ignore EOS. W6/W7 require a local
ShareGPT-format JSON with enough eligible conversations, supplied by
`RLT_SHAREGPT_PATH`. Record the file hash and reuse the file with the
same seed in both cases. Those requests allow natural EOS. These
commands match the workload shapes and can sample different prompt
IDs from historical replays.

The following example runs W1–W7 for one arm on the selected server.
Use distinct output directories for different checkpoints or settings.

```bash
export RLT_SHAREGPT_PATH=/path/to/sharegpt.json
checkpoint=/path/to/inkling-varloop
arm=native  # Repeat with rlt-full and rlt-variable on the RLT server.
for workload in W1 W2 W3 W4 W5 W6 W7; do
  bash benchmarks/run-serving.sh "$workload" "$arm" http://localhost:8000 "$checkpoint"
done
```

The script defaults to two runs per workload and arm. Each run includes
eight warmup requests and saves a separate JSON file under `bench-results/`.
Two runs can be enough when results are stable. For more or fewer runs,
set `RLT_BENCH_REPETITIONS` to a positive integer, for example
`export RLT_BENCH_REPETITIONS=4` before the loop.

Review failures, actual lengths, latency distributions, and variability
before comparing runs. Use [the service smoke tests](../docs/testing.md#real-service-e2e)
for token and depth agreement. Use [Profiling](../docs/profiling.md) to
collect separate execution evidence.

## Accuracy Regression

The [Ouro GSM8K-87 protocol](../docs/accuracy.md) covers dataset and
checkpoint pinning, the fixed and adaptive runs, and reference
comparison. It uses `python -m benchmarks.gsm8k`. Record scores and
depths alongside the saved protocol.

## Native Activation

Run the benchmark from the CUDA environment used to build the optional
operator.

```bash
python -m benchmarks.kernels.silu_and_mul --help
```

Record Torch, CUDA, dtype, shapes, and target GPU. The two-input benchmark
measures the activation itself. Use a separate serving profile to measure
projection unpacking and the rest of the model.
[Kernel notes](../docs/kernels.md)
