# Performance and Evaluation

Compare equal-depth execution first to isolate the plugin's overhead.
Then vary decode depth on the same checkpoint to measure the
quality–efficiency tradeoff. Use separate runs for timing and profiling.

## Comparison

| Arm | Engine | Model and work |
| --- | --- | --- |
| A | Native vLLM | Inkling VarLoop at the checkpoint's full three-pass depth |
| B | vLLM-RLT | Same VarLoop checkpoint and three-pass depth |
| C | vLLM-RLT | Same VarLoop checkpoint with a reduced request-level decode depth |

A–B compares engines at the same computation budget. B–C compares
different computation budgets on the same engine and weights. Prefill
and the first output token remain full-depth in all three arms. Use the
separately trained Inkling Fixed Loop checkpoint only for a separately
identified model comparison.

The comparison can use different physical GPUs. Reporting the GPU model
and count for each configuration helps readers assess hardware differences.
To isolate the change, try to match the software and checkpoint revisions,
tokenizer, KV capacity, graph mode, parallel sizes, server limits,
sampling, and arrival order. For synthetic workloads, hold the generated
token budget fixed. For natural workloads, log EOS, lengths, and errors.

After warmup, two independent runs per configuration with profiling off
can be enough when results are stable. If the variation between runs is
as large as the difference between configurations, consider more runs.
Report individual results and effective settings, including any padding
or fallback.

## Metrics

| Layer | Record |
| --- | --- |
| Client | Output tokens per second, request completion rate, TTFT, TPOT, and ITL percentiles |
| Scheduler | Prelude/Core/Coda dispatch counts, real Core rows per dispatch, and observed decode depth |
| GPU | Physical forward groups, graph replay coverage, model/operator time, and peak device memory |
| Quality | Token agreement for equal-depth greedy checks, task accuracy and output lengths when depth changes |

TTFT measures time to the first token. TPOT is the per-request mean
interval after the first token. ITL reports observed intervals between
streamed token deliveries. Keep latency distributions separate from
the aggregate measured throughput. Core batch width is measured in
actual token rows. Report graph padding separately.

## Published Evidence

The plugin has scoped correctness checks, including equal-depth Inkling
comparisons and request-level depth tracing. They do not measure
throughput. The public W1–W7 commands reproduce the workload definitions.
The current documentation does not report a qualified three-arm
performance result. Checkpoint-specific accuracy evidence and its
provenance are maintained separately.
[Serving tests](testing.md#real-service-e2e) · [Accuracy](accuracy.md)

Run [the benchmark protocol](../benchmarks/README.md#serving-benchmarks)
to collect results and follow [Profiling](profiling.md) to investigate
individual execution costs.
