# Profiling

Collect unprofiled timings first. Trace a representative workload
separately so profiler overhead does not enter the reported results.
Keep the checkpoint, prompts, launch flags, and capture shapes fixed
between baseline and candidate.

## Scheduler and Worker Evidence

Use `--rlt-trace-steps` for a short request replay. From `rlt step` logs
count operations and sum actual span token counts. Match positions and
depths for a request before drawing conclusions about reduced work.
These records describe logical dispatch, whose count may differ from
GPU execution groups. Ouro logs committed depths. Inkling logs eligible
speculation verdicts. Capture and fallback diagnostics belong in the
same run record.
[Model runner](model-runner.md) · [Serving flags](serving.md#launch-flags)

## Capture CPU and CUDA Events

On a dedicated test server, append a profiler configuration to the
working serve command. Use an existing or writable output directory.

```bash
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"./rlt-traces","torch_profiler_with_stack":false}'
```

After warmup, start profiling, send a small fixed workload, and stop
profiling to flush the trace.

```bash
curl --fail --silent --show-error -X POST http://localhost:8000/start_profile
bash examples/request.sh http://localhost:8000 inkling
curl --fail --silent --show-error -X POST http://localhost:8000/stop_profile
```

The profile routes require a configured upstream profiler. For a second,
shorter trace set `torch_profiler_with_stack` to true to help associate
CPU stacks with operator or launch intervals. Use `torch_profiler_record_shapes`
for shape diagnosis where necessary. Store full traces separately from
timing output. [Pinned profiler config](https://github.com/vllm-project/vllm/blob/v0.35.0rc0/vllm/config/profiler.py)

## Interpreting a Trace

1. Locate a steady-state window and separate prefill from decode.
2. Count physical forward groups and graph replays using the GPU
   timeline and runtime diagnostics.
3. Compare GPU compute, CPU gap or launch cost, and transfers rather
   than adding overlapping durations.
4. Check whether a speed change corresponds to fewer operations, wider
   real batches, changed output length, or a different graph path.
5. Record the code revision, GPU, backend, bucket shapes, and artifact
   path. Inspect token and depth evidence before attributing a gain.

See [Performance and Evaluation](performance.md) for what to publish.
