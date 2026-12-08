# Testing

Choose the test layer that can prove the behavior under review. Unit
tests exercise contracts and scheduling logic. Checkpoint sweeps and
client-server cases add coverage for real kernels and service behavior.

## CPU Regressions

CI installs the pinned vLLM source for Python imports and CPU PyTorch.
Use the same settings for the CPU regression suite.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu \
  python -m pytest -q
```

| Area | Representative tests |
| --- | --- |
| API and engine contracts | [Engine](../tests/plugin/test_engine_contract.py), [request patch](../tests/plugin/test_request_patch.py), [runtime arguments](../tests/plugin/test_runtime_args.py) |
| Scheduler lifecycle and dispatch | [Aging](../tests/plugin/test_scheduler_aging.py), [batching](../tests/plugin/test_scheduler_batching.py), [merging](../tests/plugin/test_scheduler_merging.py) |
| Async and KV pressure | [Async](../tests/plugin/test_scheduler_async.py), [rollback](../tests/plugin/test_scheduler_rollback.py) |
| Graph and intermediate state | [Graph execution](../tests/plugin/test_cuda_graph_execution.py), [metadata](../tests/plugin/test_cuda_graph_metadata.py), [state routing](../tests/plugin/test_state_routing.py) |
| Evaluation tooling | [GSM8K protocol](../tests/test_gsm8k_accuracy.py), [backend comparison](../tests/test_gsm8k_backends.py) |

See the [workflow](../.github/workflows/cpu-tests.yml) for the full pinned
dependency setup and Mypy configuration. CPU tests do not execute CUDA kernels.

## GPU Tests

Activate a CUDA-enabled environment. Choose an allocated GPU before
running `--run-gpu`. The test option requires `CUDA_VISIBLE_DEVICES` explicitly.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python -m pytest -q --run-gpu -m gpu
```

GPU-marked tests cover kernel and execution behavior within their given
inputs. Use a separate real checkpoint run to qualify a serving recipe.

## Ascend HCCL PD Tests

The four-rank smoke test must run on one host with two Prefill and two Decode
NPUs. The rank order is `P0, P1, D0, D1`, which matches the pair groups created
by `HcclTransport`.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  torchrun --nproc_per_node=4 -m pytest -q tests/npu/test_ascend_pd_2p2d.py \
  --run-ascend-pd -m npu
```

The launch configuration passed to every vLLM process must contain
`rlt_pd=true`, `rlt_pd_prefill_devices=0,1`, `rlt_pd_decode_devices=2,3`,
`rlt_pd_device_type=npu`, and the HCCL V1 connector module path described in
[ADR 0001](adr/0001-ascend-pd-hccl.md). The local environment used for this
change has no Ascend NPU or vLLM installation, so this distributed command is
an execution checklist for an Ascend host.

## Real Service E2E

Launch native vLLM and RLT on the same Inkling VarLoop checkpoint with
the same served-model alias and equivalent full-depth, greedy settings.
Start RLT with `--rlt-trace-steps` and capture stdout and stderr. Use one
GPU per live server or run controlled sequential comparisons separately.

```bash
RLT_SMOKE_PLUGIN_URL=http://localhost:8000 \
RLT_SMOKE_NATIVE_URL=http://localhost:8001 \
RLT_SMOKE_MODEL=inkling \
RLT_SMOKE_STEP_LOG=/path/to/rlt-server.log \
python -m pytest -q tests/plugin/test_serving_smoke.py
```

The suite compares a 128-token greedy completion and checks actual
prefill and decode depths for requests targeting one, two, three, or
default passes. Missing endpoints or trace logs cause skips. Both cases
passed for the `f2308c2` runtime with vLLM `0.35.0rc0` on B300.
[Service tests](../tests/plugin/test_serving_smoke.py) ·
[Benchmark server setup](../benchmarks/README.md#serving-benchmarks)

## Accuracy Regression

The Ouro protocol freezes task inputs, tokenizer and checkpoint
revision, generation configuration, and the scoring rules. Inspect
errors, truncations, token agreement where applicable, task score and
observed decode depth as separate signals. [Accuracy protocol](accuracy.md)

## Style and Documentation

The current CI checks Ruff lint and formatting, Mypy, Clang-format,
CPU regressions, and repository-local documentation links. For examples,
validate shell syntax and payloads and report which commands were run
against actual services. [Development workflow](developer-guide.md)
