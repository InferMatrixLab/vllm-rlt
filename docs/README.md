# Documentation

Start with the model and serving guides to run a checkpoint. Continue
with the runtime guides to understand how loop operations are batched,
executed, and validated.

## User Guides

| Guide | Topics |
| --- | --- |
| [Getting Started](getting-started.md) | Install vLLM and RLT, download weights, and send a first request |
| [Serving and Configuration](serving.md) | Launch flags, request options, streaming, and graph startup |
| [Inkling PD](inkling-pd.md) | Prefill and decode disaggregation over the native NIXL connector |
| [GLM-5.4 PD](glm54-pd.md) | GLM-5.4 prefill and decode disaggregation over native NIXL (`1P+1D`) |
| [Model Recipes](model-recipes.md) | Checkpoints, startup configurations, and supported execution paths |
| [Compatibility](compatibility.md) | Version pin, Python, CUDA, hardware, parallel and feature gates |
| [Troubleshooting](troubleshooting.md) | Build, model loading, cache capacity, graph, and trace diagnostics |
| [Examples](../examples/README.md) | Model startup and completion scripts |

## Runtime Design

| Guide | Topics |
| --- | --- |
| [Architecture](architecture.md) | vLLM integration, component boundaries, and request lifecycle |
| [Scheduling Policy](scheduling-policy.md) | Request ordering, ready views, operation choice, batch formation and preemption |
| [Model Runner](model-runner.md) | MRv2 inputs, logical-to-physical dispatch, state routing and sampling |
| [KV Cache](kv-cache.md) | Allocation, rollback, layouts, prefix reuse and lifetime |
| [CUDA Graphs](cuda-graphs.md) | Capture modes, warmup, buffers and fallback |
| [Speculative Decoding](speculative-decoding.md) | Inkling draft, verification, acceptance and rejection |

## Performance and Evaluation

| Guide | Topics |
| --- | --- |
| [Performance](performance.md) | Fair comparison, workload and evidence boundaries |
| [Benchmarks](../benchmarks/README.md) | W1–W7 serving workloads, accuracy and native activation |
| [Accuracy](accuracy.md) | Ouro GSM8K-87 protocol and exit-depth evidence |
| [Profiling](profiling.md) | Step logs, CPU/CUDA capture and interpretation |

## Development

| Guide | Topics |
| --- | --- |
| [Development Workflow](developer-guide.md) | Contribution, validation and review |
| [Model Adaptation](model-adaptation.md) | Adapter and runtime contracts |
| [Testing](testing.md) | CPU, GPU, real-service and accuracy checks |
| [Native Kernels](kernels.md) | Optional SiLU-and-Mul build and fallback |
| [Release History](../CHANGELOG.md) | Plugin migration and historical releases |

The standalone engine has a separate, pinned documentation snapshot.
[Standalone documentation](https://github.com/InferMatrixLab/vllm-rlt/tree/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs)
