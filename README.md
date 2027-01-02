<h1 align="center">
  <img src="docs/assets/vllm-rlt-logo.png" alt="vLLM-RLT" width="640">
</h1>

<p align="center"><strong>Loop-level continuous batching for recurrent language models.</strong></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563eb?style=flat-square" alt="Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776ab?style=flat-square" alt="Python 3.11–3.14"></a>
</p>

<p align="center">
  <a href="#getting-started">Getting Started</a> ·
  <a href="#supported-models">Supported Models</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#join-the-community">Community</a>
</p>

## About

vLLM-RLT is a vLLM plugin for serving language models that repeat a block of
layers within a token forward. Requests can be ready at different depths,
finish after different numbers of passes, or be processing different chunks
of a prompt. Scheduling at loop granularity gives the GPU more
compatible work to batch across those requests.

### How RLT Works

Continuous Depth Batching (CDB) lets requests at different loop depths share
a batch. RLT dispatches one ready operation at a time. When the Core layout
is compatible, one dispatch can advance several requests through a shared
layer block. Each request retains its own depth, intermediate state, and
KV entries.

<p align="center">
  <a href="docs/assets/continuous-depth-batching.svg">
    <img src="docs/assets/continuous-depth-batching.svg" alt="Token-level and RLT operation-level scheduling. The green outline groups two C1 spans with one C0 span for a mixed-depth Core batch." width="960">
  </a>
</p>

The green outline marks one eligible Core batch, with R1 and R2 at C1
and R3 at C0. P is Prelude, C0–C2 are Core passes indexed from zero, and O
is Coda. The illustration shows relative request progress.
[Scheduling policy](docs/scheduling-policy.md)

### Architecture

vLLM's EngineCore coordinates the RLT scheduler and the GPU executor.
The scheduler plans loop operations and commits results, using vLLM for
physical KV allocation. On the GPU, RLT's worker, runner, and model
adapters execute the planned spans.

<p align="center">
  <a href="docs/assets/rlt-architecture.svg">
    <img src="docs/assets/rlt-architecture.svg" alt="The vLLM-RLT plugin within vLLM. Blue shows RLT components, and gray shows the vLLM entry points and runtime infrastructure." width="960">
  </a>
</p>

[Full runtime architecture](docs/architecture.md#runtime-architecture)

## Key Features

- **[Native vLLM Integration](docs/architecture.md#vllm-plugin-integration)** reuses
  vLLM serving, execution infrastructure, model loading, operators, and KV allocation.
- **[Loop-Level Continuous Batching](docs/scheduling-policy.md#loop-level-continuous-batching)**
  admits ready spans between loop operations, so requests can advance independently.
- **[Operation-Aware Scheduling](docs/scheduling-policy.md#operation-selection)**
  selects among Prelude, Core, and Coda using readiness, batch capacity, and dispatch age.
- **[Mixed-Depth Batching](docs/model-runner.md#mixed-depth-batching)** combines
  compatible Core rows across depths, including eligible prefill and decode work.
- **[Adaptive Computation](docs/model-recipes.md#adaptive-computation)** supports
  fixed depth, a request-level decode depth, and learned per-token exit.
- **[Optimized GPU Execution](docs/model-runner.md#gpu-execution-paths)** covers
  asynchronous execution, loop CUDA Graphs, packed Core, and Inkling self-speculation.

## Supported Models

| Checkpoint | Platforms | Loop behavior |
| --- | --- | --- |
| Inkling-2 Mini (Fixed Loop) | [CUDA SM10x](docs/model-recipes.md#inkling-2-mini-fixed-loop) | Three loops for prefill and decode. |
| Inkling-2 Mini VarLoop | [CUDA SM10x](docs/model-recipes.md#inkling-2-mini-varloop) | Full-depth prefill and request-level decode depth. |
| Ouro-1.4B | [CUDA](docs/model-recipes.md#ouro-14b) | Learned per-token exit with KV backfill. |
| Nemotron-Labs-Dory1.0-4B | [CUDA](docs/model-recipes.md#nemotron-labs-dory10-4b) | Fixed configured depth (`per_loop` or `last_loop` KV); eager loop execution. |
| Looped Qwen3.8-27B (v3.1) | [CUDA](docs/model-recipes.md#looped-qwen38-27b-v31) | Full-depth prefill and request-level decode depth (`1..T`, default `T=3`) with per-op `FULL_DECODE_ONLY` CUDA Graphs. |
| ARLoop (0.6B / 1.2B) | [CUDA](docs/model-recipes.md#arloop-06b--12b) | Fixed configured depth (`loop_count`, 3 by default) with AttnRes routing and FULL-decode loop CUDA Graphs. |
| Looped Qwen4-35B-A3B | [CUDA](docs/model-recipes.md#looped-qwen4-35b-a3b) | Fixed configured depth with per-pass Core layers and adapter weights. |
| GLM-5.4 | [CUDA 4×H20-3e W4A8 / 8×H20-3e official FP8](docs/recipes/glm54-cuda.md) | Fixed two-cycle sparse-MLA MoE (`26` Prelude + `28×2` Core + `24` Coda); verified on `8×` FP8 (`DP8+EP8` `fp8_ds_mla` KV; `TP8+EP8` BF16 or `fp8_ds_mla` KV) and `4×` W4A8 (`TP4+EP4` / `DP4+EP4`, auto KV) stage CUDA Graphs. |
| SenseNova-Loop-9B | [CUDA](docs/recipes/sensenova-loop-9b.md) | BF16 text, image and video with two fixed Core visits and continuous depth batching. |
| Nanbeige4.2-3B | [CUDA](docs/model-recipes.md#nanbeige42-3b) | Two fixed passes with per-pass KV on a Llama layout. |
| Huginn-0125 | [CUDA](docs/model-recipes.md#huginn-0125) | Up to 32 recurrence passes, chosen per request, with one KV history per pass; async scheduling and FULL decode CUDA Graphs. |

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/inference/inkling-inference.svg#static">
    <img src="docs/assets/inference/inkling-inference.svg" alt="Inkling serves two prompt chunks and a decode step, first with per-pass KV and then with shared KV." width="960">
  </picture>
</p>

The animation follows two prompt chunks and one decode step in Inkling.
[Model-specific execution notes](docs/model-recipes.md#inkling-loop-execution)

## Performance

Compare native vLLM full-depth execution with RLT at the same depth to
measure plugin overhead. Compare both with RLT at variable decode depth
to study how computation budgets affect latency, throughput, and quality.
The [performance guide](docs/performance.md) defines the comparison and
the [benchmark guide](benchmarks/README.md) provides the reproduction commands.

## Getting Started

The quickstart installs vLLM `v0.35.0rc0` and the RLT plugin. It shows
how to download and serve an Inkling-2 Mini checkpoint and then send an
OpenAI-compatible completion request. The VarLoop example also shows
how to set the decode loop count for an individual request.

[Read the Getting Started guide](docs/getting-started.md).

## Documentation

Once you've sent your first request, start with the serving guide and the
recipe for your checkpoint. The runtime guides explain how the scheduler,
GPU worker, and model adapter share responsibility for that request.
The evaluation guides help measure and diagnose the running service.

- [Serving and Configuration](docs/serving.md)
- [Model Recipes](docs/model-recipes.md) and [Compatibility](docs/compatibility.md)
- [Architecture](docs/architecture.md), [Scheduling Policy](docs/scheduling-policy.md), and [Model Runner](docs/model-runner.md)
- [KV Cache](docs/kv-cache.md), [CUDA Graphs](docs/cuda-graphs.md), and [Speculative Decoding](docs/speculative-decoding.md)
- [Performance and Evaluation](docs/performance.md), [Profiling](docs/profiling.md), and [Troubleshooting](docs/troubleshooting.md)

[Full documentation index](docs/README.md) · [Examples](examples/README.md) ·
[Release history](CHANGELOG.md)

## Roadmap

The next priorities are adding adapters for more recurrent architectures,
qualifying additional GPU and parallel configurations, and publishing
reproducible performance and quality comparisons. Follow the
[model and feature roadmap](https://github.com/InferMatrixLab/vllm-rlt/issues/69)
for proposals and ongoing work.

## Contributing

We welcome systems, model, evaluation and documentation contributions.
Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
**[Developer Must-Read](docs/developer-guide.md)** before implementation.
Include reproducible configurations, correctness evidence and the scope of
any measurements. For larger changes, start with a design issue.

## Join the Community

Ask questions, report reproducible problems or discuss designs in
[GitHub issues](https://github.com/InferMatrixLab/vllm-rlt/issues).
You can also join the existing vllm-rlt developer group through WeChat:

<p align="center">
  <a href="./docs/assets/wechat-community-qr.jpg">
    <img src="./docs/assets/wechat-community-qr.jpg" alt="vllm-rlt WeChat developer group QR code" width="240">
  </a>
</p>

## Acknowledgments

vLLM-RLT is built on [vLLM](https://github.com/vllm-project/vllm).
See [NOTICE](NOTICE) for upstream attributions.

## License

[Apache License 2.0](LICENSE). Model checkpoints retain their own licenses and
usage conditions.
