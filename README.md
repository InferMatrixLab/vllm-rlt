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

The scheduler dispatches one ready operation at a time. A model can have
Prelude layers before its recurrent Core and Coda layers after it. Each
request keeps its own span progress, loop depth, and cache entries. With a
compatible layout, the runner can execute Core rows from different depths
together and route the results back to their respective requests.

```mermaid
flowchart LR
    A["Request A · C at depth 1"]
    B["Request B · C at depth 2"]
    C["Request C · P ready"]
    CORE["One compatible Core batch"]
    A2["A · next C"]
    B2["B · O ready"]
    PRE["Eligible Prelude batch"]
    A --> CORE
    B --> CORE
    CORE --> A2
    CORE --> B2
    C --> PRE
    classDef extension fill:#e5efff,stroke:#4263aa,color:#172f63
    class CORE,PRE extension
```

This diagram illustrates batch formation. P is Prelude, C is Core, and O
is Coda. Readiness, resource limits, and policy determine dispatch order.
[Scheduling policy](docs/scheduling-policy.md)

### Architecture

vLLM handles client requests, the engine and worker lifecycle, checkpoint
loading, and physical KV block allocation. RLT supplies the loop scheduler,
a Model Runner V2 extension, and recurrent-model adapters.

```mermaid
flowchart LR
    API["vLLM serving API"] --> ENGINE["vLLM EngineCore"]
    ENGINE <--> SCHED["RLT loop scheduler"]
    SCHED <--> KV["vLLM KV block manager"]
    ENGINE --> WORKER["vLLM GPU worker lifecycle"]
    WORKER --> RUNNER["RLT model runner"]
    RUNNER --> MODEL["RLT model adapters"]
    MODEL --> OPS["vLLM layers and operators"]
    classDef reused fill:#eef0f3,stroke:#66768b,color:#25344a
    classDef extension fill:#e5efff,stroke:#4263aa,color:#172f63
    class API,ENGINE,KV,WORKER,OPS reused
    class SCHED,RUNNER,MODEL extension
```

Blue marks RLT extensions and gray marks vLLM infrastructure.
[Architecture guide](docs/architecture.md)

## Key Features

- **Native vLLM integration** reuses vLLM serving, execution infrastructure,
  model loading, operators, and KV allocation.
- **Loop-level continuous batching** schedules pieces of token forwards as
  soon as their dependencies are ready.
- **Operation-aware scheduling** selects among Prelude, Core, and Coda
  using ready work, batch capacity, and dispatch age.
- **Mixed-depth batching** combines compatible Core rows across depths,
  including eligible prompt and decode work.
- **Adaptive computation** supports fixed depth, a request-level decode
  depth, and learned per-token exit where the model provides a gate.
- **Optimized GPU execution** includes asynchronous scheduling, loop-aware
  CUDA Graphs, packed Core execution, and Inkling self-speculation.
  [Feature compatibility](docs/compatibility.md)

## Supported Models

| Checkpoint | Platforms | Loop behavior |
| --- | --- | --- |
| Inkling-2 Mini (Fixed Loop) | [CUDA SM10x](docs/model-recipes.md#inkling-2-mini-fixed-loop) | Three loops for prefill and decode. |
| Inkling-2 Mini VarLoop | [CUDA SM10x](docs/model-recipes.md#inkling-2-mini-varloop) | Full-depth prefill and request-level decode depth. |
| Ouro-1.4B | [CUDA](docs/model-recipes.md#ouro-14b) | Learned per-token exit with KV backfill. |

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
