<h1 align="center">
  <img src="docs/assets/vllm-rlt-logo.png" alt="vLLM-RLT" width="640">
</h1>

<p align="center"><strong>Loop-level continuous batching for recurrent language models.</strong></p>

<p align="center">
  <a href="docs/getting-started.md">Getting Started</a> ·
  <a href="#supported-models">Supported Models</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

## How it works

vLLM-RLT is a vLLM plugin that schedules individual recurrent operations.
vLLM handles serving, model loading, and KV block allocation. RLT adds a
loop scheduler and a Model Runner V2 worker. For Inkling, the scheduler picks
ready Prelude, Core, and Coda work at each step. Compatible prompt chunks and
decode tokens can share a Core batch while keeping their own loop depth,
hidden state, and KV entries.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/inference/inkling-inference.svg#static">
    <img src="docs/assets/inference/inkling-inference.svg" alt="Inkling runs two prefill chunks and one decode step, first with per-pass KV and then with shared KV. The cache row shows separate writes for each Core pass in the first run and overwrites at the same token positions in the second." width="960">
  </picture>
</p>

*The two prompt chunks each run three Core passes. Chunk 0 writes the first
16 positions. Chunk 1 uses the existing prefix, writes the next 16 positions,
and samples `y₀` after Coda. Decode consumes `y₀`, reads the prompt cache and
writes one position at each stage it runs. The example uses two Core passes
for decode.*

**Per-pass KV** keeps a separate cache for each pass of each Core layer.
With **shared KV**, all passes of a Core layer use one cache and overwrite
the entries for the same token positions. Convolution state stays per-pass
in both layouts. The animation repeats the same example once with each layout.
[Inkling cache layouts](https://vllm.ai/blog/2026-11-20-inkling2-mini) ·
[Original Ouro animation](docs/assets/inference/ouro-inference.gif).

## Getting Started

The quickstart walks you through installing vLLM `v0.35.0rc0` and the RLT
plugin. You'll then start a server with a local Inkling-2 Mini checkpoint.
The guide shows how to send an OpenAI-compatible completion
request and set a custom decode loop count for VarLoop.

[Read the Getting Started guide](docs/getting-started.md).

## Supported Models

| Checkpoint | Platforms | Loop behavior |
| --- | --- | --- |
| Inkling-2 Mini (Fixed Loop) | [CUDA SM10x](docs/getting-started.md#fixed-loop) | Three loops for prefill and decode. |
| Inkling-2 Mini VarLoop | [CUDA SM10x](docs/getting-started.md#varloop) | Full-depth prefill with a per-request decode depth set by `rlt_target_loops`. |
| Ouro-1.4B | [CUDA](docs/accuracy.md#serve-ouro) | A learned gate selects the exit depth for each decode token. RLT backfills skipped KV depths. |

## Documentation

Once you've sent your first request, start with the serving guide and the
recipe for your checkpoint to choose a configuration. The runtime guides
outline how RLT schedules requests at different loop depths and executes them
on the GPU. Use the performance and troubleshooting guides when you need to
measure or diagnose a running service.

- [Serving and Configuration](docs/serving.md)
- [Model Recipes](docs/model-recipes.md)
- [Architecture](docs/architecture.md)
- [Scheduling Policy](docs/scheduling-policy.md)
- [Performance and Evaluation](docs/performance.md)
- [Troubleshooting](docs/troubleshooting.md)

[Full documentation index](docs/README.md) · [Release history](CHANGELOG.md)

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
