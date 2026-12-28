# Troubleshooting

Start by reproducing the issue on one GPU with a documented checkpoint and
the easiest execution mode that shows the problem. Keep the startup log
and the exact request. [Compatibility](compatibility.md)

## Installation and CUDA Builds

Check that the activated environment supplies both the CLI and the pinned
vLLM package. A CUDA driver can run compatible binaries. A source build
also needs the toolkit and host compiler. Native vLLM kernels and the
optional RLT activation are separate build products.

```bash
command -v python
command -v vllm-rlt
python -c 'from importlib.metadata import version; print(version("vllm"))'
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvcc --version
nvidia-smi
```

If a native module fails to import, check which environment supplied it and
match its PyTorch/CUDA build. For the optional activation, follow
[Kernel Build and Selection](kernels.md).

## Plugin Registration and Model Loading

Run the [entry-point and CLI checks](getting-started.md#3-install-vllm-rlt).
When invoking upstream `vllm serve`, set `VLLM_PLUGINS=rlt` and select both
RLT classes. The worker's “model without the loop plugin adapter” error
indicates that it loaded an architecture not registered for loop execution.
Verify the checkpoint config and model architecture against
[Model Recipes](model-recipes.md).

Wait for the local `/health` endpoint before sending requests. Verify the
name announced by `/v1/models` if a request reports an unknown model.
Use the checkpoint directory containing its config, tokenizer, and weights,
and pass `--language-model-only` for the text-serving Inkling recipe.
Pin or record the model revision when diagnosing an output change.

## GPU Memory and KV Capacity

Check weight loading, KV capacity, and graph capture separately in the
startup log. Compare with eager to isolate capture memory. For a small
reproducer, reduce `--max-model-len`, `--max-num-seqs`, or
`--max-num-batched-tokens` within limits that still fit the request. Record
effective cache capacity and the full command when reporting KV pressure.
The worker requires PP=1 globally and DP=1 for all models except GLM-5.4 CUDA.
[KV lifecycle](kv-cache.md) · [Feature gates](compatibility.md#feature-gates)

## CUDA Graphs and Tracing

With graphs disabled, check that eager execution produces the expected
output. Re-enable a small bucket set and inspect capture messages. An
unsupported shape can fall back to eager. Compare steady-state decode
separately from initialization and warmup.

Add `--rlt-trace-steps` for a small reproducer. Match the request ID across
`rlt step`, Ouro `rlt commit`, and speculation verdict messages where
applicable. Internal span depth is zero-based. Ouro's committed depth is
a pass count. Share a sanitized excerpt, the server version, checkpoint
revision, GPU, and the request body. Disable tracing for timed benchmarks.
[Graph behavior](cuda-graphs.md) · [Profiling](profiling.md)
