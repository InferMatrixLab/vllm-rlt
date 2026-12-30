# Model Adaptation

An adapter maps a checkpoint's real forward stages to the existing loop
scheduler and MRv2 worker contracts. Inkling and Ouro illustrate different
layouts. Start by tracing the native model at the pinned vLLM version.
[Architecture](architecture.md) · [Compatibility](compatibility.md)

## 1. Identify the Loop Architecture

Identify which weights are shared, where Prelude and Coda begin and end,
and which state each pass consumes. Record configured depth, attention
types, pass-specific storage, convolution or other state, and the point
at which sampling is valid. Compare prompt chunks with sequential decode.

## 2. Define the Loop Layout

Define a function such as [`arloop_layout`](../vllm_rlt/models/arloop/layout.py)
in `vllm_rlt/models/<adapter>/layout.py`. It takes the full
`ModelConfig` and returns a [`LoopLayout`](../vllm_rlt/core/loop_types.py)
describing the checkpoint's depth, Prelude/Coda stages and supported loop
capabilities. Keep model-specific configuration reads in the adapter.
Import `ModelConfig` only under `TYPE_CHECKING` and keep the module free of
torch, Transformers and GPU layer imports.

## 3. Register the Adapter

Add the architecture to `LOOP_MODELS` in [`plugin.py`](../vllm_rlt/plugin.py)
with a tuple of the model import path and layout builder, for example
`("vllm_rlt.models.arloop.model:LoopARLoopForCausalLM", arloop_layout)`.
`register()` and `register_loop_layouts()` use this table to register the
model and its layout. Keep the import path as a string so loading layouts
does not import model layers.

The scheduler and worker call `LoopLayout.from_model_config()` using the
architecture selected by vLLM (`model_config.architecture`). Missing or
unregistered architectures raise `ValueError`. Models using existing loop
capabilities need no changes to the shared layout, scheduler or worker.

A layout can also set `seeded_latent`, if the starting state depends on the
request seed, and `runtime_check`, to refuse unqualified engine settings at
scheduler startup.

Reuse vLLM model loading, layers, and operators where they preserve the checkpoint
semantics. Add only the model-specific hooks the runner requires.

## 4. Implement Loop Forward

Dispatch the planned operation from the loop execution context and resume
the appropriate forward state. The adapter can choose a direct path first.
Cover non-sampling prompt completion, first token, and later decode.
[Inkling forward](../vllm_rlt/models/inkling2/model.py) ·
[Ouro forward](../vllm_rlt/models/ouro/model.py)

## 5. Define KV Cache Semantics

Specify which positions and layers each stage reads and writes, when a
prefix is reusable, and what cancellation or speculative rejection
invalidates. Reuse vLLM physical allocation and validate slot mapping against
model-specific attention state. [KV cache](kv-cache.md)

## 6. Manage Intermediate State

Carry the hidden state and auxiliary tensors needed by the next pass.
Identify ownership by request, token position, and variant. Test group
reordering, state movement, and cancellation before adding packed execution.
[Model runner](model-runner.md)

## 7. Implement Early Exit When Applicable

Integrate the gate and report the terminal depth to the scheduler. Make
stop and sample decisions consistent with the checkpoint. Define what
deeper passes can read for tokens that skipped those passes. Test fixed
depth as well as forced and learned exit.

## 8. Integrate CUDA Graph Execution

After eager correctness, define capture variants, safe padding, and the
inputs and metadata that must keep stable storage. Test replay,
unsupported-shape fallback, and state routing. Qualify features such as
speculation separately. [CUDA graphs](cuda-graphs.md)

## 9. Validate Numerical Correctness

Use the same checkpoint and inputs as the native reference. Compare
prefill and decode output tokens, sampled or reference logprobs,
committed depth, and cache semantics. Include chunk boundaries, a real
checkpoint, and tests for rejection or fallback where applicable.
[Testing](testing.md)

## 10. Benchmark and Document

Publish the run command, checkpoint revision, device, supported runtime
features, and validation scope in the model recipe. Measure comparable
work before reporting speedups. For variable depth or learned exit,
include task quality and the actual depth distribution.
[Model recipes](model-recipes.md) · [Performance](performance.md)
