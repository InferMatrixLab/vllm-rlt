# Architecture

vLLM-RLT serves recurrent language models on the vLLM engine. Its unit of
scheduling is an operation on a token span. Requests keep their own progress
through the loop while the scheduler batches whichever compatible work is
ready.

## Design Philosophy

Recurrent models can reuse the same weights across passes. Executing a whole
token forward as one indivisible unit hides those opportunities from the
scheduler. A loop operation gives the scheduler an admission and batching
point at each stage. The adapter defines the model's boundaries and the
runner chooses how to execute the selected work on the GPU.

## vLLM Plugin Integration

The package registers `rlt` under `vllm.general_plugins`. The plugin
registers model adapters under vLLM's architecture names and installs an
idempotent compatibility hook for the upstream request class. A
`LoopRequest` carries validated loop options alongside the upstream
request fields. The plugin CLI selects the scheduler and worker while
using the vLLM serve parser and frontend.
[Package metadata](../pyproject.toml) · [Plugin entry point](../vllm_rlt/plugin.py) ·
[Request compatibility hook](../vllm_rlt/compat/request_patch.py)

For [offline depth traces](serving.md#offline-exit-depths-for-training),
the [output hook](../vllm_rlt/compat/output_patch.py) binds the Python
client's decoder when the plugin loads. The decoder accepts both native
rows and rows with a final depth trace. Only traced final outputs get a
`LoopCompletionOutput`. The frontend attaches the trace to its child
before vLLM groups completions by index. KV connector metadata stays
on the request.

## Runtime Architecture

[![Runtime architecture with EngineCore, loop scheduling, GPU execution, and KV ownership.](./assets/rlt-runtime-architecture.svg)](./assets/rlt-runtime-architecture.svg)

Blue denotes RLT extensions and gray denotes reused vLLM components.
The scheduler builds a `LoopSchedulerOutput` with the operation, ordered
spans, and worker request and block updates. EngineCore sends the plan
through the executor and gives the worker result back to the scheduler
to commit. The runner can break one plan into multiple physical execution
groups.
[Scheduler–worker interface](#schedulerworker-interface)

The scheduler's KV manager allocates blocks and tracks prefix references.
The worker uses block IDs from the plan to update its block table and
construct slot mappings. Model execution reads and writes K/V in device
buffers through those mappings. [KV cache](kv-cache.md)

## Component Responsibilities

| Component | Responsibility |
| --- | --- |
| vLLM frontend and EngineCore | Request inputs, engine loop, executor coordination, streaming, and client results |
| RLT loop scheduler | Admission, readiness, operation choice, KV reservations, logical commits, and cancellation |
| vLLM KV manager | Physical block allocation, block groups, prefix reuse, and block reference counting |
| RLT worker and model runner | Translate spans to MRv2 inputs, select execution groups, route intermediate state, and collect outputs |
| Model adapters | Model-specific forward stages, state, attention metadata, and depth or exit behavior |

## Loop Execution Abstraction

`LoopLayout` describes the configured pass count and whether the model has
Prelude, Coda, variable depth, or an exit gate. Inkling has Prelude, repeated
Core, and Coda. Ouro routes through Core and samples from the final or exited
Core state. A `LoopSpan` identifies the request, contiguous token positions,
depth, and whether the operation is prefill, terminal, or sampling work.
Depth in internal spans starts at zero.

## Request Lifecycle

```mermaid
sequenceDiagram
    participant E as vLLM EngineCore
    participant S as Loop scheduler
    participant K as vLLM KV manager
    participant W as Loop worker
    E->>S: Add tokenized request
    loop While span operations are ready
        E->>S: Schedule
        opt New entry span
            S->>K: Reserve slots and attach any cached prefix
        end
        S-->>E: Stage, ordered spans and request/block deltas
        E->>W: Execute scheduled work
        W-->>E: Completion with optional tokens and exits
        E->>S: Apply completion to submitted spans
        opt Committed tokens or terminal status
            S-->>E: Return committed output for this step
        end
    end
    S->>K: Release blocks after required receipts
```

A prefill chunk updates the prompt prefix on completion of its terminal
operation. Non-final chunks normally do not sample. The final prompt span
can produce the first output token. EngineCore can stream committed tokens
as each sampling step returns them. Decode creates additional work until
the request reaches its stop or length condition. The scheduler records the
exact submitted work so a delayed result can be applied to the correct
request and span.

## Scheduler–Worker Interface

`LoopSchedulerOutput` extends the vLLM output with one operation, ordered
spans, and discarded state identifiers. The upstream fields still carry
new and cached requests, block changes, scheduled token counts, and
finished IDs. The runner may split a plan into execution groups. Completion
uses the upstream result fields and RLT exit or draft information where
needed. The scheduler installs output tokens and advances the committed
prefix after validation of the receipt.
[Output types](../vllm_rlt/core/output.py) · [GPU execution](model-runner.md)

## Synchronous and Asynchronous Execution

The synchronous scheduler waits for operation completion to advance the span.
The asynchronous scheduler can expose a deterministic successor after
submission and resolve a sampling placeholder later. Model-dependent exits
and token commits still require a result. An eligible ordinary Inkling decode
can feed the next Prelude with the previous Coda's device sample. Cancellation
holds resources needed by submitted work until their receipts arrive.
[Scheduling policy](scheduling-policy.md#asynchronous-progress)

## Source Code Organization

| Code | Responsibility |
| --- | --- |
| [Loop types and progress](../vllm_rlt/core/loop_types.py), [state](../vllm_rlt/core/state.py) | Operation, span, layout, request progress, and submission records |
| [Scheduler](../vllm_rlt/core/scheduler.py), [async scheduler](../vllm_rlt/core/async_scheduler.py) | Dispatch and completion lifecycle |
| [Ready views](../vllm_rlt/core/ready_queue.py), [batch builder](../vllm_rlt/core/batch_builder.py), [policy](../vllm_rlt/core/scheduling_policy.py) | Candidate ordering, formation, and validation |
| [KV reservation](../vllm_rlt/core/kv_reservation.py) | Entry allocations and rollback |
| [Worker](../vllm_rlt/worker/gpu_worker.py), [runner](../vllm_rlt/worker/model_runner.py), [input builder](../vllm_rlt/worker/input_batch.py) | vLLM worker integration and physical execution |
| [Inkling adapter](../vllm_rlt/models/inkling2), [Ouro adapter](../vllm_rlt/models/ouro/model.py) | Recurrent forward, state and metadata, sampling boundaries |

Continue with [KV Cache](kv-cache.md), [CUDA Graphs](cuda-graphs.md), and
[Speculative Decoding](speculative-decoding.md) for individual mechanisms.
