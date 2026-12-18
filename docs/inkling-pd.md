# Inkling-2 Mini VarLoop: single-host PD disaggregation in Plugin2

Native connector integration targets vLLM [6b013f5](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49).

## Motivation and scope

The standalone RLT runtime already has PD coordination and transfer contracts ([#111](https://github.com/InferMatrixLab/vllm-rlt/issues/111)). Plugin2 uses a loop-aware scheduler and the vLLM model-runner/allocator stack. [RFC #238 §3.6](https://github.com/InferMatrixLab/vllm-rlt/issues/238) requests independent prefill/decode workers for a full-depth Inkling-2 Mini VarLoop, including recurrent cache state. The new implementation retains Plugin2 model execution and adds an explicit full-prompt handoff, with a host-staged reference path and native NIXL integration.

### Supported surface

The scheduler admits same-host, same-checkpoint and equal TP1/TP2 producer and consumer instances; Mini VarLoop with 24 layers, hidden width 2304, Core 6–17, three complete passes, independent pass caches, synchronous eager execution and greedy sampling. RLT PD disables prefix caching, speculation, and the decode pipeline. The NIXL path additionally requires CUDA-resident buffers, BF16, enabled hybrid KV cache management, native pull mode and transferable device groups. The P/D endpoints and the trusted client share a private directory; NIXL additionally uses a same-UID local Unix socket. The checkpoint and TP layout must be compatible; this is not a multi-tenant or cross-host security/placement protocol.

Real device evidence covers tmpfs P(TP2)+D(TP2) on four RTX 3080s, and tmpfs/NIXL P(TP1)+D(TP1) on two H100s. The logical TP2 descriptor replay for NIXL was a CPU-side test, not a four-GPU transfer qualification.

## 1. Shared execution contract

For a prompt of length `L` and an output budget `M`:

1. The trusted client creates a one-use ticket, passes the prompt to P, and requests a single output token.
2. P runs all prompt chunks through Prelude → Core × 3 → Coda, and samples `T0` after the full prompt is computed. The backend publishes export information for the completed history, not intermediate Core visits.
3. If `M=1`, the client returns `T0`; no D READ is required. Otherwise the client requests `M−1` output tokens from D with `prompt + T0`.
4. D binds the imported cache to the first `L` logical positions. Its first model forward consumes the previously sampled `T0` at position `L` and samples `T1`. Normal full-depth decoding continues from there.
5. The client concatenates producer and consumer output and retires the staging ticket when the request terminates.

```mermaid
sequenceDiagram
    participant C as Trusted client
    participant P as RLT Prefill
    participant X as Transport backend
    participant D as RLT Decode
    C->>P: Prompt + one-use ticket + max_tokens=1
    Note over P: All chunks, Prelude, 3 Core passes, Coda
    P->>X: Publish completed prompt state / export metadata
    P-->>C: T0
    alt M = 1
        C->>C: Return T0, no D request
    else M > 1
        C->>D: Prompt + T0, same ticket, M-1
        D->>D: Validate and allocate destination pages
        alt tmpfs
            X->>D: Read rank-local Safetensors, scatter into GPU cache
        else NIXL
            D->>X: Native READ of registered P pages
            X-->>D: Successful receive completion
        end
        Note over D: Computed frontier = L
        D->>D: Consume T0 at position L, sample T1
        D-->>C: T1 ... T(M-1)
        C->>C: Concatenate outputs
    end
```

The drawing shows the logical data dependency; native NIXL READ is initiated by D, and P can retain the export lease after it returns `T0`. No in-progress recurrent hidden stack or RNG transfer is needed under this full-depth greedy contract. In particular, this is not splitting Prelude/Core/Coda into separate services and is not recurrent-core disaggregation (#218).

Source: [`InklingHandoffScheduler`](../vllm_rlt/core/pd.py), [`InklingPDScheduler._reserve_span`](../vllm_rlt/core/pd.py), [`InklingNixlScheduler.update_from_output`](../vllm_rlt/core/pd_nixl.py), [client](../examples/inkling_pd/bench.py).

## 2. Recurrent cache and hybrid physical layout

| Layer range | Visits per layer | Logical layer visits | Attention owners | Short Conv owners |
| --- | ---: | ---: | ---: | ---: |
| Prelude 0–5 | 1 | 6 | 6 | 6 |
| Core 6–17 | 3 | 36 | 36 | 36 |
| Coda 18–23 | 1 | 6 | 6 | 6 |
| Total per rank | | 48 | 48 | 48 |

The 96 logical names are per TP rank; they are not 96 copies of model weights. Core passes 1 and 2 have `.pass1` and `.pass2` cache-name suffixes; the first pass has no suffix. Attention and the packed Short Conv histories (K, V, attention and MLP streams) are persistent inputs to subsequent decode.

The observed H100 allocation has 12 hybrid cache groups, each with 8 logical owners, sharing the same set of 8 underlying device regions. The initial NIXL integration incorrectly treated repeated starting addresses as a collision; the corrected worker validates the views against the allocator's actual plan. It reconstructs the expected view geometry and checks storage, offsets, shape, stride, dtype, page/block size and allocation bounds. Native vLLM handles physical registration and descriptor construction.

```mermaid
flowchart LR
    subgraph L["Logical model state per rank"]
        A["48 attention cache owners"]
        B["48 Short Conv cache owners"]
    end
    G["12 hybrid groups<br/>8 owners per group"]
    V["Validate views against<br/>allocation plan"]
    R["8 shared physical<br/>device regions (observed H100)"]
    A --> G
    B --> G
    G --> V --> R
    R --> N["Native NIXL registration<br/>and block descriptors"]
```

Cache owner, physical device region, submitted descriptor pair and telemetry segment are different concepts. For one measured 36 MiB transfer, the recorded 144 source/destination descriptor pairs contain 48 coalescible boundaries, yielding 96 transfer segments. This is a request-specific observation, not a universal 1:1 relation.

Full-attention owners cover the full prompt; groups with a sliding-window reach retain positions from `max(0,L−reach)` up to the frontier. tmpfs gathers/scatters live logical rows through each side's local tables. NIXL aligns clipped group tails and transfers physical pages, including possible unused rows in the last page. The producer and consumer need not have identical physical page IDs. A 32-token H100 check verified 12 remapped page pairs and an unchanged 2,122,317,824-byte canary digest.

Source: [rank I/O](../vllm_rlt/worker/pd.py), [hybrid layout validation](../vllm_rlt/worker/pd.py), [page compatibility](../vllm_rlt/core/pd_nixl.py), [native worker registration](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L1701).

## 3. tmpfs/Safetensors transport

```mermaid
flowchart LR
    P["P GPU<br/>live rank-local rows"] --> G["Gather and D2H"]
    G --> S["CPU contiguous tensors<br/>Safetensors"]
    S --> F["Private tmpfs<br/>atomic publication"]
    F --> I["D read / deserialize<br/>H2D and scatter"]
    I --> D["D local GPU pages"]
```

Each rank exports its shard through its own block tables. The payload is published as a temporary `.partial` file followed by atomic replacement with a history-keyed, rank-specific Safetensors file. A separate `sample-` receipt binds the output history `prompt + T0`. The history hash is a token-history binding, **not a cryptographic checksum of every payload byte**.

D checks the ticket, producer receipt and required rank files before admission. It allocates external-token slots plus the pending input token. The worker loads the named tensors, checks their shapes and dtypes, copies the data to GPU and scatters into D's local pages. Export and import are synchronized before continuing the corresponding request lifecycle. TP ranks aggregate transfer errors using the CPU process group so a partial import cannot silently enter forward; the affected batch receives an error. The example client removes the staging directory in `finally`; an abrupt client process crash may require operator cleanup.

This is a real host-memory transport with serialization, not disk-based model loading and not an implementation of the native NIXL wire protocol.

Source: [tmpfs scheduler](../vllm_rlt/core/pd.py), [worker exchange](../vllm_rlt/worker/pd.py), [runner transfer hooks](../vllm_rlt/worker/model_runner.py).

## 4. Native NIXL transport

### Control plane

`InklingNixlScheduler` instantiates native `NixlPullConnector` through `KVConnectorFactory` and binds it to the existing cache manager. After P commits the first token, `request_finished_all_groups` returns the retained-export flag and native transfer parameters. P atomically publishes a receipt containing the layout fingerprint and native metadata (engine/request identity, remote group blocks, registration generation and expiry).

`ReceiptAuthority` binds the ticket, full token history and receipt to a digest, retaining the digest only while P owns the sending lease. A Linux abstract Unix socket authenticates same-UID peers and provides a one-time claim plus a live validation operation against the producer's current generation. D validates the receipt before admission and again before READ submission. This mechanism is deliberately same-host and assumes a trusted staging directory; it is not a distributed consensus or general authentication mechanism.

### Data plane and model-runner integration

D enters `WAITING_FOR_REMOTE_KVS`, checks that the native external-token frontier matches `L`, allocates its destination pages, validates group coverage and calls `update_state_after_alloc`. The connector chooses the matching remote rank and maps remote/local block IDs into physical descriptors. Native worker code issues READs, polls completion and returns connector results.

RLT's scheduler may dispatch multiple model forwards for one loop schedule. Native connector metadata must be consumed once, not per Core pass. The scheduler emits a dedicated zero-model-token control step containing connector metadata; MRv2 executes its `no_forward` connector path. Ordinary model steps use the no-op connector while the control path services pending transfers. This separates progress of an in-flight READ from the model's recurrent forward sequence without adding a second transport implementation.

```mermaid
stateDiagram-v2
    [*] --> WAITING_FOR_REMOTE_KVS: validated receipt
    WAITING_FOR_REMOTE_KVS --> Receiving: allocate + native READ
    Receiving --> RUNNING: successful finished_recving
    RUNNING --> Done: normal decode completion
    WAITING_FOR_REMOTE_KVS --> Done: reject / expire before READ
    Receiving --> Draining: cancel / timeout / invalid page
    Draining --> Done: confirmed completion, release
    Draining --> Fatal: drain deadline without quiescence
```

The state names `Receiving` and `Draining` in the drawing represent logical phases in the implementation, not additional vLLM `RequestStatus` enum members.

### Lifetime rules

- P may release its worker slot while the send lease still retains cache pages; final page retirement follows `finished_sending`.
- D may resume model execution only on successful `finished_recving`, without failed receive or invalid destination pages.
- A logically cancelled request with outstanding READ access keeps its destination pages pinned. If quiescence is not confirmed before the second deadline, the engine fails rather than reusing the pages unsafely.
- A receive that never submitted a READ must not dispatch obsolete cleanup metadata after producer registration changes. The final production correction retains valid cleanup parameters until consumption and avoids obsolete notifications.

These are the implemented contracts. Real READ-overlapping cancellation and a same-producer re-registration followed by a successor READ remain unqualified on GPU; the design is not a claim those cases passed.

Source: [native scheduler setup](../vllm_rlt/core/pd_nixl.py), [receipt handling](../vllm_rlt/core/pd_nixl.py), [receipt authority](../vllm_rlt/core/pd_receipt.py), [transfer admission](../vllm_rlt/core/pd_nixl.py), [control scheduling](../vllm_rlt/core/pd_nixl.py), [runner control step](../vllm_rlt/worker/model_runner.py), [completion](../vllm_rlt/core/pd_nixl.py).

## 5. Ownership comparison

| Runtime | Transport | Handoff / first token | Scope of this work |
| --- | --- | --- | --- |
| Historical standalone RLT | Its stage connector / NIXL WRITE | Transfers KV and final hidden; D samples | Existing architecture, not replaced |
| Plugin2 RLT tmpfs | Rank-local Safetensors / host memory | Full prompt boundary, P samples T0 | New scheduler and worker handoff |
| Plugin2 RLT NIXL | Native vLLM GPU pull | Same shared P-token contract | New hybrid view validation, scheduling and lifecycle integration |
| Native vLLM benchmark | OffloadingConnector (3080) or NixlConnector (H100) | Native service/proxy protocol; H100 visible first token from D | External reference, not changed by the plugin |

## Configuration and usage

See the [single-host serving example](../examples/inkling_pd/README.md) for dependencies, the two service commands and a ticketed request.
