# Compatibility

The pinned vLLM version and runtime checks define which configurations
vLLM-RLT supports. The evidence column lists the checks run for each setup.

## Software and Hardware

| Layer | Requirement or evidence |
| --- | --- |
| vLLM | Exactly `0.35.0rc0` in the [package metadata](../pyproject.toml). The source tag is `v0.35.0rc0`. |
| Python | Python 3.11 through 3.14 in package metadata. CI and the published installation example use 3.12. |
| PyTorch | Use the build compatible with the vLLM tag. Its CUDA requirements pin PyTorch 2.14.0, and CPU CI uses the 2.14.0 CPU wheel. [Pinned CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.35.0rc0/requirements/cuda.txt) |
| CUDA | A CUDA-enabled vLLM build and a compatible driver are required for serving. Building from source also needs a CUDA toolkit and compiler. The single-GPU B300 checks used CUDA 13-compatible PyTorch. [Pinned vLLM build instructions](https://github.com/vllm-project/vllm/blob/v0.35.0rc0/docs/getting_started/installation/gpu.cuda.inc.md) |
| Platform | The RLT runner targets the NVIDIA GPU worker and model adapters. CPU CI validates contracts and algorithms on pinned `vllm==0.35.0rc0`. The checkpoint recipes record Inkling on B300, Ouro on H20e, and Dory single-GPU eager parity; Looped Qwen3.8-27B has live A100 80GB `FULL_DECODE_ONLY` parity and mixed-depth smoke verification on pinned `vllm==0.35.0rc0` (`128/128` serial + `64/64` post-turnover exact match), and partial 3-wave serving qualification on vLLM dev (`0.35.0rc1.dev316`); ARLoop (0.6B / 1.2B) is validated on NVIDIA H100 80GB on pinned `vllm==0.35.0rc0`. |
| Parallelism | The loop worker requires PP=1 globally and DP=1 for all models except GLM-5.4 CUDA (`DP > 1` stage lockstep with `TP=1`, internal LB; see feature gates below). TP is subject to the model backend and the feature restrictions below. |

## Model and Feature Matrix

| Capability | Inkling Fixed | Inkling VarLoop | Ouro-1.4B | Nemotron-Labs-Dory1.0-4B | Looped Qwen3.8-27B (v3.1) | ARLoop (0.6B / 1.2B) | Looped Qwen4-35B-A3B | Nanbeige4.2-3B | Huginn-0125 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Text generation | Three configured passes | Three by default | Four by default for the released checkpoint | Two by default (`n_recurrent_loops`) | Three by default (`num_passes`) | Three by default (`loop_count`) | Three by default (`num_passes`) | Two configured passes | 32 passes by default |
| Per-request decode depth | Configured depth only | At most the checkpoint depth | At most the checkpoint depth | Configured depth only | At most the checkpoint depth | Configured depth only | Configured depth only | Configured depth only | At most the checkpoint depth |
| Learned per-token early exit | No | No | Yes, for decode | No | No | No | No | No | No |
| Cross-depth Core and mixed prefill/decode | Eligible on the per-pass path | Eligible on the per-pass path | Outside the Inkling packed path | Outside the Inkling packed path | Outside the Inkling packed path (same-depth Core & unified Coda enabled) | Outside the Inkling packed path | Outside the Inkling packed path | Outside the Inkling packed path | Outside the Inkling packed path |
| RLT loop CUDA Graphs | Inkling adapter supports capture | Inkling adapter supports capture | FULL decode and eligible PIECEWISE prefill | Not qualified (no loop capture hooks; runs eager) | Per-op `FULL_DECODE_ONLY` capture (`num_passes + 2` graphs/size; `5` at default `T=3`) | FULL-decode loop CUDA Graphs (`LoopARLoopModelState`) | Not qualified (runs eager) | FULL decode and eligible PIECEWISE prefill (`LoopGraphCapture`) | Per-op `FULL_DECODE_ONLY` capture (34 graphs/size); prefill runs eager |
| RLT single-candidate and block self-speculation | Eligible Inkling path | Eligible Inkling path | Block mode with more than one candidate | Not qualified (rejected by scheduler validation) | Not qualified (rejected by scheduler validation) | Not qualified (no Coda path; rejected by scheduler validation) | Not qualified (rejected by scheduler validation) | Not qualified (no Coda path; rejected by scheduler validation) | Not qualified (rejected by startup validation) |

Fixed Inkling and VarLoop both have real-checkpoint smoke evidence on B300
with the pinned vLLM build. Graph, batching, and speculation entries describe
code paths. A model smoke check does not qualify every feature combination.
See [model recipes](model-recipes.md) and [performance](performance.md).

## Feature Gates

- Packed mixed prefill/Core execution requires Inkling loop metadata with
  per-pass cache, TP=1 and both prefill and decode context parallel sizes
  equal to one. LoRA, KV transfer, upstream speculation, microbatching,
  routed-expert output, and the internal decode pipeline disable the path.
  Single-candidate self-speculation disables it too.
- The RLT scheduler rejects `--return-sampling-mask` across both ordinary and
  speculative paths.
- RLT block verification requires a single GPU with
  TP/DP/PP and both context parallel sizes equal to one, and a supported checkpoint with
  per-pass KV. KV transfer, LoRA, upstream speculation, and custom logits
  processors (configured or installed via `vllm.logits_processors` entry
  points) are excluded by the scheduler's checks.
- Shared KV is a checkpoint layout choice. Packed mixed batches and block
  verification require per-pass KV.
- The worker rejects PP above one globally and rejects DP above one for all
  models except GLM-5.4 CUDA (`GlmLoopForCausalLM` /
  `GlmLoopForConditionalGeneration`, which supports `DP > 1` stage lockstep
  when `TP=1`, `PP=1`, internal LB, and no FT/Elastic EP/DBO/ubatching/PCP/DCP). Ascend
  NPU and all other models require `DP=1` even when upstream vLLM accepts the
  flags.
- `DoryForCausalLM` (`Nemotron-Labs-Dory1.0-4B`) runs at fixed configured
  depth (`variable_depth=False`, `early_exit=False`), inherits native
  `DoryAttention` `per_loop` (default) or `last_loop` KV semantics, and is
  restricted to `TP=1` by the upstream vLLM Dory model. It does not define
  loop CUDA Graph capture hooks (`enforce_eager=False` only runs startup
  compilation/warmup and still executes loop operations eagerly), and
  asynchronous chunked prefill requires the `LoopModelRunner` lookahead
  position-pool allocation fix.
- `RavenForCausalLM` (`Huginn-0125`) runs 32 passes by default, and a request
  can lower its decode depth with `rlt_target_loops`. It has no learned early
  exit, keeps one KV history per Core pass, and takes its starting latent from
  the request `seed` and token position. It is refused at startup, naming each
  option, unless the server uses RLT's scheduler and worker with
  `--no-enable-prefix-caching`, `--max-model-len` at most 4096, BF16 weights
  (FP32 also passes this check, for CPU tests only), no quantization, and
  TP=PP=DP=1 with no LoRA, speculative decoding or KV transfer. The attention
  backend is vLLM's choice; the full checkpoint was run only with FlashAttention.
- Cross-depth CODA batching is decoupled from the Inkling prefill pipeline and
  is controlled by `LoopRuntimeConfig.unified_coda` (default `True`) for any
  model with a CODA stage (`layout.has_coda`), including Inkling (even when
  the prefill pipeline is disabled) and Looped Qwen3.8-27B.
- `LoopedQwen3_5ForCausalLM` (`Looped Qwen3.8-27B (v3.1)`) supports
  request-level `rlt_target_loops` (`variable_depth=True`, `early_exit=False`),
  coalesces mixed-depth decode cohorts into a single `CODA` pass under
  `LoopRuntimeConfig.unified_coda`, batches same-depth `CORE` spans across
  mixed `last_core` flags, and captures per-op `FULL_DECODE_ONLY` loop CUDA
  Graphs on single-GPU (`TP=PP=DP=PCP=DCP=1`, `use_ubatching=False`)
  deployments. `PIECEWISE` capture falls back to eager. Prefix caching
  (`--no-enable-prefix-caching` required) is rejected in
  `_validate_runtime_config()`: although #270 wired per-step CoW/zeroing hooks,
  vLLM's `MambaManager.cache_blocks_on_free()` (with default
  `prefix_cache_retention_interval=0`) still publishes shallow-decode GDN
  blocks on request free that can pair with a later full-depth attention block
  to contaminate a second full-depth continuation. `use_replayssm`, runtime
  LoRA, speculative decoding / Eagle3, MoE (`qwen3_5_moe`) checkpoints, live
  multi-pass weight reload, packed mixed prefill/Core, and RLT
  self-speculation are also rejected. Under extreme KV memory pressure, active
  reduced-depth requests (`rlt_target_loops < num_passes`) are not preemptible
  for full-depth replay.

- `ARLoopForCausalLM` (`ARLoop-0.6B`, `ARLoop-1.2B`/`1.3B`) runs at fixed
  configured depth (`loop_count`, `has_prelude=False`, `has_coda=False`,
  `variable_depth=False`, `early_exit=False`) with per-pass attention KV caches,
  FULL-decode loop CUDA Graphs, and async terminal-core sampling + decode
  lookahead. No `--trust-remote-code` is required.
- `LoopedQwen4ExpForCausalLM` (`Looped Qwen4-35B-A3B`) runs at fixed
  configured depth (`variable_depth=False`, `early_exit=False`) with `TP=1` and
  `PP=1` enforced by the model and `DP=1` by `LoopWorker`. Multimodal image
  inputs, prefix caching parity, and RLT loop CUDA Graphs are not yet
  qualified for this adapter.
- `LoopNanbeigeForCausalLM` (Nanbeige4.2-3B) runs a fixed two-pass budget
  with independent per-pass KV caches and no Prelude or Coda, so request-level
  depth overrides and RLT self-speculation do not apply. It uses the shared
  async scheduler and default `LoopGraphCapture` for FULL decode and PIECEWISE
  prefill capture. The latest paired RTX 5090 run recorded 61/70 RFC #236
  checks with the scoped adapter. [Nanbeige recipe](recipes/nanbeige-4.2-3b.md)

The complete request validation rules are in [Serving](serving.md).
[Runtime configuration](../vllm_rlt/config.py) ·
[Scheduler checks](../vllm_rlt/core/scheduler.py) ·
[Worker checks](../vllm_rlt/worker/gpu_worker.py)
