# Model Recipes

Use these commands as reproducible starting configurations. Unless specified
otherwise, the recipes use the pinned vLLM environment, one NVIDIA GPU,
and text input. Tune capacity and execution mode for the actual workload
after checking output at the chosen loop depth.
[Setup](getting-started.md) · [Compatibility](compatibility.md)

| Model | Checkpoint | Startup scope | Decode policy |
| --- | --- | --- | --- |
| Inkling-2 Mini Fixed Loop | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVIDIA CUDA, smoke-tested on B300 | Three passes |
| Inkling-2 Mini VarLoop | [thinkingmachines/TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | NVIDIA CUDA, smoke-tested on B300 | Three by default, configurable per request |
| Ouro-1.4B | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | NVIDIA H20e, BF16 | Four by default, request budget or learned exit |
| Ouro-1.4B-Thinking | [ByteDance/Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking) | NVIDIA H20e, BF16 | Four by default, request budget or learned exit |
| Ouro-2.6B | [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) | NVIDIA H20e, BF16 | Four by default, request budget or learned exit |
| Ouro-2.6B-Thinking | [ByteDance/Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) | NVIDIA H20e, BF16 | Four by default, request budget or learned exit |
| Ouro (Ascend NPU) | ByteDance/Ouro-{1.4B,2.6B}{,-Thinking} | Ascend 910B3 (A2), FULL ACLGraph + async scheduling | Four by default, fixed budget or learned exit on decode ([Ascend recipe](recipes/ouro-ascend.md)) |
| Nemotron-Labs-Dory1.0-4B | [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | NVIDIA CUDA, single-GPU eager correctness scope | Two by default, fixed configured depth |
| ARLoop (0.6B / 1.2B) | [OSU-NLP-Group/ARLoop](https://github.com/OSU-NLP-Group/ARLoop) | NVIDIA CUDA (H100), eager + FULL-decode loop CUDA Graphs | Three by default (`loop_count`), fixed configured depth |
| [ARLoop (Ascend NPU)](recipes/arloop-ascend.md) | osunlp/ARLoop-0.6B and osunlp/ARLoop-1.2B | Ascend 950DT (A5), single-device BF16 eager and ACLGraph decode with async scheduling | Three fixed passes with independent per-pass KV |
| Huginn-0125 | [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | NVIDIA CUDA, single-GPU; correctness on L4, throughput on L40S | 32 passes; fewer per request for decode |
| Looped Qwen3.8-27B (v3.1) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | NVIDIA CUDA, single-GPU A100 smoke-verified on pinned `0.35.0rc0` + partial 3-wave qualification | Three by default (`1..T`, `T <= 8`) |
| Looped Qwen4-35B-A3B | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) + [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | NVIDIA CUDA, single-GPU eager | Three by default, fixed configured depth |
| GLM-5.4 | [zai-org/GLM-5.4-FP8](https://huggingface.co/zai-org/GLM-5.4-FP8) / [canada-quant/GLM-5.4-Hopper-W4A8](https://huggingface.co/canada-quant/GLM-5.4-Hopper-W4A8) | NVIDIA CUDA (`8×H20-3e` FP8 `DP8+EP8` `fp8_ds_mla` & `TP8+EP8` BF16/`fp8_ds_mla`; `4×H20-3e` W4A8 `TP4+EP4`/`DP4+EP4` auto KV; `vllm/vllm-openai:glm54`) | Two cycles (fixed; 26 Prelude + 28×2 Core + 24 Coda) |
| [SenseNova-Loop-9B](recipes/sensenova-loop-9b.md) | [sensenova/SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) | NVIDIA CUDA, single-GPU BF16 text, image and video | Two fixed Core visits |
| Nanbeige4.2-3B | [Nanbeige/Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) | NVIDIA CUDA, single-GPU BF16 text serving | Two passes, fixed configured depth |

## Adaptive Computation

Decode depth can come from the checkpoint, a request's loop budget, or
a learned gate. Prefill and the first generated token use the checkpoint's
configured depth.

| Mode | How later decode depth is chosen |
| --- | --- |
| Fixed depth | Run the configured number of passes. Inkling Fixed Loop requires this depth. |
| Request-level budget | Set `rlt_target_loops` once for a VarLoop, Ouro, or Looped Qwen3.8-27B request. Its later tokens use that budget. |
| Learned exit | Enable Ouro's gate with `rlt_exit_threshold`. The gate may exit at a different depth for each decode token within the selected bounds. |

A shorter decode can change output quality. Use the same checkpoint and
workload to compare actual loop depths, output lengths, and task scores.
[Request parameters](serving.md#request-level-loop-options) ·
[Ouro KV backfill](kv-cache.md#ouro-early-exit) · [Evaluation protocol](performance.md)

## Inkling-2 Mini Fixed Loop

The checkpoint repeats a shared Core between Prelude and Coda. It stores
weights once and executes the recurrent layers three times. The model
provider distributes roughly 20 GB of mixed NVFP4/MXFP8 weights. Budget
additional device memory for attention KV, convolution state, and
temporary buffers. [Fixed model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./inkling-fixed
vllm-rlt serve ./inkling-fixed --served-model-name inkling --language-model-only
```

This full-depth configuration is a correctness starting point. Leave
`rlt_target_loops` unset for normal requests. Setting it to a smaller
value fails validation. Compare eager and graph execution at the same
depth and checkpoint before evaluating their effect on latency.
[Graph startup](serving.md#cuda-graph-startup)

## Inkling-2 Mini VarLoop

VarLoop is a separately trained checkpoint with the same loop stage
structure. Start at its configured depth for correctness and for
native-vLLM-to-plugin comparisons.

```bash
hf download thinkingmachines/TML-d24-varloop-research --local-dir ./inkling-varloop
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only
```

Send `vllm_xargs.rlt_target_loops` in the request body to select one, two,
or three passes for decode after the first token. Prefill and the first
token still use full depth. A lowered target changes the model
computation and can change generated text. Check actual depths and
task quality with the same weights and tokenizer. The Fixed Loop
checkpoint has different training and is a separate model comparison.
[VarLoop model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) ·
[Request example](../examples/README.md)

### Inkling Loop Execution

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/inference/inkling-inference.svg#static">
    <img src="assets/inference/inkling-inference.svg" alt="Inkling runs two prefill chunks and one decode step with per-pass and shared attention KV." width="960">
  </picture>
</p>

The first prompt chunk writes cache, and the last chunk samples the
first output token after Coda. The example's next token uses two Core
passes. It repeats once with distinct attention KV entries for each pass
and once with later passes overwriting shared entries. Short-convolution
history remains per-pass. [KV cache layouts](kv-cache.md#inkling-attention-and-convolution-layouts)

| Knob or feature | What to compare |
| --- | --- |
| Fixed full-depth reference | Use identical prompts, stopping rules, and checkpoint revision. |
| VarLoop depth | Measure quality and actual generated tokens as well as output throughput and latency. |
| CUDA Graphs | Compare against eager at the same depth and record the actual replay coverage. |
| Self-speculation | Use greedy requests, verify target-equivalent outputs, and report acceptance and KV cost. |
| Packed Core | Routing is automatic when the workload and layout qualify. Record physical groups as well as logical dispatches. |

Prefill/decode disaggregation is outside the documented deployment scope.
Block verification and packed mixed execution have per-pass KV and
parallelism gates. [Compatibility](compatibility.md#feature-gates) ·
[Performance protocol](performance.md)

## Ouro-1.4B

Ouro runs recurrent Core passes and exposes the final or exited state
directly for sampling. On decode, its learned gate can choose an earlier
exit and backfill skipped cache depths for future tokens. For a first run,
start with eager serving at the checkpoint's full depth; default per-pass
async scheduling is enabled automatically.

```bash
hf download ByteDance/Ouro-1.4B --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 --local-dir ./ouro
vllm-rlt serve ./ouro --served-model-name ouro \
  --dtype bfloat16 --attention-backend TRITON_ATTN --enforce-eager
```

Ouro can accept a fixed `rlt_target_loops` or the learned-exit options
`rlt_exit_threshold`, `rlt_min_loops`, and `rlt_max_loops`. Use the
same checkpoint, task protocol, and generation limits when comparing
depth and accuracy. Inspect committed depth rather than inferring it
from the configured cap. [Ouro evaluation recipe](accuracy.md) ·
[Ouro KV backfill](kv-cache.md#ouro-early-exit) ·
[Ouro CUDA recipe for both sizes and Thinking variants](recipes/ouro-cuda.md) ·
[Ascend NPU recipe](recipes/ouro-ascend.md)

## Nemotron-Labs-Dory1.0-4B

Dory runs a fixed `n_recurrent_loops` count between Prelude and Coda
(`2` by default for the 4B BF16 checkpoint, with `16` input, `40` recurrent,
and `16` output layers). It has no per-request variable depth or learned
early-exit gate, and supports `per_loop` (default) and `last_loop` KV cache
modes via upstream `DoryAttention`.

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --revision ee517dd388a9b348890ae1e00dacc5eb4d0c750d --local-dir ./dory-4b
vllm-rlt serve ./dory-4b --served-model-name dory --dtype bfloat16 --enforce-eager --no-async-scheduling
```

Current support scope (stage-1 adapter and correctness scope; no performance
recipe yet):

- **Parallelism:** Single-GPU only (`TP=1` enforced by upstream
  `DoryForCausalLM`; `DP=1` and `PP=1` enforced by `LoopWorker`).
- **Loop depth and KV modes:** Fixed `n_recurrent_loops` only; tested against
  native vLLM for `per_loop` (depths `1`, `2`, `4`) and synchronous `last_loop`
  (depth `2`).
- **Prefix caching:** Default `vllm-rlt serve` keeps prefix caching enabled,
  which is not covered by the existing GPU parity evidence (the parity runs used
  `enable_prefix_caching=False`; pass `--no-enable-prefix-caching` to match the
  tested parity setup).
- **Asynchronous chunked prefill:** Default `vllm-rlt serve` enables
  `--async-scheduling`; async chunked prefill lookahead requires the
  `LoopModelRunner` lookahead position-pool allocation fix, so the standalone
  command above passes `--no-async-scheduling`.
- **CUDA Graphs:** Loop CUDA Graph capture is not yet implemented for Dory
  (`--enforce-eager` is recommended; `enforce_eager=False` only warms up
  startup compilation while loop execution remains eager).

## Huginn-0125

Huginn-0125 (`RavenForCausalLM`) runs two Prelude blocks, four Core blocks
repeated for 32 passes, and two Coda blocks. The plugin runs 32 passes by
default, as Raven does. Each Core pass
keeps its own KV history (132 attention histories with shared weights, about
2.79 MB of BF16 KV per token). A request can lower its decode depth; there is
no learned early exit.

```bash
hf download tomg-group-umd/huginn-0125 \
  --revision bb6621b65e90b6a4b9b29ef88dc83866d450470c --local-dir ./huginn-0125
vllm-rlt serve ./huginn-0125 --served-model-name huginn --dtype bfloat16 \
  --no-enable-prefix-caching --max-model-len 4096
```

The config class is registered by the plugin, so the checkpoint's Python files
never run and `trust_remote_code` is not needed. Unsupported options are
refused at startup with a message naming each one.

Current support scope (adapter and correctness scope; no performance recipe):

- **Depth:** `rlt_target_loops` (1 to `mean_recurrence`, 32 for this checkpoint) sets how many passes a request runs
  while decoding. Prefill always runs 32, so the Coda history holds prompt rows
  from depth 32 and generated rows from the requested depth. Output quality at
  reduced depth has not been evaluated.
- **KV pressure:** A reduced-depth request that has generated a token cannot be
  preempted, because replay would recompute it at full depth. If only such
  requests are running and KV memory runs out, scheduling stops until one is
  aborted. Size the KV pool for them, or use full depth.
- **Context length:** `--max-model-len` at most 4096, the checkpoint's RoPE table.
- **Execution:** BF16, single GPU, no prefix caching. The full checkpoint (head
  size 96) was run only with FlashAttention; `TRITON_ATTN` was run only on a
  tiny random model. Async scheduling is supported. CUDA Graphs
  cover FULL decode only; prefill runs eagerly, and `--enforce-eager` turns
  graphs off. Requests at different passes are served in separate Core calls.
- **Compile mode:** Huginn's layers are not compiled, so the plugin defaults
  vLLM's compile mode to `NONE`, which selects the fused norm kernels. A mode
  set by the user is kept.
- **Not supported:** PIECEWISE graphs, quantization, tensor, pipeline or data
  parallelism, LoRA, speculative decoding, KV transfer, self-speculation.
- **Seeding:** The starting latent is a function of the request `seed` and the
  token position. Without a `seed` it comes from the request ID, so identical
  requests can differ, even with greedy sampling. Pass `seed` for repeatable
  output.
- **Evidence:** On L4, eager, CUDA Graph and graph-plus-async runs, with a
  cancel and a forced preemption, chose the same token as a dense reference
  forward in FP32 wherever its top two logits differed by more than 0.5: the
  real checkpoint at depths 32, 8 and 4 (commit `c314296`), and a tiny random
  model at depths 32, 4 and 1 (commit `c178d7e`). Earlier runs compared the real
  checkpoint with the pinned Raven module on L4 and measured throughput on L40S
  (commits `ace8a1f` and `8e07853`, before graphs, async and per-request depth);
  one BF16 parity check there, on a 32-token random prompt, exceeds its 5e-2
  gate. No speed-up is claimed for graphs or async, and no task-accuracy
  evaluation was run. At commit `34a4586` the real checkpoint on L4 was compared
  with commit `a9fb2a4`: where token sequences first differed, the top two log
  probabilities were within 0.063, as between eager and graph runs of the older
  code, and decode steps were 1.1% to 1.8% faster (random-token prompts).

[Compatibility](compatibility.md#feature-gates)

## Looped Qwen3.8-27B (v3.1)

Looped Qwen3.8-27B retrofits a lightweight `v3.1` `gated_workspace` adapter
(`~240 MiB`, `62.8M` parameters) onto frozen `Qwen/Qwen3.8-27B`, splitting the
64 hybrid layers into 24 Prelude (`L0..23`), 16 recurrent Core (`L24..39`, 12
GDN + 4 full attention), and 24 Coda (`L40..63`) layers (`64 / 80 / 96`
effective layers for `1 / 2 / 3` passes). Frozen pass-0 Core weights are shared
by reference across extra passes (zero extra steady-state base-weight VRAM),
while per-pass attention KV caches and GDN recurrent states stay isolated.

```bash
VLLM_PLUGINS=rlt vllm-rlt serve /path/to/Qwen3.8-27B \
  --served-model-name looped-qwen38-27b --dtype bfloat16 \
  --generation-config vllm --seed 0 --async-scheduling \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.93 \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32]}' \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"],"looped_qwen":{"ckpt_path":"/path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors","num_passes":3}}'
```

Configure `looped_qwen.ckpt_path` (and optional fields such as `num_passes`,
`loop_cd_omega`, or `t_max`) via `--hf-overrides` or the model's `config.json`
(`--hf-overrides` merges per field so omitted `config.json` fields are
preserved). Set `VLLM_PLUGINS=rlt` if `vllm_looped_qwen38` is also installed in
the same environment (both register `LoopedQwen3_5ForCausalLM`). Send
`vllm_xargs.rlt_target_loops` (`1..T`) to control per-request decode depth
after the first output token; prefill and the first token always run at full
configured depth, and reduced-depth decode reuses the server's `num_passes`-folded
`rem_idx` gates and Coda LoRAs while gating `LoopCD-Hidden` per token.
Mixed-depth CODA batching is enabled whenever `LoopRuntimeConfig.unified_coda`
is `True` (default) on models with a CODA stage, allowing mixed-depth decode
cohorts to share a single batched `CODA` forward, and the model supports
`FULL_DECODE_ONLY` per-op CUDA Graphs. Single-GPU (`TP=1`) only;
`--no-enable-prefix-caching` is required (`_validate_runtime_config()` rejects
prefix caching because `MambaManager.cache_blocks_on_free()` can still publish
shallow-decode GDN blocks that contaminate a second full-depth continuation),
and RLT self-speculation, ReplaySSM, runtime LoRA, Eagle3, live multi-pass
weight reload, and packed Core are not supported. Live A100 `FULL_DECODE_ONLY`
GPU smoke parity (`128/128` serial + `64/64` post-turnover exact match) is
verified on pinned `vllm==0.35.0rc0`; the archived 3-wave serving benchmark
table used vLLM dev (`0.35.0rc1.dev316`).
[Full A100 qualification recipe](recipes/looped-qwen38-27b.md) ·
[Compatibility](compatibility.md#feature-gates)

## ARLoop (0.6B / 1.2B)

For eager and ACLGraph decode with async scheduling on Ascend A5, see the
[Ascend recipe](recipes/arloop-ascend.md). The command below targets CUDA.

ARLoop repeats a shared physical transformer stack `loop_count` times (`3` by
default: `18` physical / `54` effective layers on `ARLoop-0.6B`, `24` physical /
`72` effective layers on `ARLoop-1.2B`/`1.3B`) with sliding-window AttnRes
depth routing, shared token-dependent value embeddings, adjacent-pair RoPE +
post-RoPE QK RMSNorm, and per-pass KV caches. `ARLoopConfig` and
`ARLoopForCausalLM` are registered natively by the RLT plugin, so
`--trust-remote-code` is not required.

```bash
vllm-rlt serve /path/to/ARLoop-0.6B --served-model-name arloop --dtype bfloat16 --no-enforce-eager
```

- **Loop depth:** Fixed configured `loop_count` (`variable_depth=False`,
  `early_exit=False`, `has_prelude=False`, `has_coda=False`).
- **Execution & kernels:** Reuses vLLM's `kimi_k3` `attn_res` op on CUDA
  (`vllm_rlt/models/arloop/attnres.py`, with PyTorch FP32 fallback on CPU),
  vLLM's `get_rope` + `fused_qk_norm_rope` for `head_dim in (64, 128, 256)`
  (`1.2B`/`1.3B`) and `rotary_embedding` + `vllm._custom_ops.rms_norm` for
  other `head_dim` (`0.6B`, `head_dim=96`), `LlamaMLP`, `RMSNorm`,
  asynchronous terminal-core sampling + decode lookahead, and FULL-decode loop
  CUDA Graphs (`LoopARLoopModelState`; `PIECEWISE` capture is disabled because
  the loop model does not use `torch.compile` graph splitting) when
  `--no-enforce-eager` (or `--compilation-config '{"cudagraph_mode":"FULL"}'`)
  is passed. Omit `--no-enforce-eager` (or pass `--enforce-eager`) for eager
  reference runs.
- **Context length:** Released checkpoints set `max_position_embeddings=4096`.
- **Parallelism:** Single-GPU (`DP=1`, `PP=1` enforced by `LoopWorker`;
  validated at `TP=1` on H100).

## Looped Qwen4-35B-A3B

Looped Qwen4 shares base weights across a fixed number of Core passes. Each
pass has its own attention and GDN state. The 40-layer checkpoint uses 12
Prelude, 16 Core and 12 Coda layers.

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c --local-dir ./qwen4-35b-base
hf download sliderforthewin/Looped-Qwen4-35B-A3B \
  --revision 7b08957d6bf36562a825e3c248285c37f6c361b6 --local-dir ./qwen4-35b-adapter
vllm-rlt serve ./qwen4-35b-base --served-model-name looped-qwen4 \
  --hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"],"looped_qwen":{"ckpt_path":"./qwen4-35b-adapter/ckpt_best_alesha_v3.safetensors","num_passes":3,"loop_cd_omega":0.0,"loop_cd_ref":"first"}}' \
  --max-model-len 4096 --gpu-memory-utilization 0.92 --no-enable-prefix-caching --enforce-eager
```

Set `looped_qwen` in `config.json` or pass `--hf-overrides` to override
individual fields. For multiple passes, set `ckpt_path` to a local adapter
checkpoint. Use `"zero"` only to test zero initialization. This recipe covers
text-only eager serving on one GPU (TP=PP=DP=1). See
[compatibility](compatibility.md) for details.

## GLM-5.4

GLM-5.4 is a recurrent sparse-MLA MoE model (`26` Prelude + `28 × 2` Core +
`24` Coda = `106` effective layers from `78` physical layers) qualified on both
**`8 × NVIDIA H20-3e`** using official Block-128 FP8 (`zai-org/GLM-5.4-FP8`)
and **`4 × NVIDIA H20-3e`** using Hopper W4A8
(`canada-quant/GLM-5.4-Hopper-W4A8`) inside the `vllm/vllm-openai:glm54`
container. RLT executes `PRELUDE -> CORE[0] -> CORE[1] -> CODA` with per-op
`FULL_AND_PIECEWISE` stage CUDA Graphs on `TP4+EP4` / `TP8+EP8` and 2-layer
global stage lockstep on `DP4+EP4` / `DP8+EP8`.

```bash
# Official FP8 DP8+EP8 + fp8_ds_mla (recommended for 8×H20-3e high-concurrency serving;
# add --kv-cache-memory-bytes 8589934592 and the Dense-48 cudagraph_capture_sizes flag
# in recipes/glm54-cuda.md to reproduce the matched-KV qualification matrix)
VLLM_ENGINE_READY_TIMEOUT_S=2400 vllm-rlt serve /path/to/GLM-5.4-FP8 \
  --served-model-name glm54 \
  --data-parallel-size 8 --enable-expert-parallel --api-server-count 1 \
  --attention-backend FLASHMLA_SPARSE --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.92 --max-model-len 8192 --max-num-batched-tokens 2048 \
  --no-enforce-eager --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm --async-scheduling --seed 0
```

- **Loop depth:** Fixed `loop_cycles=2` (`variable_depth=False`,
  `early_exit=False`).
- **Parallelism:** Qualified on `8×H20-3e` FP8 (`DP8+EP8` with `fp8_ds_mla` KV;
  `TP8+EP8` with BF16 or `fp8_ds_mla` KV) and `4×H20-3e` W4A8 (`TP4+EP4`,
  `DP4+EP4` with default `auto` KV), internal LB only (`PP > 1`, hybrid
  `TP>1+DP>1`, FT, Elastic EP, DBO, `ubatch_size > 1`, external/hybrid LB, and
  PCP/DCP are rejected at startup).
- **Qualification:** Matched-KV (`8.0 GiB/rank = 104,521` tokens/rank)
  `8×H20-3e` official FP8 `DP8+EP8` Dense-48 `API=1` paired qualification across
  all 7 full-scale `#236` workloads (`W1_N64`, `W2_REV +3.4%`, `W3_N64`,
  `W4_REV +8.1%`, `W5_N64 +1.3%`, `W6_N256 0.973×` with `1.44×/1.63×` TTFT,
  `W7_N256 +1.2%`, all 7 passing all 5 gates `>= 0.95`), concurrency sweeps
  (`W3_C4 +11.6%`, `W2_C16 +9.8%`, `W3_C16 +7.5%`, `W2_C8..C256` up to
  `1,278.1 tok/s`), frozen `GSM8K-256` (`237/256 = 92.58%` strict vs Native
  `235/256 = 91.80%`), bit-exact `TP8` real-weight stage parity (`0.00e+00`),
  paired `ops-only` + `full` Kineto attribution across all 8 ranks, plus
  same-4-GPU W4A8 `TP4+EP4` / `DP4+EP4` qualification.
  [Full GLM-5.4 CUDA recipe](recipes/glm54-cuda.md)

## Nanbeige4.2-3B

Nanbeige4.2-3B stores a Llama-layout dense Core of 22 layers and executes two
fixed passes per token, with each pass reading its own per-pass KV cache. There
is no Prelude, Coda, variable depth, or learned exit. Because the checkpoint
keeps Llama naming, the adapter subclasses vLLM's Llama layers and inherits
weight loading unchanged. Core 0 and Core 1 are scheduled separately through
the shared async scheduler, and the adapter uses `CachedAttnMetadataMixin` and
the default `LoopGraphCapture` for FULL decode and PIECEWISE prefill loop
CUDA Graphs. The latest paired RTX 5090 run recorded 61/70 RFC #236 checks;
see the recipe for per-case results. For a first run, use eager serving and
validate greedy token IDs against the checkpoint's plain full-pass reference.

```bash
vllm-rlt serve ./Nanbeige4.2-3B --served-model-name nanbeige \
  --trust-remote-code --dtype bfloat16 --max-model-len 4096 --enforce-eager
```

[Nanbeige4.2-3B recipe](recipes/nanbeige-4.2-3b.md)

## Choosing a Runtime Configuration

For reproducible validation, start with full-depth eager on the target
checkpoint. For graph latency, keep output and depth fixed and compare
a qualified capture configuration. For throughput under load, additionally
measure the natural batching workload. For quality-efficiency tradeoffs,
freeze a quality gate before testing shorter or adaptive depth. The public
recipes document these starting points and the evidence boundary. See
[Performance and Evaluation](performance.md) for recording tuned results.
