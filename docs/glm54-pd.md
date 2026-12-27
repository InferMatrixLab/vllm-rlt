# GLM-5.4 prefill and decode disaggregation

Run one prefill engine (P) and one decode engine (D) for GLM-5.4 over vLLM's
native NIXL pull connector. Both engines share the same checkpoint, TP/EP
degree, cache layout, and BF16 MLA KV cache settings, while keeping independent
KV block pools and CUDA Graph profiles.

For the shared router protocol, lease lifecycle, and trust boundary inherited
from `LoopNixlScheduler`, see [Inkling PD](inkling-pd.md). For colocated
GLM-5.4 setup and hardware baselines, see [GLM-5.4 on CUDA](recipes/glm54-cuda.md).

## Engine configuration

Use `vllm-rlt serve` with `--scheduler-cls vllm_rlt.models.glm_loop.pd.GlmLoopNixlScheduler`
and `--language-model-only` on both engines. Passing `--language-model-only`
disables the vision encoder and prevents upstream `kv_consumer` startup from
enabling multimodal embedding transfer on text-only deployments.

PD requests require greedy full-depth decoding (`temperature=0`). For a
remote-decode handoff, the router sends the prompt to P with `max_tokens=1` and
`kv_transfer_params={"do_remote_decode": true}`, receives token `T0` and the
checksummed route metadata, and forwards `prompt + [T0]` with those parameters
unchanged to D for the remaining output budget. Other sampling modes or
multi-token remote-decode requests on P are rejected by `LoopNixlScheduler`.

### Eager baseline (`1P(TP4+EP4) + 1D(TP4+EP4)`)

Start P (`kv_producer`) on 4 GPUs:

```bash
VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
VLLM_NIXL_SIDE_CHANNEL_PORT=19500 \
vllm-rlt serve /path/to/GLM-5.4-Hopper-W4A8 \
  --served-model-name glm54 \
  --host 127.0.0.1 --port 18950 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --attention-backend FLASHMLA_SPARSE \
  --gpu-memory-utilization 0.88 \
  --max-model-len 8192 --max-num-batched-tokens 2048 \
  --language-model-only --enforce-eager --no-async-scheduling \
  --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --generation-config vllm --seed 0 \
  --scheduler-cls vllm_rlt.models.glm_loop.pd.GlmLoopNixlScheduler \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda","kv_load_failure_policy":"fail"}'
```

Start D (`kv_consumer`) on 4 disjoint GPUs with its own HTTP port and NIXL
side-channel port by changing `kv_role` to `kv_consumer`.

### Role-specialized CUDA Graphs

To enable stage CUDA Graphs on each role, replace `--enforce-eager` with
`--no-enforce-eager` and set `VLLM_USE_BREAKABLE_CUDAGRAPH=1`:

- **Prefill engine (P, `PIECEWISE`)**:

  ```bash
  --no-enforce-eager \
  --compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[128,512,2048]}'
  ```

- **Decode engine (D, `FULL_DECODE_ONLY`)**:

  ```bash
  --no-enforce-eager \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}'
  ```

Each TP rank verifies identical capture buckets at startup and logs
`RLT shared TP graphs: FULL=() PIECEWISE=(128, 512, 2048)` on P and
`RLT shared TP graphs: FULL=(1, 2, 4, 8, 16) PIECEWISE=()` on D. By default,
D runs each imported request's first `PRELUDE` eagerly and dispatches `FULL`
graphs for eligible `CORE[0]`, `CORE[1]`, `CODA`, and subsequent decode steps
whose batch size fits within the shared capture buckets. Setting
`"rlt_first_prelude_graph": true` in D's `kv_connector_extra_config` is
optional and has not yet been qualified on GLM-5.4 silicon.

## Handoff boundary and KV validation

GLM-5.4 transfers state only after final `CODA` on P:

- At the end of `CODA`, all `106` effective layers (`26` Prelude + `28 × 2`
  Core + `24` Coda) have committed their MLA latent KV cache and all `21`
  anchor slots have committed their DeepSeek V3.2 Indexer `k_cache` (`uint8`).
- Intermediate residual streams, cycle `beta` damp gates, and cycle-0 anchor
  Top-K rows live strictly within a single token's `PRELUDE -> CORE[0] -> CORE[1] -> CODA`
  execution and do not cross engines.
- `validate_glm_loop_pd_model()` verifies `glm_loop_text`, the checkpoint's
  configured full-depth Prelude/Core/Coda layout (`loop_cycles=2` on the
  qualified checkpoint), disabled `loop_kv_cache_layer_sharding` (in both
  `hf_text_config` and `additional_config`), text-only mode, `bfloat16` model
  dtype, and BF16 main MLA KV cache (`auto` or `bfloat16`).
- `validate_glm_loop_pages()` validates all `127` cache views (`106` `bfloat16`
  MLA + `21` `uint8` DSA indexer) across the native NIXL transfer groups
  (`2` groups in `BLHNC` compact layout on H20-3e: full-attention MLA +
  indexer, and SWA-128 later-cycle MLA) against the native allocator using a
  meta-device backing allocation, failing closed on TP-sharded backing tensors,
  dtype mismatches, or out-of-bounds views.

## Verified `8 × H20-3e` qualification (`1P(TP4+EP4) + 1D(TP4+EP4)`)

Verified in end-to-end qualification run `37463` on `vllm-sgp-h20-06` (runtime
commit `7cec4db`, tested archive SHA-256 `8ec052cc...`; subsequent commit edits
are documentation-only) using `canada-quant/GLM-5.4-Hopper-W4A8`
(`1fa7c4cb72cd8c593a87e0d2e9d8cd15a4206906`, `config.json` SHA-256 `934fc9b3...`)
with disjoint SLURM `4 + 4` GPU allocations inside the GLM-5.4 vLLM container
(`vllm 0.17.2rc1.dev11545+gd523fb57c.d20261224`, `nixl 1.5.2`, CUDA UCX):

| Check | Setup | Result (run `37463`) |
| --- | --- | --- |
| Startup view validation | All 4 TP ranks on P and D | `Validated 127 GLM-5.4 cache views (106 MLA + 21 indexer) in 2 transfer groups (BLHNC)`, `0` tracebacks |
| Eager boundary parity | `L ∈ {63, 64, 65, 127, 128, 129, 2047, 2048, 2049, 2050, 4096, 4097}`, `16` tok | `192/192` exact token IDs (`L ≥ 2047` `max \|Δlogp\| = 1.8e-5..9.1e-5`; `L ≤ 129` up to `9.9e-2`, matching colocated `L=63` self-repeat `9.2e-2`). Exported route block-list lengths `[32,3]` / `[33,3]` / `[65,3]` (2 live SWA-128 READ pages at `2047/2048/4096`, 3 at `2049/2050/4097`) |
| Graphed boundary parity | `P PIECEWISE=(128,512,2048)` + `D FULL=(1,2,4,8,16)`, `L ∈ {64, 128, 2048, 2049, 4097}` | `80/80` exact token IDs (`L ≥ 2048` `max \|Δlogp\| = 6.0e-6..8.0e-5`; `L=128` `0.135`), `12` P + `20` D per-op graphs captured with matching shared TP inventories on all 4 ranks and `0` logged fallbacks |
| Long-context dual-needle (`L=4097`) | Verbatim recall of position-0 primary code and backup-code prefix through `ALPHA` (`20` tok) | `found=True`, `20/20` exact token IDs in both eager (`max \|Δlogp\| = 2.3e-5`) and graphed (`6.7e-5`) arms |
| Concurrent distinct handoffs | `C=8` (`L=256..4096`, `24` tok each) + frozen `ShareGPT C=8` (`16` tok each) | Structured `C=8`: `8/8` (`192/192`) exact in both arms (`D` latency `6.13–6.67 s` eager vs `0.78–1.07 s` graphed). Frozen `ShareGPT C=8`: `93/128` eager (`88/128` colocated self-repeat) and `58/128` graphed (`70/128` colocated self-repeat), consistent with observed colocated repeat variability |
| Lifecycle & negative gates | Mutated prompt, corrupted `rlt_handoff`, fresh-route retry, mid-flight P & D timeouts | HTTP `400` rejections (the 2 rejected routes naturally expire on P after the 30 s lease window: `vllm:nixl_num_kv_expired_reqs_total = 8` across 4 TP ranks; `0` during normal traffic and `0` in graphed arm), `fresh_retry_exact=True`, exact post-abort recovery on both `needle_4097` (`20/20`) and `L=4097` (`16/16`), full KV drain to `0`, `0` NIXL transfer failures (`19.25 GB` eager / `13.56 GB` graphed transferred) |
| Decode ITL isolation (`4` streams vs `4 × 4096` burst) | Graphed D vs colocated eager P (`99.99%` burst overlap on D) | Mean per-stream P50 / mean per-stream P95 / global maximum: D quiet `27.41 / 27.83 / 28.18 ms`, D under P burst **`26.84 / 27.41 / 27.83 ms`**; colocated eager quiet `258.25 / 259.94 / 261.67 ms`, colocated eager under burst `259.76 / 693.09 / 5,368.0 ms` |

> [!NOTE]
> In the isolation probe above, P's concurrent `4 × 4096` burst uses local generation (which `LoopNixlScheduler._can_replay_dispatch()` forces to eager). The comparison demonstrates stable decode streaming latency on isolated D under prefill load, not a matched native PD throughput benchmark.

## Scope and limitations

- **Supported**: Text-only (`--language-model-only`), greedy (`temperature=0`)
  full-depth generation (`loop_cycles=2` on the qualified checkpoint, `max_tokens=1`
  remote-decode handoff on P), `DP=1`, `PP=1`, `TP=EP`, synchronous scheduling
  (`--no-async-scheduling`), `--no-enable-prefix-caching`, BF16 main MLA KV
  cache (`auto` / `bfloat16`), eager or role-specialized `PIECEWISE` (P) /
  `FULL_DECODE_ONLY` (D) CUDA Graphs.
- **Not supported**: Non-greedy sampling, multimodal inputs, FP8 MLA KV cache,
  `loop_kv_cache_layer_sharding`, `DP > 1` on P or D, async scheduling, prefix
  caching, LoRA, speculation, or sleep mode.
- **Open validation**: Full PD `GSM8K-256` accuracy, matched sustained PD
  serving benchmarks, `"rlt_first_prelude_graph": true` on GLM-5.4, multi-node
  `1P(TP8+EP8) + 1D(TP8+EP8)` for `zai-org/GLM-5.4-FP8` (16 GPUs across 2 nodes
  with cross-host RDMA), and Ascend NPU disaggregation remain open.
