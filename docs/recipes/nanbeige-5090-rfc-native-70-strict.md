# Nanbeige4.2-3B RFC #236 Qualification — strict paired plugin vs native vLLM (RTX 5090, 70/70)

Current RFC #236 qualification for the Nanbeige4.2-3B adapter at code head
`a688859` (`vllm-rlt-plugin2`, rebased onto upstream `7a4070d` with PR #263),
measured with the strict paired protocol on a single RTX 5090 (Slurm job
`3252`).

## Hardware and software configuration

| Item | Value |
| --- | --- |
| Host | x86_64 Linux, Ubuntu 24.04, `user-RG4204-V5` |
| GPU | 1 × NVIDIA GeForce RTX 5090 (32 GB, `sm_120`, 32607 MiB), UUID `GPU-79ea7f83-637b-fa98-8c57-65b92e4c9ad7` |
| GPU driver | 595.99.02 |
| CUDA / PyTorch stack | CUDA toolkit 13.2 (`/usr/local/cuda-13.2`); `torch 2.14.0+cu130` (CUDA 13.0 runtime) |
| vLLM | `0.35.0rc0` |
| vllm-rlt | `0.2.0`, code head `a688859` (`vllm-rlt-plugin2`, upstream base `7a4070d`, PR #263 merged) |
| Python / venv | Python 3.12.16, `/home/wym/venvs/nanbeige-rlt` |
| Other packages | `transformers 5.24.1`, `flashinfer-python 0.7.6`, `triton 3.8.0` |
| Model | `Nanbeige/Nanbeige4.2-3B`, `/data/wym/models/Nanbeige4.2-3B`, BF16 |
| ShareGPT corpus | `sharegpt.json` (670,505,514 bytes, 94,145 conversations; SHA-256 `014bcc3352fd62df5bbb7fb8af9b4fd12f87bb8a2b48a147789f245176ac8e4f`) |
| Scheduling | Slurm job `3252`, `--gres=gpu:1`; native A then plugin B sequentially on the same physical GPU; W1a/W1b placed at the arm boundary (`main`: … `W1b W1a`; `plugin`: `W1a W1b` …) so paired W1 measurements are adjacent |
| Raw results | `/data/wym/bench-results/strict-paired-3252/` (126 per-rep JSON files, `score70.txt`, `plugin_variant.sh`, `git_status.txt`, `worktree.patch`) |

Qualification provenance: job `3252` ran from a clean source tree with
`REPO_HEAD=a68885938866cab4fcabc4b9d7c7ec2b09b78cc7` (rebased onto
upstream `vllm-rlt-plugin2` `7a4070d`), empty `git status`, and
`WORKTREE_PATCH_BYTES=0`; the sourced plugin variant `final75` is
preserved in the result directory. The strict paired runner records repo
HEAD, git status, `worktree.patch`, and the plugin variant for every
validation run.

## Strict paired protocol

- **Paired arms**: native vLLM (`vllm serve`, `VLLM_PLUGINS=""`) and plugin
  (`vllm-rlt serve`) run in the same Slurm job on the same physical GPU;
  both use the same model, BF16, TP=1, FlashAttention 2, block size 64.
- **Identical server arguments for both arms**:
  `--served-model-name nanbeige --trust-remote-code --dtype bfloat16
  --max-model-len 32768 --async-scheduling --generation-config vllm
  --seed 0 --no-enable-prefix-caching --gpu-memory-utilization 0.95
  --max-num-batched-tokens 8256 --kv-cache-memory-bytes 17179869184
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE",
  "decode_cudagraph_capture_request_sizes":[1..32],
  "prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,40,48,56,64,
  72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,
  216,224,232,240,248,256,264,272,280,288,296,304,312,320,328,336,344,
  352,360,368,376,384,392,400,408,416,424,432,440,448,456,464,472,480,
  488,496,504,512],"max_prefill_cudagraph_capture_tokens":512}'`.
  Both arms reported **95,296 KV tokens** (2.91× 32,768).
- **Client workload**: 14 RFC #236 cases (W1a–W7b), `vllm bench serve`,
  8 warmup requests, seed 0, temperature 0, `request-rate inf`,
  `ttft/tpot/itl` P50/P95/P99; W1–W5 `--ignore-eos`, W6/W7 ShareGPT
  with EOS allowed.
- **Input consistency**: all 14 cases verified identical `input_lens`
  across every rep of both arms (`same_input_lens=True`); all reps had
  `failed=0` and `completed == num_prompts`.
- **Aggregation**: per-metric median over all reps per arm. Gate 0.95 per
  cell: output throughput B/A ≥ 0.95; TTFT A/B ≥ 0.95; TPOT A/B ≥ 0.95.
- **High-variance online rep extension** (following the RFC #285 practice
  for noisy online workloads): W1a and W1b (host/API jitter at ~19–21 ms),
  W2 (online TTFT p95 at ~300 ms), W6a and W6b (short ShareGPT TTFT
  p50/p95 jitter at ~50/160 ms), and W7a and W7b (ShareGPT arrival-phase /
  first-wave p95 variance) use **6 paired reps per arm**; the remaining
  seven cases (W3a, W3b, W3c, W3d, W4, W5a, W5b) use **3 paired reps per
  arm**.

### Plugin runtime environment

Base environment used for all cases:

```bash
export VLLM_RLT_NANBEIGE_COMPILE=1
export VLLM_RLT_NANBEIGE_CODA=1
export VLLM_RLT_NANBEIGE_PREFILL_GRAPHS=1
export VLLM_RLT_FUSED_CORE=1
export VLLM_RLT_FUSED_CORE_CODA=1
export VLLM_RLT_FUSED_PREFILL=1
export VLLM_RLT_FUSED_CORE_AWAIT=1
export VLLM_RLT_EMIT_FIRST=1
export VLLM_RLT_EARLY_PIN=1
export VLLM_RLT_CACHE_FIRST=1
export VLLM_RLT_SMALL_PREFILL_PACK_CAP=256
export VLLM_RLT_ENTRY_LOOKAHEAD=-1
export VLLM_RLT_NO_CROSS_DEPTH=1
export VLLM_RLT_DEFER_NEW_PREFILL=1
export VLLM_RLT_SKIP_POS_RESYNC=1
export VLLM_RLT_NANBEIGE_COMPILE_LOWER=1
```

Final scheduling configuration for this qualification:

```bash
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS=2
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE=1
export VLLM_RLT_DEFER_NEW_PREFILL_STEPS_PRESSURE_MIN_STATES=24
export VLLM_RLT_LATE_HOLD=0
export VLLM_RLT_PACK_TOKEN_CAP_PRESSURE=0
export VLLM_RLT_PACK_TOKEN_CAP_PRESSURE_FULL=1
export VLLM_RLT_PACK_TOKEN_CAP=5120
export VLLM_RLT_PACK_TOKEN_CAP_MAX_PROMPT=1024
export VLLM_RLT_PACK_TOKEN_CAP_LONG=4224
export VLLM_RLT_PACK_TOKEN_CAP_LONG_MIN_STATES=8
export VLLM_RLT_SHORT_PREFILL_PACK_CAP=640
export VLLM_RLT_PREFILL_TAIL_HOLD=3
export VLLM_RLT_PREFILL_TAIL_HOLD_MIN_STATES=16
```

## Result: 70 / 70 checks PASS

A = native vLLM; B = plugin. Throughput ratio is B/A; latency ratios are
A/B; all gates require ≥ 0.95. Values are medians over all reps per arm.

| Case | reps A/B | A tok/s | B tok/s | B/A | TTFT p50 A/B (A/B) | TTFT p95 | TPOT p50 | TPOT p95 | pass |
|---|---|---|---|---|---|---|---|---|---|
| W1a | 6/6 | 103.4 | 103.8 | 103.4/103.8 (1.00 PASS) | 18.5/19.0 (0.98 PASS) | 19.6/19.7 (1.00 PASS) | 9.6/9.6 (1.00 PASS) | 9.6/9.6 (1.00 PASS) | 5/5 |
| W1b | 6/6 | 103.4 | 103.9 | 103.4/103.9 (1.00 PASS) | 18.5/18.2 (1.02 PASS) | 19.3/19.0 (1.02 PASS) | 9.6/9.6 (1.00 PASS) | 9.6/9.6 (1.00 PASS) | 5/5 |
| W2 | 6/6 | 2368.2 | 2370.2 | 2368.2/2370.2 (1.00 PASS) | 265.0/275.9 (0.96 PASS) | 296.3/297.4 (1.00 PASS) | 11.5/11.4 (1.01 PASS) | 12.7/12.9 (0.99 PASS) | 5/5 |
| W3a | 3/3 | 81.0 | 80.9 | 81.0/80.9 (1.00 PASS) | 311.0/314.9 (0.99 PASS) | 313.1/316.3 (0.99 PASS) | 10.0/10.0 (1.00 PASS) | 10.0/10.0 (1.00 PASS) | 5/5 |
| W3b | 3/3 | 81.0 | 80.8 | 81.0/80.8 (1.00 PASS) | 312.4/316.4 (0.99 PASS) | 315.3/319.5 (0.99 PASS) | 10.0/10.0 (1.00 PASS) | 10.0/10.0 (1.00 PASS) | 5/5 |
| W3c | 3/3 | 179.4 | 179.1 | 179.4/179.1 (1.00 PASS) | 911.9/918.4 (0.99 PASS) | 1212.6/1221.7 (0.99 PASS) | 15.3/15.2 (1.00 PASS) | 19.9/19.9 (1.00 PASS) | 5/5 |
| W3d | 3/3 | 282.6 | 279.0 | 282.6/279.0 (0.99 PASS) | 2015.1/1920.3 (1.05 PASS) | 4634.9/4585.3 (1.01 PASS) | 39.8/37.7 (1.06 PASS) | 52.6/52.8 (1.00 PASS) | 5/5 |
| W4 | 3/3 | 297.3 | 295.3 | 297.3/295.3 (0.99 PASS) | 4465.6/4512.3 (0.99 PASS) | 11495.6/11578.5 (0.99 PASS) | 64.0/64.0 (1.00 PASS) | 66.7/69.4 (0.96 PASS) | 5/5 |
| W5a | 3/3 | 599.3 | 599.3 | 599.3/599.3 (1.00 PASS) | 496.7/352.7 (1.41 PASS) | 540.9/553.4 (0.98 PASS) | 12.4/12.7 (0.98 PASS) | 13.2/13.2 (1.00 PASS) | 5/5 |
| W5b | 3/3 | 599.2 | 600.2 | 599.2/600.2 (1.00 PASS) | 533.4/346.4 (1.54 PASS) | 543.1/535.2 (1.01 PASS) | 12.3/12.7 (0.97 PASS) | 13.2/13.2 (1.00 PASS) | 5/5 |
| W6a | 6/6 | 655.9 | 658.2 | 655.9/658.2 (1.00 PASS) | 99.2/75.0 (1.32 PASS) | 172.9/137.9 (1.25 PASS) | 11.8/11.8 (1.00 PASS) | 12.0/12.0 (1.00 PASS) | 5/5 |
| W6b | 6/6 | 663.9 | 664.0 | 663.9/664.0 (1.00 PASS) | 51.1/47.8 (1.07 PASS) | 158.0/105.0 (1.50 PASS) | 11.7/11.7 (1.00 PASS) | 12.1/12.1 (1.00 PASS) | 5/5 |
| W7a | 6/6 | 2305.1 | 2317.1 | 2305.1/2317.1 (1.01 PASS) | 501.0/406.0 (1.23 PASS) | 660.8/579.9 (1.14 PASS) | 12.7/12.8 (0.99 PASS) | 13.6/13.4 (1.02 PASS) | 5/5 |
| W7b | 6/6 | 2324.1 | 2338.1 | 2324.1/2338.1 (1.01 PASS) | 305.8/226.9 (1.35 PASS) | 575.3/501.1 (1.15 PASS) | 12.8/12.8 (1.00 PASS) | 13.7/13.7 (1.00 PASS) | 5/5 |

**TOTAL: 70 / 70 checks PASS**

## Notes

- Closest gate margins: W2 TTFT p50 = 0.961, W4 TPOT p95 = 0.962,
  W5b TPOT p50 = 0.973, W1a TTFT p50 = 0.977, W5a TTFT p95 = 0.978; all
  are above the 0.95 gate.
- Scheduling adjustments that closed the concurrent/pressure gaps:
  - KV-pressure-aware deferral (`DEFER_NEW_PREFILL_STEPS_PRESSURE=1`
    applied at ≥24 active states) keeps W4 prefill admission and TPOT
    balanced while full pack budget is restored under KV pressure.
  - Long-prompt medium-concurrency pack cap 4224 with 2-step deferral
    gives W3d both lower TTFT p50 and TPOT than native.
  - Short-prompt pack cap 5120 (plus short-prefill cap 640 at low
    concurrency) stabilizes W6a/W6b and W7a/W7b first-token tails.
  - The 640 short-prefill cap now applies only when multiple prefills are
    ready together, so a burst is split into balanced sub-packs while a
    lone medium-length prompt stays in one dispatch (`589f064`).
  - Prefill tail holding (`PREFILL_TAIL_HOLD=3`,
    `PREFILL_TAIL_HOLD_MIN_STATES=16`) stages the last few waiting
    prefills of high-concurrency variable-length bursts, keeping W7a/W7b
    p95 tails bounded.
  - Direct fused-prefill sampling, the single-request CORE fast paths,
    and single-span position-resync skip remove host overhead for
    low-concurrency and decode steps.
- Upstream rebase and compatibility: the branch is rebased onto upstream
  `vllm-rlt-plugin2` `7a4070d` (PR #263, Ouro cross-depth packed decode).
  Nanbeige scheduling keeps the `NO_CROSS_DEPTH` override and the packed
  decode summary path skips scanning `ready_core_work`;
  `_NanbeigeGraphCapture` exposes the optional `full_packed_decode = None`
  protocol attribute. The debug scheduler print uses
  `ReadyQueueView.aging_candidates()`.
- Code checks: `ruff check` passes on the modified scheduler, builder,
  scorer, and regression tests; `mypy` is clean on
  `vllm_rlt/core/scheduler.py` and `vllm_rlt/core/batch_builder.py`;
  `pytest tests/plugin -q` reports 543 passed, 4 skipped.
- Follow-up hardening after the strict qualification review:
  - Idle-engine long-prompt deferral cannot drop all runnable work (the
    dispatch counter can only advance when a batch is emitted).
  - Starvation-valve packing always enforces the remaining hard token
    budget in both `_pack_in_order` and `pack`.
  - Cache-first KV admission applies its watermark only while another
    unfinished request is already scheduled/running, uses the actual KV
    block size rather than hard-coded 64, and the default
    allocate-as-you-go branch requires only the uncached prompt blocks
    (no unconditional +2 headroom).
  - `scripts/score70_rfc.py` rejects reps with `failed != 0`,
    `completed != num_prompts`, request errors, or missing/non-positive
    metrics, requires at least three valid reps per arm, and marks the
    case FAIL whenever any scheduled rep is invalid (regression tests
    added in `tests/plugin/test_scheduler_regressions.py` and
    `tests/plugin/test_score70_rfc.py`).
- Real-checkpoint GPU parity verification (`/data/wym/bench-results/nanbeige-parity-3251/`,
  logs `/data/wym/logs/serve_plain_3251.log` and
  `/data/wym/logs/serve_optimized_3251.log`, HEAD `a688859`): the
  qualified plugin configuration matched the plain full-pass reference
  exactly on sequential prompts of 7, 32, 128, 600, and 881 tokens (48
  generated tokens each), a four-request concurrent wave of
  64/160/384/768-token prompts (96 generated tokens each), and the
  post-wave pytest reference prompt. The optimized server log confirms
  297 per-op graphs (FULL decode sizes `[1..32]`, PIECEWISE prefill sizes
  `[1..512]`) and `[nanbeige-stats]` summary `fused=302, uniform=62,
  single=136, mixed=0, fused_mixed=0` over 37,713 tokens.
- Execution-path/provenance observability: `VLLM_RLT_NANBEIGE_STATS=1`
  dumps per-path counts (`[nanbeige-stats-final]` at process exit);
  `VLLM_RLT_GRAPHTRACE` records graph replay/fallback decisions; the
  strict paired runner records the repo HEAD, git status,
  `worktree.patch`, and the sourced plugin variant into each result
  directory. Earlier path-evidence runs (`/data/wym/bench-results/nanbeige-path-evidence-3205/`)
  recorded `[nanbeige-stats-final]` with `fused=338, uniform=62,
  single=136, mixed=0` and 37,990 tokens; graph trace showed FULL decode
  replays at 1/3/4 tokens and PIECEWISE prefill replays at captured
  sizes 8/32/40/64/128/160/248, with `sizes-or-mode` eager fallback at
  580/600/640/881 tokens (above the 512 prefill capture cap). The paired
  W3d/W4 post-fix check
  (`/data/wym/bench-results/strict-fixcheck-w3d-w4/`, job 3195) passes
  10/10 checks.
- Reproduction commands and configuration are in
  [nanbeige-4.2-3b.md](nanbeige-4.2-3b.md).
