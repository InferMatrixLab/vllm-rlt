# Looped Qwen3.8-27B

[Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) retrofits recurrent latent depth onto the frozen dense hybrid model [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) using a lightweight (~240 MiB, 62.8M parameters) gated workspace adapter wrapped around middle layers `24..39`.

vLLM-RLT executes `LoopedQwen3_5ForCausalLM` at `PRELUDE`, `CORE`, and `CODA` operation boundaries, shares frozen pass-0 trunk weights by reference across extra passes (zero extra base-weight VRAM), preserves distinct per-pass `Attention` KV caches and `QwenGatedDeltaNetAttention` recurrent states, and supports request-level dynamic loop budgets (`vllm_xargs.rlt_target_loops`).

## Model Overview

| Property | Value |
| --- | --- |
| Base checkpoint | `Qwen/Qwen3.8-27B` (BF16, 51.77 GiB) |
| Adapter checkpoint | `sliderforthewin/Looped-Qwen3.8-27B` (`v3.1/ckpt_200.safetensors`, 239.84 MiB) |
| Architecture | Dense Hybrid (`16 × [3×GDN + 1×Full Gated Attention]`, 64 physical layers) |
| Loop layout | 24 Prelude (`L0..23`) + 16 Core (`L24..39`, 12 GDN + 4 Full Attn) + 24 Coda (`L40..63`) |
| Configured passes (`T`) | Default `3` (`64 / 80 / 96` effective layers for `T = 1 / 2 / 3`) |
| LoopCD-Hidden | Default `omega = 0.15` (`ref = "prev"`, `rms_match = True`) when `T >= 3` |

## Quick Start

### Start the server (single 80 GB GPU, BF16)

Pass the local base checkpoint and point `ckpt_path` (or `VLLM_LOOPED_CKPT`) at a local adapter file or directory:

```bash
vllm-rlt serve /path/to/Qwen3.8-27B \
  --served-model-name looped-qwen38-27b \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"],"looped_qwen":{"ckpt_path":"/path/to/Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors","num_passes":3}}'
```

### Fixed-depth and dynamic-depth requests

```bash
# Full depth (T=3)
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "looped-qwen38-27b",
    "prompt": "Explain continuous depth batching for looped transformers in two concise sentences.",
    "temperature": 0,
    "max_tokens": 64
  }'

# Request-level dynamic decode budget (1, 2, or 3 passes)
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "looped-qwen38-27b",
    "prompt": "Explain continuous depth batching for looped transformers in two concise sentences.",
    "temperature": 0,
    "max_tokens": 64,
    "vllm_xargs": {"rlt_target_loops": 2}
  }'
```

## Verification Summary (1× NVIDIA A100 80GB PCIe, BF16, Eager)

Verified offline with `vllm==0.35.0rc0`, `Qwen/Qwen3.8-27B`, and `Looped-Qwen3.8-27B/v3.1/ckpt_200.safetensors` (`enable_prefix_caching=True`, `enable_chunked_prefill=True`, `async_scheduling=True` on `LoopAsyncScheduler` + `LoopWorker`):

| Check | Setup | Result |
| --- | --- | --- |
| Model & cache footprint | `TP=1`, `gpu_memory_utilization=0.90`, `max_model_len=2048` | `50.56 GiB` weights + `20.30 GiB` KV/GDN cache (`72,265` tokens) |
| Fixed `T=3` greedy parity | 2 prompts × 64 tokens (`T=0`), RLT vs native full-forward | **128/128 exact token match** (`64/64` + `64/64`) |
| Mixed dynamic depths | Concurrent batch with `rlt_target_loops=(1, 2, 3)`, 32 tokens | First token `3/3` exact match; `T=3` arm `32/32` exact match vs native |

## Current Scope & Limitations

- Single-GPU (`tensor_parallel_size == 1`, `pipeline_parallel_size == 1`) text-only inference (`LoopedQwen3_5ForCausalLM`) targeting the `v3.1` (`gated_workspace`, `per_pass_conditioning=True`) adapter checkpoint (`v3.1/ckpt_200.safetensors`).
- Offline-first adapter loading: `VLLM_LOOPED_CKPT` / `looped_qwen.ckpt_path` resolves a local `.safetensors` file or adapter directory containing `v3.1/ckpt_200.safetensors` and never initiates implicit network downloads.
- Pre-folded per-pass gates (`p_idx`, `rem_idx`) are folded for the server's configured `num_passes`; dynamic `rlt_target_loops < num_passes` reuses the pre-folded pass weights up to the requested depth and gates `LoopCD-Hidden` per token.
