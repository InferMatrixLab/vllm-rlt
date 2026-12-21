#!/bin/bash
# Arm C: stock vLLM 0.35.0rc0 transformers backend (no vllm_rlt plugin), GPU0:8003.
# VLLM_PLUGINS="" blocks the 'rlt' general plugin -> Nanbeige arch unregistered -> transformers fallback.
export VLLM_PLUGINS=
setsid nohup ~/venvs/vllm/bin/vllm serve ~/models/Nanbeige4.2-3B   --served-model-name nanbeige --trust-remote-code --dtype bfloat16   --max-model-len 32768 --max-num-seqs 256 --gpu-memory-utilization 0.3   --attention-backend TRITON_ATTN --enforce-eager --port 8003   > ~/logs/serve_fallback.log 2>&1 < /dev/null &
echo C_PID=$!
