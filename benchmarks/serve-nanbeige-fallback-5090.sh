#!/bin/bash
# Arm C: stock vLLM 0.35.0rc0 transformers backend = RFC #236 Group A baseline. GPU5:8007.
# VLLM_PLUGINS="" blocks the 'rlt' general plugin -> Nanbeige arch unregistered -> transformers fallback.
# --enforce-eager matches Arm B (plugin) execution mode (plugin has no cudagraph path for Nanbeige).
BASE=/workspace/wym
VENV=$BASE/venvs/rlt-armB
MODEL=$BASE/models/Nanbeige4.2-3B
LOG=$BASE/logs/serve_v2_C.log
export TMPDIR=$BASE/tmp XDG_CACHE_HOME=$BASE/cache
export FLASHINFER_WORKSPACE_BASE=$BASE/cache TRITON_CACHE_DIR=$BASE/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$BASE/cache/inductor
export CUDA_VISIBLE_DEVICES=5
export VLLM_PLUGINS=
export LD_LIBRARY_PATH=$BASE/cuda129/lib64:$BASE/cuda13/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
setsid nohup $VENV/bin/vllm serve "$MODEL"   --served-model-name nanbeige --trust-remote-code   --dtype bfloat16 --max-model-len 32768 --enforce-eager   --port 8007 > $LOG 2>&1 < /dev/null &
echo C_PID=$!
