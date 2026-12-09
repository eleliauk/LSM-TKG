#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/data/syjdata/tmp
export HF_HOME=/data/syjdata/tmp/hf
export VLLM_CACHE_ROOT=/data/syjdata/tmp/vllm_cache
export XDG_CACHE_HOME=/data/syjdata/tmp/xdg_cache
mkdir -p /data/syjdata/tmp/hf /data/syjdata/tmp/vllm_cache /data/syjdata/tmp/xdg_cache

VLLM_BIN=/data/glddata/qwen-serving/bin/vllm
PY_BIN=/data/glddata/qwen-serving/bin/python
MODEL=/data/glddata/models/Qwen2.5-7B-Instruct-AWQ
PORT=8012
VLLM_PID=""

cleanup() {
  if [ -n "$VLLM_PID" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

READY=0
for attempt in 1 2 3 4 5; do
  echo "[Attempt $attempt] Starting vLLM AWQ on port $PORT..."
  $VLLM_BIN serve "$MODEL" \
    --served-model-name Qwen2.5-7B-Instruct-AWQ \
    --host 127.0.0.1 --port "$PORT" \
    --quantization awq_marlin \
    --dtype half \
    --max-model-len 2048 \
    --max-num-seqs 16 \
    --enforce-eager \
    --gpu-memory-utilization 0.25 \
    > /data/syjdata/lsm_tkg/vllm_server.log 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 60); do
    if curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q Qwen2.5-7B-Instruct-AWQ; then
      echo "vLLM AWQ server READY on attempt $attempt!"
      READY=1
      break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[Attempt $attempt] vLLM exited during startup, retrying in 5s..."
      break
    fi
    sleep 2
  done
  if [ "$READY" -eq 1 ]; then break; fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  echo "Failed to start vLLM after 5 attempts"
  tail -n 20 /data/syjdata/lsm_tkg/vllm_server.log
  exit 1
fi

cd /data/syjdata/lsm_tkg/src
$PY_BIN -u eval_vllm_acl_controls.py \
  --data-dir /data/syjdata/lsm_tkg/data/icews14 \
  --out-dir /data/syjdata/lsm_tkg/runs/acl_controls \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --model Qwen2.5-7B-Instruct-AWQ \
  --max-queries 0 \
  --workers 16
