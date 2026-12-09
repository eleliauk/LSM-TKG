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
PORT=8014
VLLM_PID=""

cleanup() {
  if [ -n "$VLLM_PID" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

READY=0
for attempt in 1 2 3; do
  echo "[Attempt $attempt] Starting vLLM AWQ on port $PORT (mem_util=0.80, max_seqs=64)..."
  $VLLM_BIN serve "$MODEL" \
    --served-model-name Qwen2.5-7B-Instruct-AWQ \
    --host 127.0.0.1 --port "$PORT" \
    --quantization awq_marlin \
    --dtype half \
    --max-model-len 2048 \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.80 \
    > /data/syjdata/lsm_tkg/vllm_icews18_0515.log 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 90); do
    if curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q Qwen2.5-7B-Instruct-AWQ; then
      echo "vLLM AWQ server READY on attempt $attempt!"
      READY=1
      break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[Attempt $attempt] vLLM exited during startup, retrying..."
      break
    fi
    sleep 2
  done
  if [ "$READY" -eq 1 ]; then break; fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  echo "Failed to start vLLM"
  tail -n 30 /data/syjdata/lsm_tkg/vllm_icews18_0515.log
  exit 1
fi

cd /data/syjdata/lsm_tkg/src
ARMS="e2e_sw20,e2e_lsm20,iso_raw,iso_twotier_chrono"

echo "=== [Qwen 1/2] ICEWS18 100% Full Test Set ==="
$PY_BIN -u eval_vllm_acl_controls.py \
  --dataset-name icews18 \
  --data-dir /data/syjdata/lsm_tkg/data/icews18 \
  --out-dir /data/syjdata/lsm_tkg/runs/acl_controls_icews18 \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --model Qwen2.5-7B-Instruct-AWQ \
  --arms "$ARMS" \
  --max-queries 0 \
  --workers 64

echo "=== [Qwen 2/2] ICEWS05-15 100% Full Test Set ==="
$PY_BIN -u eval_vllm_acl_controls.py \
  --dataset-name icews0515 \
  --data-dir /data/syjdata/lsm_tkg/data/icews0515 \
  --out-dir /data/syjdata/lsm_tkg/runs/acl_controls_icews0515 \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --model Qwen2.5-7B-Instruct-AWQ \
  --arms "$ARMS" \
  --max-queries 0 \
  --workers 64

echo "ALL QWEN FULL EVALUATIONS DONE!"
