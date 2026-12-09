#!/usr/bin/env bash
# Single-GPU (RTX 4090) pipeline for Official RE-GCN + LSM-TKG Sidecar on YAGO & WIKI.
# Usage:
#   bash run_regcn_wiki_yago_4090.sh /data/syjdata/RE-GCN /path/to/eval_regcn_sidecar_wiki_yago.py
set -euo pipefail

REGCN_DIR="${1:-/data/syjdata/RE-GCN}"
EVAL_SCRIPT="${2:-$REGCN_DIR/eval_regcn_sidecar_wiki_yago.py}"
PYTHON_BIN="${PYTHON_BIN:-/data/syjdata/venvs/regcn/bin/python}"
GPU="${GPU:-0}"

mkdir -p "$REGCN_DIR/models"
cd "$REGCN_DIR/src"

echo "=== [1/4] Training Official RE-GCN on YAGO (history_len=1, official SIGIR'21 setting) ==="
"$PYTHON_BIN" main.py -d YAGO \
  --train-history-len 1 --test-history-len 1 --dilate-len 1 \
  --lr 0.001 --n-layers 2 --evaluate-every 1 --gpu "$GPU" --n-hidden 200 \
  --self-loop --decoder convtranse --encoder uvrgcn --layer-norm \
  --weight 0.5 --entity-prediction --relation-prediction \
  --angle 10 --discount 1 --task-weight 0.7

YAGO_CKPT=$(ls -t "$REGCN_DIR/models"/YAGO-* | head -n 1)
echo "=== [2/4] Evaluating RE-GCN + LSM-TKG Sidecar on YAGO (ckpt=$YAGO_CKPT) ==="
"$PYTHON_BIN" "$EVAL_SCRIPT" \
  --dataset YAGO --regcn-dir "$REGCN_DIR" --ckpt "$YAGO_CKPT" \
  --history-len 1 --tau-sr 0.5 --hot-window 1 --hot-cap-ratio 0.90 --min-per-subj 3 \
  --evict-mode decay --gpu "$GPU" \
  --out "$REGCN_DIR/regcn_sidecar_yago_report.json"

echo "=== [3/4] Training Official RE-GCN on WIKI (history_len=2, official SIGIR'21 setting) ==="
"$PYTHON_BIN" main.py -d WIKI \
  --train-history-len 2 --test-history-len 2 --dilate-len 1 \
  --lr 0.001 --n-layers 2 --evaluate-every 1 --gpu "$GPU" --n-hidden 200 \
  --self-loop --decoder convtranse --encoder uvrgcn --layer-norm \
  --weight 0.5 --entity-prediction --relation-prediction \
  --angle 10 --discount 1 --task-weight 0.7

WIKI_CKPT=$(ls -t "$REGCN_DIR/models"/WIKI-* | head -n 1)
echo "=== [4/4] Evaluating RE-GCN + LSM-TKG Sidecar on WIKI (ckpt=$WIKI_CKPT) ==="
"$PYTHON_BIN" "$EVAL_SCRIPT" \
  --dataset WIKI --regcn-dir "$REGCN_DIR" --ckpt "$WIKI_CKPT" \
  --history-len 2 --tau-sr 1.0 --hot-window 1 --hot-cap-ratio 0.90 --min-per-subj 3 \
  --evict-mode decay --gpu "$GPU" \
  --out "$REGCN_DIR/regcn_sidecar_wiki_report.json"

echo "ALL DONE! Reports:"
echo "  - $REGCN_DIR/regcn_sidecar_yago_report.json"
echo "  - $REGCN_DIR/regcn_sidecar_wiki_report.json"
