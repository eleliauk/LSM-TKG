#!/usr/bin/env bash
# One-click setup script for gitignored baselines (TLogic, RE-GCN) and all 5 TKG datasets
# (ICEWS14, ICEWS18, ICEWS05-15, YAGO, WIKI) + RE-GCN formatted data.
#
# Usage:
#   bash lsm_tkg/scripts/setup_data_and_baselines.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LSM_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$LSM_ROOT/data"
BASE_DIR="$LSM_ROOT/baselines"
REGCN_DATA="$DATA_DIR/regcn_data"

mkdir -p "$DATA_DIR" "$BASE_DIR" "$REGCN_DATA"

echo "=== [1/4] Cloning Official TLogic (AAAI'22) ==="
if [ ! -d "$BASE_DIR/TLogic" ]; then
  git clone --depth 1 https://github.com/liu-yushan/TLogic.git "$BASE_DIR/TLogic"
else
  echo "  -> Already exists: $BASE_DIR/TLogic"
fi

echo "=== [2/4] Cloning Official RE-GCN (SIGIR'21) & Unpacking Data ==="
if [ ! -d "$BASE_DIR/RE-GCN" ]; then
  git clone --depth 1 https://github.com/Lee-zix/RE-GCN.git "$BASE_DIR/RE-GCN"
else
  echo "  -> Already exists: $BASE_DIR/RE-GCN"
fi

if [ -f "$BASE_DIR/RE-GCN/data-release.tar.gz" ] && [ ! -d "$BASE_DIR/RE-GCN/data/YAGO" ]; then
  echo "  -> Unpacking RE-GCN data-release.tar.gz..."
  tar -xzf "$BASE_DIR/RE-GCN/data-release.tar.gz" -C "$BASE_DIR/RE-GCN"
fi

echo "=== [3/4] Populating lsm_tkg/data/ (ICEWS14, ICEWS18, ICEWS05-15, YAGO, WIKI) ==="
for ds in icews14 icews18 icews0515; do
  if [ ! -d "$DATA_DIR/$ds" ] && [ -d "$BASE_DIR/TLogic/data/$ds" ]; then
    cp -r "$BASE_DIR/TLogic/data/$ds" "$DATA_DIR/$ds"
    echo "  -> Copied $ds from TLogic/data/$ds"
  else
    echo "  -> Ready: $DATA_DIR/$ds"
  fi
done

for pair in "YAGO:yago" "WIKI:wiki" "GDELT:gdelt"; do
  SRC_NAME="${pair%%:*}"
  DST_NAME="${pair##*:}"
  if [ ! -d "$DATA_DIR/$DST_NAME" ] && [ -d "$BASE_DIR/RE-GCN/data/$SRC_NAME" ]; then
    cp -r "$BASE_DIR/RE-GCN/data/$SRC_NAME" "$DATA_DIR/$DST_NAME"
    echo "  -> Copied $DST_NAME from RE-GCN/data/$SRC_NAME"
  else
    echo "  -> Ready: $DATA_DIR/$DST_NAME"
  fi
done

echo "=== [4/4] Generating RE-GCN Formatted Datasets & Symlinks ==="
PYTHONPATH="$LSM_ROOT:$LSM_ROOT/core" python3 - <<'PY'
from pathlib import Path
import sys

lsm_root = Path(".").resolve()
# Locate lsm_tkg root robustly
for cand in (lsm_root, lsm_root / "lsm_tkg"):
    if (cand / "core" / "data_loader.py").exists():
        lsm_root = cand
        break
sys.path.insert(0, str(lsm_root / "core"))
from data_loader import ICEWS14Dataset

data_dir = lsm_root / "data"
regcn_data = data_dir / "regcn_data"

for ds_name in ("icews14", "icews18", "icews0515"):
    src = data_dir / ds_name
    out = regcn_data / f"{ds_name}_raw_100pct"
    if not src.exists():
        print(f"  [skip] {src} not found")
        continue
    if (out / "train.txt").exists():
        print(f"  -> Ready: {out}")
        continue
    out.mkdir(parents=True, exist_ok=True)
    ds = ICEWS14Dataset(src)
    (out / "stat.txt").write_text(f"{ds.num_entities}\t{ds.num_relations}\t0\n", encoding="utf-8")
    (out / "entity2id.txt").write_text("".join(f"{n}\t{i}\n" for i, n in sorted(ds.id2ent.items())), encoding="utf-8")
    (out / "relation2id.txt").write_text("".join(f"{n}\t{i}\n" for i, n in sorted(ds.id2rel.items())), encoding="utf-8")
    for split, qs in (("train.txt", ds.train), ("valid.txt", ds.valid), ("test.txt", ds.test)):
        (out / split).write_text("".join(f"{q.s}\t{q.r}\t{q.o}\t{q.t}\t0\n" for q in qs), encoding="utf-8")
    print(f"  -> Built {out} (ent={ds.num_entities}, rel={ds.num_relations})")
PY

mkdir -p "$BASE_DIR/RE-GCN/data"
for name in icews14_raw_100pct icews18_raw_100pct icews0515_raw_100pct; do
  if [ -d "$REGCN_DATA/$name" ]; then
    ln -sfn "$REGCN_DATA/$name" "$BASE_DIR/RE-GCN/data/$name"
  fi
done
[ -d "$DATA_DIR/yago" ] && ln -sfn "$DATA_DIR/yago" "$BASE_DIR/RE-GCN/data/YAGO"
[ -d "$DATA_DIR/wiki" ] && ln -sfn "$DATA_DIR/wiki" "$BASE_DIR/RE-GCN/data/WIKI"

if [ ! -f "$LSM_ROOT/.env" ] && [ -f "$LSM_ROOT/.env.example" ]; then
  echo "  -> Note: Copy lsm_tkg/.env.example to lsm_tkg/.env if running API-based LLMs."
fi

echo ""
echo "=== SETUP COMPLETE ==="
echo "Verified datasets in $DATA_DIR:"
ls -1 "$DATA_DIR"
