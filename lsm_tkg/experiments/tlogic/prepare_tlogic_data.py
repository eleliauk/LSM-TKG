"""Generate LSM-TKG compacted dataset folders for 100% unmodified official TLogic apply.py + evaluate.py."""
from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import sys
sys.path.insert(0, "/Users/shanyujia/code/thesis/mvp/src")
from data_loader import ICEWS14Dataset
from probe_idea2_compaction import CompactedBackbone
from probe_idea2_twotier_lsm import prune_per_subject


def build_variant(src_dir: Path, dst_dir: Path, rules_src: Path, out_dst: Path, keep_ratio: float) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("entity2id.json", "relation2id.json", "ts2id.json", "statistics.yaml", "test.txt"):
        shutil.copy2(src_dir / fname, dst_dir / fname)
    shutil.copy2(rules_src, out_dst / rules_src.name)

    ds = ICEWS14Dataset(src_dir)
    ts2id = json.loads((src_dir / "ts2id.json").read_text(encoding="utf-8"))
    id2ts_str = {int(v): str(k) for k, v in ts2id.items()}

    # Compact train + valid using LSM-TKG (each unique (s, r, o) kept at its latest timestamp last_t!)
    cb = CompactedBackbone(ds.num_entities)
    cb.ingest(ds.train, update_fallback=True)
    cb.ingest(ds.valid, update_fallback=False)
    t_test_start = min(q.t for q in ds.test)
    raw_total = len(ds.train) + len(ds.valid)
    if keep_ratio < 1.0:
        prune_per_subject(cb, int(raw_total * keep_ratio), t_test_start, min_per_subj=2)

    # Split compacted edges back into train.txt (t <= max_train_t) and valid.txt (t > max_train_t)
    max_train_t = max(q.t for q in ds.train)
    train_lines: List[Tuple[int, str]] = []
    valid_lines: List[Tuple[int, str]] = []
    for (s, r), d in cb.sr_state.items():
        s_name = ds.id2ent[s]
        r_name = ds.id2rel[r]
        for o, (lt, _m) in d.items():
            o_name = ds.id2ent[o]
            ts_str = id2ts_str[lt]
            line = f"{s_name}\t{r_name}\t{o_name}\t{ts_str}\n"
            if lt <= max_train_t:
                train_lines.append((lt, line))
            else:
                valid_lines.append((lt, line))

    train_lines.sort(key=lambda x: x[0])
    valid_lines.sort(key=lambda x: x[0])
    (dst_dir / "train.txt").write_text("".join(l for _, l in train_lines), encoding="utf-8")
    (dst_dir / "valid.txt").write_text("".join(l for _, l in valid_lines), encoding="utf-8")
    print(
        f"[{dst_dir.name}] raw={raw_total} -> compacted={len(train_lines)+len(valid_lines)} "
        f"({100.0*(len(train_lines)+len(valid_lines))/raw_total:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    tlogic_root = Path("/Users/shanyujia/code/thesis/mvp/baselines/TLogic")
    src = tlogic_root / "data" / "icews14"
    rules = sorted((tlogic_root / "output" / "icews14").glob("*_rules.json"))[-1]
    build_variant(src, tlogic_root / "data" / "icews14_lsm_nat", rules, tlogic_root / "output" / "icews14_lsm_nat", 1.0)
    build_variant(src, tlogic_root / "data" / "icews14_lsm_20", rules, tlogic_root / "output" / "icews14_lsm_20", 0.20)
