"""
End-to-end Official TLogic runner for ICEWS18 & ICEWS05-15 on multi-core CPU (24 cores).

For each dataset (icews18, icews0515):
  1. Mines rules via unmodified official `learn.py -l 1 2 3 -n 200 -p 24 -s 12` (skips if rules already exist).
  2. Builds 3 compacted graph variants matching our ICEWS14 TLogic protocol:
       - <ds>_lsm_nat (lossless LSM folding)
       - <ds>_lsm_20  (20% LSM per-subject quota)
       - <ds>_sw_20   (20% sliding window)
  3. Runs unmodified official `apply.py -p 24 -l 1 2 3 -w 0` + `evaluate.py` on all 4 variants.
  4. Saves structured metrics (MRR, Hits@1/3/10, apply_sec, zero_cand_queries) to JSON.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import math
from collections import defaultdict

sys.path.insert(0, "/data/syjdata/lsm_tkg/src")
from data_loader import ICEWS14Dataset
from probe_idea2_compaction import CompactedBackbone


def prune_per_subject(cb: CompactedBackbone, max_sr_edges: int, current_t: int, min_per_subj: int = 2) -> None:
    by_s = defaultdict(list)
    for (s, r), d in cb.sr_state.items():
        for o, (lt, m) in d.items():
            eff = m * math.exp(-(current_t - lt) / cb.tau_sr)
            by_s[s].append((eff, r, o))
    keep = set()
    overflow = []
    for s, lst in by_s.items():
        lst.sort(key=lambda x: -x[0])
        for eff, r, o in lst[:min_per_subj]:
            keep.add((s, r, o))
        for eff, r, o in lst[min_per_subj:]:
            overflow.append((eff, s, r, o))
    rem = max(0, max_sr_edges - len(keep))
    if rem > 0 and overflow:
        overflow.sort(key=lambda x: -x[0])
        for _, s, r, o in overflow[:rem]:
            keep.add((s, r, o))
    new_sr = defaultdict(dict)
    for (s, r), d in cb.sr_state.items():
        for o, val in d.items():
            if (s, r, o) in keep:
                new_sr[(s, r)][o] = val
    cb.sr_state = new_sr


def build_lsm_variant(src_dir: Path, dst_dir: Path, rules_src: Path, out_dst: Path, keep_ratio: float) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("entity2id.json", "relation2id.json", "ts2id.json", "statistics.yaml", "test.txt"):
        shutil.copy2(src_dir / fname, dst_dir / fname)
    shutil.copy2(rules_src, out_dst / rules_src.name)

    ds = ICEWS14Dataset(src_dir)
    # Use exact raw keys from entity2id.json / relation2id.json (NO .strip(), since TLogic Grapher matches verbatim!)
    ent2id_raw = json.loads((src_dir / "entity2id.json").read_text(encoding="utf-8"))
    rel2id_raw = json.loads((src_dir / "relation2id.json").read_text(encoding="utf-8"))
    id2ent_raw = {int(v): str(k) for k, v in ent2id_raw.items()}
    id2rel_raw = {int(v): str(k) for k, v in rel2id_raw.items()}
    ts2id = json.loads((src_dir / "ts2id.json").read_text(encoding="utf-8"))
    id2ts_str = {int(v): str(k) for k, v in ts2id.items()}

    cb = CompactedBackbone(ds.num_entities)
    cb.ingest(ds.train, update_fallback=True)
    cb.ingest(ds.valid, update_fallback=False)
    t_test_start = min(q.t for q in ds.test)
    raw_total = len(ds.train) + len(ds.valid)
    if keep_ratio < 1.0:
        prune_per_subject(cb, int(raw_total * keep_ratio), t_test_start, min_per_subj=2)

    max_train_t = max(q.t for q in ds.train)
    train_lines: List[Tuple[int, str]] = []
    valid_lines: List[Tuple[int, str]] = []
    for (s, r), d in cb.sr_state.items():
        s_name = id2ent_raw[s]
        r_name = id2rel_raw[r]
        for o, (lt, _m) in d.items():
            o_name = id2ent_raw[o]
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
    n_edges = len(train_lines) + len(valid_lines)
    print(f"  [build {dst_dir.name}] raw={raw_total:,} -> {n_edges:,} ({100.0*n_edges/raw_total:.1f}%)", flush=True)
    return n_edges


def build_sw_variant(src_dir: Path, dst_dir: Path, rules_src: Path, out_dst: Path, keep_ratio: float) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("entity2id.json", "relation2id.json", "ts2id.json", "statistics.yaml", "test.txt"):
        shutil.copy2(src_dir / fname, dst_dir / fname)
    shutil.copy2(rules_src, out_dst / rules_src.name)

    train_lines = (src_dir / "train.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    valid_lines = (src_dir / "valid.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    raw_total = len(train_lines) + len(valid_lines)
    keep_n = int(raw_total * keep_ratio)
    if keep_n <= len(valid_lines):
        kept_train = []
        kept_valid = valid_lines[-keep_n:]
    else:
        kept_train = train_lines[-(keep_n - len(valid_lines)):]
        kept_valid = valid_lines
    (dst_dir / "train.txt").write_text("".join(kept_train), encoding="utf-8")
    (dst_dir / "valid.txt").write_text("".join(kept_valid), encoding="utf-8")
    n_edges = len(kept_train) + len(kept_valid)
    print(f"  [build {dst_dir.name}] raw={raw_total:,} -> {n_edges:,} ({100.0*n_edges/raw_total:.1f}%)", flush=True)
    return n_edges


def parse_eval_stdout(txt: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pat, key in [
        (r"Hits@1:\s*([0-9.]+)", "hits@1"),
        (r"Hits@3:\s*([0-9.]+)", "hits@3"),
        (r"Hits@10:\s*([0-9.]+)", "hits@10"),
        (r"MRR:\s*([0-9.]+)", "mrr"),
        (r"No candidates.*?:\s*(\d+)", "zero_cand_queries"),
    ]:
        m = re.search(pat, txt, re.IGNORECASE)
        if m:
            out[key] = int(m.group(1)) if key == "zero_cand_queries" else round(float(m.group(1)), 4)
    return out


def run_cmd(cmd: List[str], cwd: Path) -> Tuple[str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(f"  [ERROR cmd={cmd} rc={p.returncode}]\n{p.stdout[-4000:]}", flush=True)
        raise subprocess.CalledProcessError(p.returncode, cmd, output=p.stdout)
    return p.stdout, round(time.perf_counter() - t0, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tlogic-dir", default="/data/syjdata/TLogic")
    ap.add_argument("--python-bin", default="/data/syjdata/venvs/regcn/bin/python")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--datasets", default="icews18,icews0515")
    ap.add_argument("--skip-raw", action="store_true", help="Skip raw_100pct (avoid OOM on 419k-edge graphs)")
    ap.add_argument("--out", default="/data/syjdata/TLogic/tlogic_icews18_0515_report.json")
    args = ap.parse_args()

    tlogic_dir = Path(args.tlogic_dir)
    mycode = tlogic_dir / "mycode"
    out_path = Path(args.out)
    report: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for ds_name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        print(f"\n{'='*72}\nTLogic Full Evaluation: {ds_name} ({args.procs} CPU cores)\n{'='*72}", flush=True)
        src_dir = tlogic_dir / "data" / ds_name
        out_dir = tlogic_dir / "output" / ds_name
        out_dir.mkdir(parents=True, exist_ok=True)

        existing_rules = sorted(out_dir.glob("*_rules.json"))
        if existing_rules:
            rules_path = existing_rules[-1]
            learn_sec = 0.0
            print(f"  Using existing rules: {rules_path.name}", flush=True)
        else:
            print(f"  [1/3] Mining rules via official learn.py...", flush=True)
            _, learn_sec = run_cmd(
                [args.python_bin, "learn.py", "-d", ds_name, "-l", "1", "2", "3", "-n", "200", "-p", str(args.procs), "-s", "12"],
                cwd=mycode,
            )
            rules_path = sorted(out_dir.glob("*_rules.json"))[-1]
            print(f"  Mined {rules_path.name} in {learn_sec:.1f}s", flush=True)

        print(f"  [2/3] Building compacted graph variants...", flush=True)
        raw_edges = len((src_dir / "train.txt").read_text(encoding="utf-8").splitlines()) + len(
            (src_dir / "valid.txt").read_text(encoding="utf-8").splitlines()
        )
        n_nat = build_lsm_variant(src_dir, tlogic_dir / "data" / f"{ds_name}_lsm_nat", rules_path, tlogic_dir / "output" / f"{ds_name}_lsm_nat", 1.0)
        n_lsm20 = build_lsm_variant(src_dir, tlogic_dir / "data" / f"{ds_name}_lsm_20", rules_path, tlogic_dir / "output" / f"{ds_name}_lsm_20", 0.20)
        n_sw20 = build_sw_variant(src_dir, tlogic_dir / "data" / f"{ds_name}_sw_20", rules_path, tlogic_dir / "output" / f"{ds_name}_sw_20", 0.20)

        variants = [
            ("lsm_20pct", f"{ds_name}_lsm_20", n_lsm20),
            ("sw_20pct", f"{ds_name}_sw_20", n_sw20),
            ("lsm_natural", f"{ds_name}_lsm_nat", n_nat),
        ]
        if not args.skip_raw:
            variants.append(("raw_100pct", ds_name, raw_edges))

        ds_res: Dict[str, Any] = report.get(ds_name, {"learn_sec": learn_sec, "raw_edges": raw_edges, "variants": {}})
        for vlabel, vname, n_edges in variants:
            if vlabel in ds_res["variants"]:
                print(f"  [skip {vlabel}] already done.", flush=True)
                continue
            print(f"  [3/3] Running official apply.py + evaluate.py on {vname} ({n_edges:,} edges)...", flush=True)
            v_out = tlogic_dir / "output" / vname
            # Official TLogic AAAI'22 windows from mycode/run.txt: icews18=-w 200, icews0515=-w 1000
            win_val = "200" if ds_name == "icews18" else ("1000" if ds_name == "icews0515" else "0")
            _, apply_sec = run_cmd(
                [args.python_bin, "apply.py", "-d", vname, "-r", rules_path.name, "-l", "1", "2", "3", "-w", win_val, "-p", str(args.procs)],
                cwd=mycode,
            )
            cands_file = sorted(v_out.glob("*_cands_*.json"))[-1]
            eval_out, eval_sec = run_cmd(
                [args.python_bin, "evaluate.py", "-d", vname, "-c", cands_file.name],
                cwd=mycode,
            )
            metrics = parse_eval_stdout(eval_out)
            # Count exact zero-candidate queries from cands JSON if not in stdout
            if "zero_cand_queries" not in metrics:
                cands_obj = json.loads(cands_file.read_text(encoding="utf-8"))
                metrics["zero_cand_queries"] = sum(1 for v in cands_obj.values() if not v)
            metrics["active_edges"] = n_edges
            metrics["retention_pct"] = round(100.0 * n_edges / raw_edges, 1)
            metrics["apply_sec"] = apply_sec
            metrics["eval_sec"] = eval_sec
            ds_res["variants"][vlabel] = metrics
            report[ds_name] = ds_res
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"    [{vlabel:12s}] MRR={metrics.get('mrr')} | H@1={metrics.get('hits@1')} | "
                f"H@10={metrics.get('hits@10')} | apply={apply_sec:.1f}s | zero_cand={metrics.get('zero_cand_queries')}",
                flush=True,
            )

    print(f"\nALL TLOGIC DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
