"""
Paper 2.3 P0 Experiment: Official TLogic Deduplicated Sliding Window (20% Dedup-SW) Baseline
across ICEWS14 (w=0), ICEWS18 (w=200), and ICEWS05-15 (w=1000) on 8 CPU cores,
matching Table 4's exact official TLogic protocol and active edge budget (20% of raw edges).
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


def build_dedup_sw_variant(
    src_dir: Path, dst_dir: Path, rules_src: Path, out_dst: Path, keep_ratio: float = 0.20
) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("entity2id.json", "relation2id.json", "ts2id.json", "statistics.yaml", "test.txt"):
        shutil.copy2(src_dir / fname, dst_dir / fname)
    shutil.copy2(rules_src, out_dst / rules_src.name)

    ts2id = json.loads((src_dir / "ts2id.json").read_text(encoding="utf-8"))
    train_lines = (src_dir / "train.txt").read_text(encoding="utf-8").splitlines()
    valid_lines = (src_dir / "valid.txt").read_text(encoding="utf-8").splitlines()
    raw_total = len(train_lines) + len(valid_lines)
    keep_n = int(raw_total * keep_ratio)

    # Deduplicate (s, r, o) keeping latest timestamp (preserving verbatim raw entity/relation strings!)
    latest: Dict[Tuple[str, str, str], Tuple[int, int, str, bool]] = {}
    seq = 0
    max_train_t = -1
    for line in train_lines:
        if not line.strip():
            continue
        parts = line.split("\t")
        s_raw, r_raw, o_raw, t_raw = parts[0], parts[1], parts[2], parts[3].strip()
        tid = int(ts2id[t_raw])
        if tid > max_train_t:
            max_train_t = tid
        latest[(s_raw, r_raw, o_raw)] = (tid, seq, f"{s_raw}\t{r_raw}\t{o_raw}\t{t_raw}\n", True)
        seq += 1

    for line in valid_lines:
        if not line.strip():
            continue
        parts = line.split("\t")
        s_raw, r_raw, o_raw, t_raw = parts[0], parts[1], parts[2], parts[3].strip()
        tid = int(ts2id[t_raw])
        latest[(s_raw, r_raw, o_raw)] = (tid, seq, f"{s_raw}\t{r_raw}\t{o_raw}\t{t_raw}\n", False)
        seq += 1

    # Keep most recent keep_n unique edges by (tid, seq) descending
    items = sorted(latest.values(), key=lambda x: (x[0], x[1]), reverse=True)[:keep_n]
    kept_train: List[Tuple[int, str]] = []
    kept_valid: List[Tuple[int, str]] = []
    for tid, _seq, ln, _is_tr in items:
        if tid <= max_train_t:
            kept_train.append((tid, ln))
        else:
            kept_valid.append((tid, ln))

    kept_train.sort(key=lambda x: x[0])
    kept_valid.sort(key=lambda x: x[0])
    (dst_dir / "train.txt").write_text("".join(ln for _, ln in kept_train), encoding="utf-8")
    (dst_dir / "valid.txt").write_text("".join(ln for _, ln in kept_valid), encoding="utf-8")
    n_edges = len(kept_train) + len(kept_valid)
    print(f"  [build {dst_dir.name}] raw={raw_total:,} -> unique_kept={n_edges:,} ({100.0*n_edges/raw_total:.1f}%)", flush=True)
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
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--datasets", default="icews14,icews18,icews0515")
    ap.add_argument("--out", default="/data/syjdata/lsm_tkg_v23/results/tlogic/v23_tlogic_dedup_sw_report.json")
    args = ap.parse_args()

    tlogic_dir = Path(args.tlogic_dir)
    mycode = tlogic_dir / "mycode"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for ds_name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        if ds_name in report:
            print(f"[skip] {ds_name} already in {out_path}", flush=True)
            continue
        print(f"\n{'='*72}\nTLogic Dedup-SW 20%: {ds_name} ({args.procs} CPU cores)\n{'='*72}", flush=True)
        src_dir = tlogic_dir / "data" / ds_name
        out_dir = tlogic_dir / "output" / ds_name
        existing_rules = sorted(out_dir.glob("*_rules.json"))
        if not existing_rules:
            raise FileNotFoundError(f"No existing rules in {out_dir}")
        rules_path = existing_rules[-1]
        print(f"  Using existing rules: {rules_path.name}", flush=True)

        vname = f"{ds_name}_dedup_sw_20"
        v_dst = tlogic_dir / "data" / vname
        v_out = tlogic_dir / "output" / vname
        n_edges = build_dedup_sw_variant(src_dir, v_dst, rules_path, v_out, keep_ratio=0.20)

        win_val = "200" if ds_name == "icews18" else ("1000" if ds_name == "icews0515" else "0")
        print(f"  Running apply.py -d {vname} -w {win_val} -p {args.procs} ...", flush=True)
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
        if "zero_cand_queries" not in metrics:
            cands_obj = json.loads(cands_file.read_text(encoding="utf-8"))
            metrics["zero_cand_queries"] = sum(1 for v in cands_obj.values() if not v)
        metrics["active_edges"] = n_edges
        metrics["apply_sec"] = apply_sec
        metrics["eval_sec"] = eval_sec
        report[ds_name] = metrics
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"  [{ds_name}][dedup_sw_20] MRR={metrics.get('mrr')} H@1={metrics.get('hits@1')} "
            f"H@10={metrics.get('hits@10')} apply={apply_sec:.1f}s zero_cand={metrics.get('zero_cand_queries')}",
            flush=True,
        )

    print(f"\nALL TLOGIC DEDUP-SW DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
