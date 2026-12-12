"""
Exp-1 (Paper 2.2 P0): Unified Full-Lifecycle Single-Protocol Table 3 Replay.
Eliminates cross-protocol mixing completely:
  - EVERY arm runs the EXACT same full-lifecycle daily streaming protocol
    (train + valid + test ingested day-by-day, enforcing cap B daily whenever |L1| > B).
  - Our main method uses a SINGLE unified operating point: adaptive k_min* (twotier_count).
  - Produces from the EXACT same protocol for EVERY arm (including all ablations):
      * Overall MRR / H@1 / H@10
      * Long-Tail MRR (pre-test degree <= 10)
      * P95 query latency (us) & speedup vs raw_unbounded
      * Daily compaction avg time (ms)
      * tracemalloc Steady & Peak Python Heap RAM (MB)
      * End-of-test subject coverage (%)
      * 1,000-resample Paired Bootstrap 95% CI vs coupled-decay and vs sw_online
  - Parallelizes across arms using ProcessPoolExecutor for fast completion.
"""
from __future__ import annotations

import gc
import json
import os
import time
import tracemalloc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import (
    OnlineSlidingWindowBackbone,
    OnlineTwoTierLSMBackbone,
    percentile,
)
from eval_revision_p0_controls import FlexibleTwoTierLSM, paired_bootstrap_ci
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


def _build_model(arm: str, num_entities: int, budget: int | None) -> Any:
    if arm == "raw_unbounded":
        return RecencyBackbone(num_entities)
    if arm == "lsm_folded":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=None, evict_mode="none", hot_window=14)
    assert budget is not None
    if arm == "sw_online":
        return OnlineSlidingWindowBackbone(num_entities, max_raw_edges=budget)
    if arm == "global_decay_online":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=budget, evict_mode="global_decay", hot_window=14)
    if arm == "lsm_no_hot":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=budget, evict_mode="count_hybrid", min_per_subj=3, hot_window=14)
    if arm == "lsm_coupled_decay":
        return FlexibleTwoTierLSM(
            num_entities, max_edges=budget, evict_mode="twotier_decay",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35,
        )
    if arm == "lsm_adaptive":
        return FlexibleTwoTierLSM(
            num_entities, max_edges=budget, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35,
        )
    raise ValueError(f"Unknown arm: {arm}")


def _run_one_arm_worker(payload: Tuple[str, str, str, int | None]) -> Tuple[str, str, Dict[str, Any], List[int]]:
    ds_name, folder, arm, budget = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}

    obj_freq: Counter[int] = Counter(q.o for q in ds.train)
    ordered = [e for e, _ in obj_freq.most_common()]
    seen = set(ordered)
    for e in range(ds.num_entities):
        if e not in seen:
            ordered.append(e)
    fb_order = {e: idx for idx, e in enumerate(ordered)}

    # Pass 1: Zero-overhead timing, accuracy, and daily compaction time (NO tracemalloc)
    gc.collect()
    m = _build_model(arm, ds.num_entities, budget)
    for t, dq in pre_by_t:
        if arm in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
        else:
            m.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    latencies_us: List[float] = []
    evict_total_ms = 0.0
    evict_triggers = 0

    for t, dq in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                tq0 = time.perf_counter_ns()
                qcache[key] = m.score_query(q.s, q.r, t)
                latencies_us.append((time.perf_counter_ns() - tq0) / 1000.0)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)

        if arm == "raw_unbounded":
            m.ingest(dq, update_fallback=False)
        elif arm == "sw_online":
            m.ingest(dq, update_fallback=False)
        else:
            m.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                ev_ms = m.enforce_budget(t)
                if ev_ms > 0.0:
                    evict_total_ms += ev_ms
                    evict_triggers += 1

    end_cov = 100.0 if arm == "raw_unbounded" else m.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    del m
    gc.collect()

    # Pass 2: Full-lifecycle tracemalloc Python heap RAM profile (train+valid+test[:30])
    gc.collect()
    tracemalloc.start()
    m2 = _build_model(arm, ds.num_entities, budget)
    for t, dq in pre_by_t:
        if arm in ("raw_unbounded", "sw_online"):
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m2.enforce_budget(t)
    for t, dq in test_by_t[:30]:
        if arm in ("raw_unbounded", "sw_online"):
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m2.enforce_budget(t)
    gc.collect()
    steady_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()

    mb = 1024.0 * 1024.0
    res = {
        "budget_cap": budget,
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "p50_us": round(percentile(latencies_us, 0.50), 1),
        "p95_us": round(percentile(latencies_us, 0.95), 1),
        "evict_avg_ms": round(evict_total_ms / max(1, evict_triggers), 1),
        "evict_triggers": evict_triggers,
        "steady_heap_mb": round(steady_b / mb, 2),
        "peak_heap_mb": round(peak_b / mb, 2),
        "end_subj_cov_pct": end_cov,
    }
    bkey = "unbounded" if budget is None else str(budget)
    print(
        f"  [{ds_name:10s}][{bkey:9s}][{arm:19s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} "
        f"P95={res['p95_us']:6.1f}us Heap={res['steady_heap_mb']:5.1f}/{res['peak_heap_mb']:5.1f}MB "
        f"cov={res['end_subj_cov_pct']:5.1f}%",
        flush=True,
    )
    return bkey, arm, res, ranks_all


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "paper22_unified_table3_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    report: Dict[str, Any] = {}
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))

    n_workers = min(8, max(1, os.cpu_count() or 4))
    print(f"Running Exp-1 Unified Full-Lifecycle Table 3 with {n_workers} parallel workers...", flush=True)

    for ds_name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        if ds_name in report:
            print(f"Skipping {ds_name} (already in checkpoint)", flush=True)
            continue
        ds = ICEWS14Dataset(root / "data" / folder)
        n_hist = len(ds.train) + len(ds.valid)
        b20 = max(1, int(n_hist * 0.20))
        b5 = max(1, int(n_hist * 0.05))
        del ds
        gc.collect()

        jobs: List[Tuple[str, str, str, int | None]] = [
            (ds_name, folder, "raw_unbounded", None),
            (ds_name, folder, "lsm_folded", None),
        ]
        for b in (b20, b5):
            for arm in ("sw_online", "global_decay_online", "lsm_no_hot", "lsm_coupled_decay", "lsm_adaptive"):
                jobs.append((ds_name, folder, arm, b))

        ds_res: Dict[str, Any] = {
            "pre_test_raw_edges": n_hist,
            "unbounded": {},
            "budgets": {"20%": {"budget_cap": b20, "arms": {}}, "5%": {"budget_cap": b5, "arms": {}}},
        }
        ranks_store: Dict[Tuple[str, str], List[int]] = {}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_one_arm_worker, j) for j in jobs]
            for fut in as_completed(futs):
                bkey, arm, res, r_all = fut.result()
                if bkey == "unbounded":
                    ds_res["unbounded"][arm] = res
                elif int(bkey) == b20:
                    ds_res["budgets"]["20%"]["arms"][arm] = res
                    ranks_store[("20%", arm)] = r_all
                else:
                    ds_res["budgets"]["5%"]["arms"][arm] = res
                    ranks_store[("5%", arm)] = r_all

        for btag in ("20%", "5%"):
            r_lsm = ranks_store[(btag, "lsm_adaptive")]
            ds_res["budgets"][btag]["ci_lsm_minus_coupled_decay"] = paired_bootstrap_ci(
                r_lsm, ranks_store[(btag, "lsm_coupled_decay")]
            )
            ds_res["budgets"][btag]["ci_lsm_minus_sw"] = paired_bootstrap_ci(
                r_lsm, ranks_store[(btag, "sw_online")]
            )
        report[ds_name] = ds_res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  -> Checkpoint saved for {ds_name} -> {out_path}", flush=True)

    report["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEXP-1 UNIFIED TABLE 3 DONE in {report['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
