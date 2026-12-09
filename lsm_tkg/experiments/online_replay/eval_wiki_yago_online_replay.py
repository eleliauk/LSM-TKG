"""
Strict Zero-Leakage Tau Calibration (Valid-Only) + Online Fixed-Budget Replay on WIKI & YAGO.

Reuses the exact OnlineSlidingWindowBackbone and OnlineTwoTierLSMBackbone implementations from
eval_online_bounded_replay.py, adding:
  1. Valid-only timescale calibration (tau_sr in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
     tau_s = tau_inv = tau_sr * 2/3) to align with WIKI/YAGO's 1-step = 1-year granularity.
  2. Strict online fixed-budget replay on 100% full test sets across budgets that exercise
     lossy eviction (5%, 2%, 1% of pre-test raw edges).
"""
from __future__ import annotations

import gc
import json
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import (
    OnlineSlidingWindowBackbone,
    OnlineTwoTierLSMBackbone,
    percentile,
)
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


def calibrate_tau_on_valid(
    ds: ICEWS14Dataset,
    tau_grid: List[float],
) -> Tuple[float, Dict[str, Any]]:
    """Strict zero-leakage tau selection on valid split only (train -> online valid replay)."""
    valid_by_t = ds.group_by_time(ds.valid)
    filter_idx = build_time_filter_index(ds.valid)
    grid_res: Dict[str, Any] = {}
    best_tau = tau_grid[0]
    best_mrr = -1.0

    for tau in tau_grid:
        tau_s = tau * (20.0 / 30.0)
        model = OnlineTwoTierLSMBackbone(
            ds.num_entities,
            max_edges=None,
            evict_mode="none",
            hot_window=1,
            tau_sr=tau,
            tau_s=tau_s,
            tau_inv=tau_s,
        )
        model.ingest_raw(ds.train, update_fallback=True)
        ranks: List[int] = []
        for t, day_quads in valid_by_t:
            qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
            for q in day_quads:
                key = (q.s, q.r)
                if key not in qcache:
                    qcache[key] = model.score_query(q.s, q.r, t)
                ranks.append(
                    compute_filtered_rank(
                        qcache[key], q.o, filter_idx[(q.s, q.r, t)], model.fallback_order
                    )
                )
            model.ingest_raw(day_quads, update_fallback=False)
        s = summarize_ranks(ranks)
        grid_res[str(tau)] = {
            "mrr": round(s["mrr"], 4),
            "hits@1": round(s["hits@1"], 4),
            "hits@3": round(s["hits@3"], 4),
            "hits@10": round(s["hits@10"], 4),
        }
        print(
            f"    [valid tau={tau:5.2f}] MRR={s['mrr']:.4f} | H@1={s['hits@1']:.4f} | H@10={s['hits@10']:.4f}",
            flush=True,
        )
        if s["mrr"] > best_mrr:
            best_mrr = s["mrr"]
            best_tau = tau

    return best_tau, grid_res


def measure_ram_profile(
    arm_name: str,
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    budget: int | None,
    evict_mode: str,
    tau_sr: float,
    tau_s: float,
    hot_window: int,
) -> Dict[str, float]:
    gc.collect()
    tracemalloc.start()
    t_test_start = min(q.t for q in ds.test)

    if arm_name == "raw_unbounded":
        m: Any = RecencyBackbone(ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
        m.ingest(ds.train, update_fallback=True)
        m.ingest(ds.valid, update_fallback=False)
    elif arm_name == "sw_online":
        assert budget is not None
        m = OnlineSlidingWindowBackbone(
            ds.num_entities, max_raw_edges=budget, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s
        )
        m.ingest(ds.train, update_fallback=True)
        m.ingest(ds.valid, update_fallback=False)
    else:
        m = OnlineTwoTierLSMBackbone(
            ds.num_entities,
            max_edges=budget,
            evict_mode=evict_mode,
            min_per_subj=3,
            hot_window=hot_window,
            tau_sr=tau_sr,
            tau_s=tau_s,
            tau_inv=tau_s,
        )
        m.ingest_raw(ds.train, update_fallback=True)
        m.ingest_raw(ds.valid, update_fallback=False)
        m.enforce_budget(t_test_start)

    gc.collect()
    start_ram_b, _ = tracemalloc.get_traced_memory()

    for t, day_quads in test_by_t[:30]:
        if arm_name in ("raw_unbounded", "sw_online"):
            m.ingest(day_quads, update_fallback=False)
        else:
            m.ingest_raw(day_quads, update_fallback=False)
            m.enforce_budget(t)

    gc.collect()
    end_ram_b, peak_ram_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m
    gc.collect()
    mb = 1024.0 * 1024.0
    return {
        "start_ram_mb": round(start_ram_b / mb, 2),
        "end_ram_mb": round(end_ram_b / mb, 2),
        "peak_ram_mb": round(peak_ram_b / mb, 2),
    }


def run_single_arm(
    arm_name: str,
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_subjects: Set[int],
    all_hist_subjects: Set[int],
    budget: int | None,
    evict_mode: str,
    tau_sr: float,
    tau_s: float,
    hot_window: int,
) -> Dict[str, Any]:
    gc.collect()
    t_test_start = min(q.t for q in ds.test)
    t_write0 = time.perf_counter()

    if arm_name == "raw_unbounded":
        model: Any = RecencyBackbone(ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
        model.ingest(ds.train, update_fallback=True)
        model.ingest(ds.valid, update_fallback=False)
        pre_prune_ms = 0.0
    elif arm_name == "sw_online":
        assert budget is not None
        model = OnlineSlidingWindowBackbone(
            ds.num_entities, max_raw_edges=budget, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s
        )
        model.ingest(ds.train, update_fallback=True)
        model.ingest(ds.valid, update_fallback=False)
        pre_prune_ms = 0.0
    else:
        model = OnlineTwoTierLSMBackbone(
            ds.num_entities,
            max_edges=budget,
            evict_mode=evict_mode,
            min_per_subj=3,
            hot_window=hot_window,
            tau_sr=tau_sr,
            tau_s=tau_s,
            tau_inv=tau_s,
        )
        model.ingest_raw(ds.train, update_fallback=True)
        model.ingest_raw(ds.valid, update_fallback=False)
        pre_prune_ms = model.enforce_budget(t_test_start)

    pre_ingest_s = time.perf_counter() - t_write0

    if arm_name == "raw_unbounded":
        start_cov = 100.0
        start_sr = len(ds.train) + len(ds.valid)
    elif arm_name == "sw_online":
        start_cov = model.subject_coverage(all_hist_subjects)
        start_sr = model.active_edges()
    else:
        start_cov = model.subject_coverage(all_hist_subjects)
        start_sr = model._sr_count

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    latencies_us: List[float] = []
    daily_evict_ms_total = 0.0
    evict_triggers = 0
    max_primary = start_sr
    end_primary = start_sr

    for t, day_quads in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in day_quads:
            key = (q.s, q.r)
            if key not in qcache:
                tq0 = time.perf_counter_ns()
                qcache[key] = model.score_query(q.s, q.r, t)
                latencies_us.append((time.perf_counter_ns() - tq0) / 1000.0)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], model.fallback_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)

        if arm_name == "raw_unbounded":
            model.ingest(day_quads, update_fallback=False)
            cur_primary = sum(len(ts) for d in model.sr_hist.values() for ts in d.values())
        elif arm_name == "sw_online":
            ev_ms = model.ingest(day_quads, update_fallback=False)
            cur_primary = model.active_edges()
        else:
            model.ingest_raw(day_quads, update_fallback=False)
            ev_ms = model.enforce_budget(t)
            if ev_ms > 0.0:
                evict_triggers += 1
                daily_evict_ms_total += ev_ms
            cur_primary = model._sr_count

        end_primary = cur_primary
        if cur_primary > max_primary:
            max_primary = cur_primary

    end_cov = 100.0 if arm_name == "raw_unbounded" else model.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)

    del model
    gc.collect()

    ram = measure_ram_profile(arm_name, ds, test_by_t, budget, evict_mode, tau_sr, tau_s, hot_window)

    return {
        "budget_cap": budget,
        "start_primary_edges": start_sr,
        "end_primary_edges": end_primary,
        "max_primary_edges": max_primary,
        "start_subj_cov_pct": start_cov,
        "end_subj_cov_pct": end_cov,
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@3": round(s_all["hits@3"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_count": len(ranks_tail),
        "tail_mrr": round(s_tail["mrr"], 4),
        "tail_hits@1": round(s_tail["hits@1"], 4),
        "tail_hits@10": round(s_tail["hits@10"], 4),
        "p50_us": round(percentile(latencies_us, 0.50), 1),
        "p95_us": round(percentile(latencies_us, 0.95), 1),
        "start_ram_mb": ram["start_ram_mb"],
        "end_ram_mb": ram["end_ram_mb"],
        "peak_ram_mb": ram["peak_ram_mb"],
        "pre_ingest_s": round(pre_ingest_s, 3),
        "pre_prune_ms": round(pre_prune_ms, 1),
        "online_evict_triggers": evict_triggers,
        "online_evict_avg_ms": round(daily_evict_ms_total / max(1, evict_triggers), 1),
    }


def run_dataset(name: str, data_dir: Path) -> Dict[str, Any]:
    print(f"\n{'='*76}\nRunning Valid-Calibrated Strict Online Replay: {name}\n{'='*76}", flush=True)
    ds = ICEWS14Dataset(data_dir)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    n_hist = len(hist)
    uniq_sro = len({(q.s, q.r, q.o) for q in hist})
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    print(
        f"  pre-test={n_hist:,} (unique sro={uniq_sro:,}, {100.0*uniq_sro/n_hist:.1f}%), "
        f"test={len(ds.test):,}, test_steps={len(test_by_t)}, "
        f"subjects={len(all_hist_subjects):,}, tail_subjs(deg<=10)={len(tail_subjects):,}",
        flush=True,
    )

    print("  --- Step 1: Valid-only tau calibration ---", flush=True)
    tau_grid = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    best_tau, valid_grid = calibrate_tau_on_valid(ds, tau_grid)
    tau_s = best_tau * (20.0 / 30.0)
    hot_window = max(1, min(3, int(round(best_tau))))
    print(f"  => Selected on valid: tau_sr={best_tau}, tau_s={tau_s:.3f}, hot_window={hot_window}", flush=True)

    res: Dict[str, Any] = {
        "pre_test_raw_edges": n_hist,
        "pre_test_unique_sro": uniq_sro,
        "natural_compaction_pct": round(100.0 * uniq_sro / n_hist, 2),
        "test_facts": len(ds.test),
        "test_steps": len(test_by_t),
        "pre_test_subjects": len(all_hist_subjects),
        "tail_subjects_deg_le_10": len(tail_subjects),
        "valid_tau_calibration": valid_grid,
        "selected_tau_sr": best_tau,
        "selected_tau_s": round(tau_s, 4),
        "selected_hot_window": hot_window,
        "uncalibrated_tau30_ref": {},
        "unbounded": {},
        "budgets": {},
    }

    # Uncalibrated tau=30 reference on test
    ref30 = run_single_arm(
        "lsm_natural", ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
        None, "none", tau_sr=30.0, tau_s=20.0, hot_window=14,
    )
    res["uncalibrated_tau30_ref"] = ref30
    print(
        f"  [ref tau=30 lsm_natural  ] MRR={ref30['mrr']:.4f} | H@1={ref30['hits@1']:.4f} | "
        f"Tail={ref30['tail_mrr']:.4f} | P95={ref30['p95_us']:5.1f}us",
        flush=True,
    )

    print(f"  --- Step 2: Test Unbounded (calibrated tau={best_tau}) ---", flush=True)
    for arm, mode in [("raw_unbounded", "none"), ("lsm_natural", "none")]:
        r = run_single_arm(
            arm, ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
            None, mode, tau_sr=best_tau, tau_s=tau_s, hot_window=hot_window,
        )
        res["unbounded"][arm] = r
        print(
            f"  [{arm:24s}] MRR={r['mrr']:.4f} | H@1={r['hits@1']:.4f} | H@10={r['hits@10']:.4f} | "
            f"Tail={r['tail_mrr']:.4f} | P95={r['p95_us']:5.1f}us | "
            f"RAM(end/pk)={r['end_ram_mb']:5.1f}/{r['peak_ram_mb']:5.1f}MB | edges={r['end_primary_edges']:,}",
            flush=True,
        )

    for pct in (0.05, 0.02, 0.01):
        bkey = f"{int(pct * 100)}%"
        B = max(1, int(n_hist * pct))
        res["budgets"][bkey] = {
            "budget_cap": B,
            "pct_of_unique_sro": round(100.0 * B / uniq_sro, 1),
            "arms": {},
        }
        print(
            f"  --- Step 3: Budget {bkey} (strict cap B={B:,} = {100.0*B/uniq_sro:.1f}% of unique edges) ---",
            flush=True,
        )
        arm_specs = [
            ("sw_online", "sw"),
            ("global_decay_online", "global_decay"),
            ("twotier_decay_online", "twotier_decay"),
            ("twotier_count_online", "twotier_count"),
        ]
        for arm, mode in arm_specs:
            r = run_single_arm(
                arm, ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
                B, mode, tau_sr=best_tau, tau_s=tau_s, hot_window=hot_window,
            )
            res["budgets"][bkey]["arms"][arm] = r
            print(
                f"  [{arm:24s}] MRR={r['mrr']:.4f} | H@1={r['hits@1']:.4f} | H@10={r['hits@10']:.4f} | "
                f"Tail={r['tail_mrr']:.4f} | P95={r['p95_us']:5.1f}us | "
                f"RAM={r['end_ram_mb']:5.1f}/{r['peak_ram_mb']:5.1f}MB | "
                f"cov={r['start_subj_cov_pct']:5.1f}%->{r['end_subj_cov_pct']:5.1f}% | maxE={r['max_primary_edges']:,}",
                flush=True,
            )

    return res


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "wiki_yago_online_replay_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {}
    for name, folder in [("YAGO", "yago"), ("WIKI", "wiki")]:
        report[name] = run_dataset(name, root / "data" / folder)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nALL DONE in {time.perf_counter() - t0:.1f}s! Report saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
