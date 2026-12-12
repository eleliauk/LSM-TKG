"""
Paper 2.4 P0 Reviewer Fixes (Pure CPU, Multi-Core, same 32-core server as Table A1):
  Part 1: Zero-leakage Valid-Only Event-Regime cold_key Calibration (C_total vs M_fast
          on valid split for ICEWS14, ICEWS18, ICEWS05-15, GDELT @ 5% budget).
  Part 2: YAGO (2%), WIKI (1%), GDELT (5%) In-Place Peak Python Heap (tracemalloc)
          & Test-Phase E2E Wall-Time (Raw Unbounded vs DynaMem In-Place) to eliminate
          all '—' cells in Main Table 1.
  Part 3: High-Watermark Lazy Compaction (1.05B -> B, 1.10B -> B) on ICEWS14/18/05-15
          at 20% budget, measuring All/Tail MRR, P95 latency, Test E2E Wall-Time, and
          Peak Python Heap.
"""
from __future__ import annotations

import gc
import json
import sys
import time
import tracemalloc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "online_replay"))
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "src"))

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import percentile
from eval_v23_p0_unified_suite import InPlaceFlexibleTwoTierLSM, _build_fallback_order
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


class AlignedInPlaceDynaMem(InPlaceFlexibleTwoTierLSM):
    """
    In-place DynaMem matching Paper 2.3/2.4 exact auxiliary index policy
    (alpha_aux=0.35, k_min_aux=3, synchronized cold_key) plus optional
    high-watermark lazy compaction trigger (hwm_ratio >= 1.0).
    """

    def __init__(
        self,
        *args: Any,
        hwm_ratio: float = 1.0,
        aux_hot_cap_ratio: float = 0.35,
        aux_min_per_subj: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.hwm_ratio = hwm_ratio
        self.aux_hot_cap_ratio = aux_hot_cap_ratio
        self.aux_min_per_subj = aux_min_per_subj

    def enforce_budget(self, current_t: int) -> float:
        B = self.max_edges
        if B is None:
            return 0.0
        trigger = int(B * self.hwm_ratio)
        if self._sr_count <= trigger and self._s_count <= trigger and self._o_count <= trigger:
            return 0.0
        t0 = time.perf_counter()
        if self._sr_count > trigger:
            self._prune_sr(current_t)
        # Auxiliary indices use aligned fixed (alpha_aux=0.35, k_min_aux=3) with synced cold_key
        saved_alpha = self.hot_cap_ratio
        saved_kmin = self.min_per_subj
        saved_adapt = self.adaptive_kmin
        self.hot_cap_ratio = self.aux_hot_cap_ratio
        self.min_per_subj = self.aux_min_per_subj
        self.adaptive_kmin = False
        try:
            if self._s_count > trigger:
                self._s_count = self._prune_aux_inplace(
                    self.s_state, self.s_wmass, self._s_count, self.tau_s, current_t
                )
            if self._o_count > trigger:
                self._o_count = self._prune_aux_inplace(
                    self.o_state, self.o_wmass, self._o_count, self.tau_inv, current_t
                )
        finally:
            self.hot_cap_ratio = saved_alpha
            self.min_per_subj = saved_kmin
            self.adaptive_kmin = saved_adapt
        return (time.perf_counter() - t0) * 1000.0


# =============================================================================
# Part 1: Valid-Only Event-Regime cold_key Calibration
# =============================================================================

def _worker_valid_cold_key(payload: Tuple[str, str, float, int, float]) -> Tuple[str, Dict[str, Any]]:
    ds_name, folder, tau_sr, hot_window, budget_ratio = payload
    ds = ICEWS14Dataset(ROOT / "data" / folder)
    train_by_t = ds.group_by_time(ds.train)
    valid_by_t = ds.group_by_time(ds.valid)
    filter_idx = build_time_filter_index(ds.valid)
    fb_order = _build_fallback_order(ds)

    budget = max(1, int(len(ds.train) * budget_ratio))
    tau_s = tau_sr * (2.0 / 3.0)
    out: Dict[str, Any] = {"valid_budget": budget, "valid_facts": len(ds.valid), "arms": {}}
    for ck in ("count", "decay"):
        gc.collect()
        m = AlignedInPlaceDynaMem(
            ds.num_entities,
            tau_sr=tau_sr,
            tau_s=tau_s,
            tau_inv=tau_s,
            max_edges=budget,
            evict_mode="twotier_count" if ck == "count" else "twotier_decay",
            min_per_subj=3,
            adaptive_kmin=True,
            hot_window=hot_window,
            hot_cap_ratio=0.35,
            cold_key=ck,
        )
        for t, dq in train_by_t:
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        m.fallback_order = fb_order
        ranks: List[int] = []
        for t, dq in valid_by_t:
            qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
            for q in dq:
                key = (q.s, q.r)
                if key not in qcache:
                    qcache[key] = m.score_query(q.s, q.r, t)
                ranks.append(compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order))
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        s = summarize_ranks(ranks)
        out["arms"][ck] = {"valid_mrr": round(s["mrr"], 4), "valid_hits@1": round(s["hits@1"], 4)}
    c_mrr = out["arms"]["count"]["valid_mrr"]
    d_mrr = out["arms"]["decay"]["valid_mrr"]
    out["selected_by_valid"] = "decay" if d_mrr > c_mrr else "count"
    out["valid_diff_decay_minus_count"] = round(d_mrr - c_mrr, 4)
    print(f"[Part1 {ds_name}] valid count={c_mrr:.4f} vs decay={d_mrr:.4f} -> selected={out['selected_by_valid']}", flush=True)
    return ds_name, out


# =============================================================================
# Part 2 & Part 3: Full-Lifecycle In-Place Heap + E2E Timing Worker
# =============================================================================

def _worker_full_e2e(payload: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    ds_name = payload["ds_name"]
    folder = payload["folder"]
    arm_name = payload["arm_name"]
    tau_sr = payload["tau_sr"]
    tau_s = tau_sr * (2.0 / 3.0)
    hot_window = payload["hot_window"]
    alpha = payload["alpha"]
    budget_ratio = payload["budget_ratio"]
    cold_key = payload["cold_key"]
    hwm_ratio = payload.get("hwm_ratio", 1.0)
    is_raw = payload.get("is_raw", False)
    ram_test_steps = payload.get("ram_test_steps", 30)

    ds = ICEWS14Dataset(ROOT / "data" / folder)
    hist = ds.train + ds.valid
    budget = None if is_raw else max(1, int(len(hist) * budget_ratio))
    pre_by_t = ds.group_by_time(hist)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)

    def _make_model():
        if is_raw:
            return RecencyBackbone(ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
        return AlignedInPlaceDynaMem(
            ds.num_entities,
            tau_sr=tau_sr,
            tau_s=tau_s,
            tau_inv=tau_s,
            max_edges=budget,
            evict_mode="twotier_count" if cold_key == "count" else "twotier_decay",
            min_per_subj=3,
            adaptive_kmin=True,
            hot_window=hot_window,
            hot_cap_ratio=alpha,
            cold_key=cold_key,
            hwm_ratio=hwm_ratio,
        )

    # Pass 1: Zero-overhead accuracy + full Test E2E timing
    gc.collect()
    m = _make_model()
    for t, dq in pre_by_t:
        if is_raw:
            m.ingest(dq, update_fallback=False)
        else:
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    latencies_us: List[float] = []
    query_total_s = 0.0
    write_total_s = 0.0
    evict_total_s = 0.0
    evict_triggers = 0

    for t, dq in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                tq0 = time.perf_counter_ns()
                qcache[key] = m.score_query(q.s, q.r, t)
                dt_ns = time.perf_counter_ns() - tq0
                latencies_us.append(dt_ns / 1000.0)
                query_total_s += dt_ns * 1e-9
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)

        tw0 = time.perf_counter()
        if is_raw:
            m.ingest(dq, update_fallback=False)
            write_total_s += time.perf_counter() - tw0
        else:
            m.ingest_raw(dq, update_fallback=False)
            write_total_s += time.perf_counter() - tw0
            ev_ms = m.enforce_budget(t)
            if ev_ms > 0.0:
                evict_total_s += ev_ms / 1000.0
                evict_triggers += 1

    e2e_test_s = query_total_s + write_total_s + evict_total_s
    end_cov = 100.0 if is_raw else m.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    del m
    gc.collect()

    # Pass 2: Full-lifecycle tracemalloc Python heap RAM profile
    gc.collect()
    tracemalloc.start()
    m2 = _make_model()
    for t, dq in pre_by_t:
        if is_raw:
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            m2.enforce_budget(t)
    for t, dq in test_by_t[:ram_test_steps]:
        if is_raw:
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            m2.enforce_budget(t)
    gc.collect()
    steady_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()

    mb = 1024.0 * 1024.0
    res = {
        "budget": budget,
        "hwm_ratio": hwm_ratio,
        "all_mrr": round(s_all["mrr"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": round(end_cov, 2),
        "p95_us": round(percentile(latencies_us, 95.0), 1),
        "query_test_s": round(query_total_s, 2),
        "write_test_s": round(write_total_s, 2),
        "evict_test_s": round(evict_total_s, 2),
        "e2e_test_s": round(e2e_test_s, 2),
        "evict_triggers": evict_triggers,
        "steady_heap_mb": round(steady_b / mb, 1),
        "peak_heap_mb": round(peak_b / mb, 1),
    }
    print(
        f"[{ds_name} | {arm_name}] MRR={res['all_mrr']:.4f}/{res['tail_mrr']:.4f} "
        f"P95={res['p95_us']}us E2E={res['e2e_test_s']}s (Q={res['query_test_s']}, C={res['evict_test_s']}, trig={evict_triggers}) "
        f"Heap={res['steady_heap_mb']}/{res['peak_heap_mb']}MB",
        flush=True,
    )
    return ds_name, arm_name, res


def main() -> None:
    out_path = ROOT / "results" / "online_replay" / "v24_p0_fixes_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"part1_valid_cold_key": {}, "part2_yago_wiki_gdelt_heap_e2e": {}, "part3_lazy_compaction": {}}

    # Part 1: Valid-only cold_key calibration (4 event benchmarks in parallel)
    p1_jobs = [
        ("ICEWS14", "icews14", 30.0, 15, 0.05),
        ("ICEWS18", "icews18", 30.0, 15, 0.05),
        ("ICEWS05-15", "icews0515", 30.0, 15, 0.05),
        ("GDELT", "gdelt", 120.0, 60, 0.05),
    ]
    # Part 2: YAGO/WIKI/GDELT In-Place Peak Heap & E2E (GDELT raw_unbounded already measured on same server:
    # MRR=0.2297/0.3154, P95=44366.4us, E2E=698.71s [Q=696.98, C=0.0], Heap=236.5/236.5MB)
    report["part2_yago_wiki_gdelt_heap_e2e"]["GDELT"] = {
        "raw_unbounded": {
            "budget": None, "hwm_ratio": 1.0, "all_mrr": 0.2297, "tail_mrr": 0.3154,
            "end_subj_cov_pct": 100.0, "p95_us": 44366.4, "query_test_s": 696.98,
            "write_test_s": 1.73, "evict_test_s": 0.0, "e2e_test_s": 698.71,
            "evict_triggers": 0, "steady_heap_mb": 236.5, "peak_heap_mb": 236.5,
        }
    }
    p2_jobs = [
        {"ds_name": "YAGO", "folder": "yago", "arm_name": "raw_unbounded", "tau_sr": 0.5, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.02, "cold_key": "decay", "is_raw": True, "ram_test_steps": 6},
        {"ds_name": "YAGO", "folder": "yago", "arm_name": "dynamem_2pct_inplace", "tau_sr": 0.5, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.02, "cold_key": "decay", "is_raw": False, "ram_test_steps": 6},
        {"ds_name": "WIKI", "folder": "wiki", "arm_name": "raw_unbounded", "tau_sr": 1.0, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.01, "cold_key": "decay", "is_raw": True, "ram_test_steps": 10},
        {"ds_name": "WIKI", "folder": "wiki", "arm_name": "dynamem_1pct_inplace", "tau_sr": 1.0, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.01, "cold_key": "decay", "is_raw": False, "ram_test_steps": 10},
        {"ds_name": "GDELT", "folder": "gdelt", "arm_name": "dynamem_5pct_count_inplace", "tau_sr": 120.0, "hot_window": 60, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "count", "is_raw": False, "ram_test_steps": 30},
        {"ds_name": "GDELT", "folder": "gdelt", "arm_name": "dynamem_5pct_decay_inplace", "tau_sr": 120.0, "hot_window": 60, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "decay", "is_raw": False, "ram_test_steps": 30},
    ]
    # Part 3: High-Watermark Lazy Compaction on ICEWS05-15 (20%) + ICEWS14/18 (20%)
    p3_jobs = [
        {"ds_name": "ICEWS05-15", "folder": "icews0515", "arm_name": "20pct_hwm1.05", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.20, "cold_key": "count", "hwm_ratio": 1.05},
        {"ds_name": "ICEWS05-15", "folder": "icews0515", "arm_name": "20pct_hwm1.10", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.20, "cold_key": "count", "hwm_ratio": 1.10},
        {"ds_name": "ICEWS18", "folder": "icews18", "arm_name": "20pct_hwm1.05", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.20, "cold_key": "count", "hwm_ratio": 1.05},
        {"ds_name": "ICEWS14", "folder": "icews14", "arm_name": "20pct_hwm1.05", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.20, "cold_key": "count", "hwm_ratio": 1.05},
    ]

    with ProcessPoolExecutor(max_workers=8) as ex:
        futs_p1 = [ex.submit(_worker_valid_cold_key, j) for j in p1_jobs]
        futs_p2 = [ex.submit(_worker_full_e2e, j) for j in p2_jobs]
        futs_p3 = [ex.submit(_worker_full_e2e, j) for j in p3_jobs]

        for f in as_completed(futs_p1):
            ds_name, res = f.result()
            report["part1_valid_cold_key"][ds_name] = res
        for f in as_completed(futs_p2):
            ds_name, arm_name, res = f.result()
            report["part2_yago_wiki_gdelt_heap_e2e"].setdefault(ds_name, {})[arm_name] = res
        for f in as_completed(futs_p3):
            ds_name, arm_name, res = f.result()
            report["part3_lazy_compaction"].setdefault(ds_name, {})[arm_name] = res

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
