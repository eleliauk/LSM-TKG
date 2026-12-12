"""
Paper 2.3 Fix-1: Align Auxiliary Co-Occurrence Index Policy (alpha_aux=0.35, k_min_aux=3)
across In-Place Table 3 and Full-Lifecycle Table 8 (switching cold_key across ALL 3 indices),
ensuring 100% 4-decimal consistency across Tables 3, 7A, 7B, and 8.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
import tracemalloc
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset
from eval_icews_online_replay import percentile
from eval_paper22_cold_key_ablation import ColdKeyAblationLSM
from eval_revision_p0_controls import paired_bootstrap_ci
from eval_v23_p0_unified_suite import InPlaceFlexibleTwoTierLSM, _build_fallback_order
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


class AlignedColdKeyLSM(ColdKeyAblationLSM):
    """
    Primary index (s,r,o): uses routed (alpha, adaptive k_min*, cold_key).
    Auxiliary co-occurrence indices (s,o), (o,s): preserve alpha_aux=0.35, k_min_aux=3
    (preventing state-graph hot pinning from starving co-occurrence edges), while STILL
    switching cold_key in {count, t_last, decay, random} identically across all 3 indices.
    """

    def _prune_pair_state(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, int]]],
        cur_count: int,
        tau: float,
        current_t: int,
    ) -> Tuple[Dict[int, Dict[int, Tuple[int, float, int]]], int]:
        B = self.max_edges
        if B is None or cur_count <= B:
            return state, cur_count
        exp = math.exp
        hot_cap = int(B * 0.35)  # fixed aux hot cap

        hot_items: List[Tuple[float, int, int, int, Tuple[int, float, int]]] = []
        cold_by_k: Dict[int, List[Tuple[float, int, int, int, Tuple[int, float, int]]]] = defaultdict(list)
        for k, d in state.items():
            for v, val in d.items():
                lt, m, c = val
                eff = m * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_items.append((eff, lt, k, v, val))
                else:
                    cold_by_k[k].append((eff, c, lt, v, val))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[1]))
            for eff, lt, k, v, val in hot_items[hot_cap:]:
                cold_by_k[k].append((eff, val[2], lt, v, val))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        new_st: Dict[int, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
        new_cnt = 0
        for _eff, _lt, k, v, val in hot_items:
            new_st[k][v] = val
            new_cnt += 1

        if rem_B > 0 and cold_by_k:
            k_min = 3  # fixed aux k_min=3 matching FlexibleTwoTierLSM
            keep_q: Set[Tuple[int, int]] = set()
            overflow: List[Tuple[float, int, int]] = []
            for k, lst in cold_by_k.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:k_min]:
                    keep_q.add((k, item[3]))
                for item in lst[k_min:]:
                    overflow.append((item[0], k, item[3]))
            if len(keep_q) > rem_B:
                ks = sorted(
                    (state[k][v][1] * exp(-(current_t - state[k][v][0]) / tau), k, v)
                    for k, v in keep_q
                )
                ks.reverse()
                keep_q = {(k, v) for _, k, v in ks[:rem_B]}
            else:
                r_slots = rem_B - len(keep_q)
                if r_slots > 0 and overflow:
                    overflow.sort(key=lambda x: -x[0])
                    for _, k, v in overflow[:r_slots]:
                        keep_q.add((k, v))
            quota: Dict[int, int] = defaultdict(int)
            for k, _v in keep_q:
                quota[k] += 1
            for k, q_k in quota.items():
                lst = cold_by_k.get(k)
                if not lst:
                    continue
                self._sort_cold_list_aux(lst)
                for _eff, _c, _lt, v, val in lst[:q_k]:
                    new_st[k][v] = val
                    new_cnt += 1

        return new_st, new_cnt


class AlignedInPlaceLSM(InPlaceFlexibleTwoTierLSM):
    """In-place deletion version with identical aux policy (alpha_aux=0.35, k_min_aux=3)."""

    def _prune_aux_inplace(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, int]]],
        wmass: Dict[int, Dict[int, float]],
        cur_count: int,
        tau: float,
        current_t: int,
    ) -> int:
        old_alpha = self.hot_cap_ratio
        old_adapt = self.adaptive_kmin
        self.hot_cap_ratio = 0.35
        self.adaptive_kmin = False
        try:
            return super()._prune_aux_inplace(state, wmass, cur_count, tau, current_t)
        finally:
            self.hot_cap_ratio = old_alpha
            self.adaptive_kmin = old_adapt


def _worker_table8(payload: Tuple[str, str, float, float, int, float, str]) -> Tuple[str, str, Dict[str, Any], List[int], List[int]]:
    label, folder, pct, alpha, hot_window, tau_sr, cold_key = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * pct))
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)
    tau_s = tau_sr * (20.0 / 30.0)

    m = AlignedColdKeyLSM(
        num_entities=ds.num_entities,
        max_edges=B,
        evict_mode="twotier_count",
        min_per_subj=3,
        adaptive_kmin=True,
        hot_window=hot_window,
        hot_cap_ratio=alpha,
        tau_sr=tau_sr,
        tau_s=tau_s,
        tau_inv=tau_s,
        cold_key=cold_key,
    )
    for t, dq in pre_by_t:
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    for t, dq in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                qcache[key] = m.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    cov = m.subject_coverage(all_hist_subjects)
    res = {
        "budget_cap": B,
        "mrr": round(s_all["mrr"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": cov,
    }
    print(f"  [AlignedT8][{label:22s}][{cold_key:6s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} cov={cov:5.1f}%", flush=True)
    return label, cold_key, res, ranks_all, ranks_tail


def _worker_inplace_t3(payload: Tuple[str, str, float]) -> Tuple[str, str, Dict[str, Any]]:
    ds_name, folder, pct = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * pct))
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)

    gc.collect()
    m = AlignedInPlaceLSM(
        ds.num_entities, max_edges=B, evict_mode="twotier_count",
        min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, cold_key="count",
    )
    for t, dq in pre_by_t:
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    lat_us: List[float] = []
    q_s, w_s, c_s = 0.0, 0.0, 0.0
    trig = 0
    for t, dq in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                tq0 = time.perf_counter_ns()
                qcache[key] = m.score_query(q.s, q.r, t)
                dt_ns = time.perf_counter_ns() - tq0
                lat_us.append(dt_ns / 1000.0)
                q_s += dt_ns * 1e-9
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        tw0 = time.perf_counter()
        m.ingest_raw(dq, update_fallback=False)
        w_s += time.perf_counter() - tw0
        ev_ms = m.enforce_budget(t)
        if ev_ms > 0.0:
            c_s += ev_ms / 1000.0
            trig += 1

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    cov = m.subject_coverage(all_hist_subjects)
    del m
    gc.collect()

    # Pass 2: tracemalloc
    tracemalloc.start()
    m2 = AlignedInPlaceLSM(
        ds.num_entities, max_edges=B, evict_mode="twotier_count",
        min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, cold_key="count",
    )
    for t, dq in pre_by_t:
        m2.ingest_raw(dq, update_fallback=False)
        m2.enforce_budget(t)
    for t, dq in test_by_t[:30]:
        m2.ingest_raw(dq, update_fallback=False)
        m2.enforce_budget(t)
    gc.collect()
    steady_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()

    mb = 1024.0 * 1024.0
    btag = f"{int(pct*100)}%"
    res = {
        "budget_cap": B,
        "mrr": round(s_all["mrr"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "p95_us": round(percentile(lat_us, 0.95), 1),
        "evict_avg_ms": round((c_s * 1000.0) / max(1, trig), 1),
        "test_query_s": round(q_s, 3),
        "test_write_s": round(w_s, 3),
        "test_compact_s": round(c_s, 3),
        "test_e2e_s": round(q_s + w_s + c_s, 3),
        "steady_heap_mb": round(steady_b / mb, 2),
        "peak_heap_mb": round(peak_b / mb, 2),
        "end_subj_cov_pct": cov,
    }
    print(
        f"  [AlignedInPlace][{ds_name:10s}][{btag:3s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} "
        f"P95={res['p95_us']:6.1f}us E2E={res['test_e2e_s']:6.2f}s Heap={res['steady_heap_mb']:5.1f}/{res['peak_heap_mb']:5.1f}MB",
        flush=True,
    )
    return ds_name, btag, res


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "v23_fix1_aligned_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, max(1, os.cpu_count() or 4))
    t0 = time.perf_counter()

    b_settings = [
        ("ICEWS14_5pct_a0.35", "icews14", 0.05, 0.35, 14, 30.0),
        ("ICEWS18_5pct_a0.35", "icews18", 0.05, 0.35, 14, 30.0),
        ("ICEWS05-15_5pct_a0.35", "icews0515", 0.05, 0.35, 14, 30.0),
        ("YAGO_2pct_a0.35", "yago", 0.02, 0.35, 1, 0.5),
        ("YAGO_2pct_a0.98", "yago", 0.02, 0.98, 1, 0.5),
        ("WIKI_1pct_a0.35", "wiki", 0.01, 0.35, 1, 1.0),
        ("WIKI_1pct_a0.98", "wiki", 0.01, 0.98, 1, 1.0),
    ]
    t8_jobs = [(lbl, f, p, a, w, t, ck) for (lbl, f, p, a, w, t) in b_settings for ck in ("count", "t_last", "decay", "random")]
    t3_jobs = [(ds, f, p) for (ds, f) in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")] for p in (0.20, 0.05)]

    t8_store: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"arms": {}, "_ranks": {}})
    t3_store: Dict[str, Dict[str, Any]] = defaultdict(dict)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        f_t8 = [ex.submit(_worker_table8, j) for j in t8_jobs]
        f_t3 = [ex.submit(_worker_inplace_t3, j) for j in t3_jobs]
        for fut in as_completed(f_t8):
            lbl, ck, res, ra, rt = fut.result()
            t8_store[lbl]["arms"][ck] = res
            t8_store[lbl]["_ranks"][ck] = (ra, rt)
        for fut in as_completed(f_t3):
            ds_name, btag, res = fut.result()
            t3_store[ds_name][btag] = res

    t8_out: Dict[str, Any] = {}
    for lbl, data in t8_store.items():
        rk = data["_ranks"]
        t8_out[lbl] = {
            "arms": data["arms"],
            "paired_bootstrap_95ci": {
                "count_minus_t_last_all": paired_bootstrap_ci(rk["count"][0], rk["t_last"][0]),
                "count_minus_decay_all": paired_bootstrap_ci(rk["count"][0], rk["decay"][0]),
                "decay_minus_t_last_all": paired_bootstrap_ci(rk["decay"][0], rk["t_last"][0]),
                "t_last_minus_count_all": paired_bootstrap_ci(rk["t_last"][0], rk["count"][0]),
            },
        }

    report = {"aligned_table8": t8_out, "aligned_inplace_table3": dict(t3_store), "wall_sec": round(time.perf_counter() - t0, 1)}
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFIX-1 ALIGNED DONE in {report['wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
