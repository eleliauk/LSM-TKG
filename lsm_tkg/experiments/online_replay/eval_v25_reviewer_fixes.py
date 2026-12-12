"""
Paper 2.5 Reviewer-Proofing Experiments (Pure CPU, Multi-Core):
  Part 1: Simple-1Slot (Same L0 Hot Window + 1-slot per subject + Global routed cold_key)
          across ALL 6 benchmarks (ICEWS14/18/05-15 @5%, YAGO @2%, WIKI @1%, GDELT @5%)
          under the exact same full-lifecycle streaming protocol as DynaMem, eliminating
          the confounding variable in Reviewer 1 (W3/Q2) and Reviewer 2 (#3).
  Part 2: Day-Block Bootstrap 95% CIs (resampling by test day/time-step rather than
          individual query) for the key cold-key reversal differences (count vs t_last
          on ICEWS14/18/05-15 and decay vs count on YAGO/WIKI) to address temporal
          correlation (Reviewer 2).
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "online_replay"))
sys.path.insert(0, str(ROOT / "core"))

from data_loader import ICEWS14Dataset
from eval_v23_p0_unified_suite import InPlaceFlexibleTwoTierLSM, _build_fallback_order
from eval_v24_p0_fixes import AlignedInPlaceDynaMem
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


class Simple1SlotRouted(AlignedInPlaceDynaMem):
    """
    De-confounded Simple-1Slot baseline:
      - Exact same L0 hot window protection (W_hot, alpha)
      - Exact same routed cold_key in {"count", "decay"} (using eff_mass(e, t_cur) for "decay"!)
      - Replaces DynaMem's Phase-1 decay-aware adaptive quota (k_min* in [1,3]) with
        a simple 1-slot per-subject floor + global top-remaining by routed cold_key.
    """

    def _key_sr(self, item: Tuple[float, int, int, int, int, float]) -> Tuple[float, int]:
        # item = (eff, c, lt, r, o, wm_eff)
        if self.cold_key == "count":
            return (float(item[1]), item[2])
        return (item[0], item[2])  # eff_mass(e, t_cur), t_last

    def _key_aux(self, item: Tuple[float, int, int, int, float]) -> Tuple[float, int]:
        # item = (eff, c, lt, v, wm_eff)
        if self.cold_key == "count":
            return (float(item[1]), item[2])
        return (item[0], item[2])

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        exp = math.exp
        tau = self.tau_sr
        hot_cap = int(B * self.hot_cap_ratio)
        hot_items = []
        cold_by_s: Dict[int, list] = defaultdict(list)
        for (s, r), d in self.sr_state.items():
            for o, (lt, m, c) in d.items():
                dt = current_t - lt
                eff = m * exp(-dt / tau)
                if dt <= self.hot_window:
                    hot_items.append((eff, c, lt, s, r, o, float(c)))
                else:
                    cold_by_s[s].append((eff, c, lt, r, o, float(c)))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[2]))
            for eff, c, lt, s, r, o, wm in hot_items[hot_cap:]:
                cold_by_s[s].append((eff, c, lt, r, o, wm))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        if rem_B <= 0:
            for s, lst in cold_by_s.items():
                for _eff, _c, _lt, r, o, _wm in lst:
                    self._del_sr(s, r, o)
            return
        if not cold_by_s:
            return

        floor_items = []
        overflow = []
        for s, lst in cold_by_s.items():
            lst.sort(key=lambda x: (-self._key_sr(x)[0], -self._key_sr(x)[1]))
            best = lst[0]
            k0 = self._key_sr(best)
            floor_items.append((k0[0], k0[1], s, best[3], best[4]))
            for it in lst[1:]:
                ki = self._key_sr(it)
                overflow.append((ki[0], ki[1], s, it[3], it[4]))

        if len(floor_items) > rem_B:
            floor_items.sort(key=lambda x: (-x[0], -x[1]))
            for _k0, _k1, s, r, o in floor_items[rem_B:]:
                self._del_sr(s, r, o)
            for _k0, _k1, s, r, o in overflow:
                self._del_sr(s, r, o)
        else:
            r_slots = rem_B - len(floor_items)
            if len(overflow) > r_slots:
                overflow.sort(key=lambda x: (-x[0], -x[1]))
                for _k0, _k1, s, r, o in overflow[r_slots:]:
                    self._del_sr(s, r, o)

    def _prune_aux_inplace(self, state, wmass, cur_count, tau, current_t) -> int:
        B = self.max_edges
        if B is None or cur_count <= B:
            return cur_count
        exp = math.exp
        hot_cap = int(B * self.hot_cap_ratio)
        hot_items = []
        cold_by_k: Dict[int, list] = defaultdict(list)
        for k, d in state.items():
            for v, (lt, m, c) in d.items():
                dt = current_t - lt
                eff = m * exp(-dt / tau)
                if dt <= self.hot_window:
                    hot_items.append((eff, c, lt, k, v, float(c)))
                else:
                    cold_by_k[k].append((eff, c, lt, v, float(c)))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[2]))
            for eff, c, lt, k, v, wm in hot_items[hot_cap:]:
                cold_by_k[k].append((eff, c, lt, v, wm))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        if rem_B <= 0:
            for k, lst in cold_by_k.items():
                for _eff, _c, _lt, v, _wm in lst:
                    cur_count -= self._del_aux(state, wmass, k, v)
            return cur_count
        if not cold_by_k:
            return cur_count

        floor_items = []
        overflow = []
        for k, lst in cold_by_k.items():
            lst.sort(key=lambda x: (-self._key_aux(x)[0], -self._key_aux(x)[1]))
            best = lst[0]
            k0 = self._key_aux(best)
            floor_items.append((k0[0], k0[1], k, best[3]))
            for it in lst[1:]:
                ki = self._key_aux(it)
                overflow.append((ki[0], ki[1], k, it[3]))

        if len(floor_items) > rem_B:
            floor_items.sort(key=lambda x: (-x[0], -x[1]))
            for _k0, _k1, k, v in floor_items[rem_B:]:
                cur_count -= self._del_aux(state, wmass, k, v)
            for _k0, _k1, k, v in overflow:
                cur_count -= self._del_aux(state, wmass, k, v)
        else:
            r_slots = rem_B - len(floor_items)
            if len(overflow) > r_slots:
                overflow.sort(key=lambda x: (-x[0], -x[1]))
                for _k0, _k1, k, v in overflow[r_slots:]:
                    cur_count -= self._del_aux(state, wmass, k, v)
        return cur_count


def _worker_simple1slot(payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    ds_name = payload["ds_name"]
    folder = payload["folder"]
    tau_sr = payload["tau_sr"]
    tau_s = tau_sr * (2.0 / 3.0)
    hot_window = payload["hot_window"]
    alpha = payload["alpha"]
    budget_ratio = payload["budget_ratio"]
    cold_key = payload["cold_key"]
    hwm_ratio = payload.get("hwm_ratio", 1.0)

    ds = ICEWS14Dataset(ROOT / "data" / folder)
    hist = ds.train + ds.valid
    budget = max(1, int(len(hist) * budget_ratio))
    pre_by_t = ds.group_by_time(hist)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)

    gc.collect()
    m = Simple1SlotRouted(
        ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
        max_edges=budget, evict_mode="twotier_count" if cold_key == "count" else "twotier_decay",
        min_per_subj=1, adaptive_kmin=False, hot_window=hot_window, hot_cap_ratio=alpha,
        cold_key=cold_key, hwm_ratio=hwm_ratio,
    )
    for t, dq in pre_by_t:
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all, ranks_tail, ranks_head = [], [], []
    for t, dq in test_by_t:
        qcache = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                qcache[key] = m.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
            else:
                ranks_head.append(rk)
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)

    sa = summarize_ranks(ranks_all)
    st = summarize_ranks(ranks_tail)
    sh = summarize_ranks(ranks_head)
    res = {
        "cold_key": cold_key, "alpha": alpha, "budget": budget, "hwm_ratio": hwm_ratio,
        "all_mrr": round(sa["mrr"], 4), "tail_mrr": round(st["mrr"], 4),
        "head_mrr": round(sh["mrr"], 4),
        "end_subj_cov_pct": round(m.subject_coverage(all_hist_subjects), 2),
    }
    print(f"[Simple-1Slot {ds_name} ({cold_key}, a={alpha})] All={res['all_mrr']:.4f} Tail={res['tail_mrr']:.4f} Head={res['head_mrr']:.4f} Cov={res['end_subj_cov_pct']}%", flush=True)
    return ds_name, res


def day_block_bootstrap(day_rr_a: List[np.ndarray], day_rr_b: List[np.ndarray], n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n_days = len(day_rr_a)
    day_sums_a = np.array([x.sum() for x in day_rr_a], dtype=np.float64)
    day_sums_b = np.array([x.sum() for x in day_rr_b], dtype=np.float64)
    day_cnts = np.array([len(x) for x in day_rr_a], dtype=np.float64)
    obs = (day_sums_a.sum() - day_sums_b.sum()) / day_cnts.sum()
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_days, size=n_days)
        diffs[i] = (day_sums_a[idx].sum() - day_sums_b[idx].sum()) / day_cnts[idx].sum()
    return {
        "diff": round(float(obs), 4),
        "day_block_ci_lo": round(float(np.percentile(diffs, 2.5)), 4),
        "day_block_ci_hi": round(float(np.percentile(diffs, 97.5)), 4),
        "n_days": n_days,
    }


def _worker_day_block_ci(payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    ds_name = payload["ds_name"]
    folder = payload["folder"]
    tau_sr = payload["tau_sr"]
    tau_s = tau_sr * (2.0 / 3.0)
    hot_window = payload["hot_window"]
    alpha = payload["alpha"]
    budget_ratio = payload["budget_ratio"]
    ck_a, ck_b = payload["ck_a"], payload["ck_b"]

    ds = ICEWS14Dataset(ROOT / "data" / folder)
    hist = ds.train + ds.valid
    budget = max(1, int(len(hist) * budget_ratio))
    pre_by_t = ds.group_by_time(hist)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    fb_order = _build_fallback_order(ds)

    day_rrs = {}
    for ck in (ck_a, ck_b):
        gc.collect()
        m = AlignedInPlaceDynaMem(
            ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
            max_edges=budget, evict_mode="twotier_count" if ck == "count" else "twotier_decay",
            min_per_subj=3, adaptive_kmin=True, hot_window=hot_window, hot_cap_ratio=alpha,
            cold_key=ck, hwm_ratio=1.0,
        )
        for t, dq in pre_by_t:
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        m.fallback_order = fb_order
        per_day = []
        for t, dq in test_by_t:
            qcache = {}
            rr_d = []
            for q in dq:
                key = (q.s, q.r)
                if key not in qcache:
                    qcache[key] = m.score_query(q.s, q.r, t)
                rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
                rr_d.append(1.0 / rk)
            per_day.append(np.array(rr_d, dtype=np.float64))
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        day_rrs[ck] = per_day

    ci = day_block_bootstrap(day_rrs[ck_a], day_rrs[ck_b])
    # Also compute query-level paired bootstrap for direct comparison
    qa = np.concatenate(day_rrs[ck_a])
    qb = np.concatenate(day_rrs[ck_b])
    rng = np.random.default_rng(42)
    qdiffs = np.empty(1000, dtype=np.float64)
    n = len(qa)
    dvec = qa - qb
    for i in range(1000):
        idx = rng.integers(0, n, size=n)
        qdiffs[i] = dvec[idx].mean()
    ci["query_ci_lo"] = round(float(np.percentile(qdiffs, 2.5)), 4)
    ci["query_ci_hi"] = round(float(np.percentile(qdiffs, 97.5)), 4)
    ci["pair"] = f"{ck_a}_minus_{ck_b}"
    print(f"[DayBlock {ds_name} {ck_a}-{ck_b}] diff={ci['diff']:+.4f} query_CI=[{ci['query_ci_lo']:+.4f},{ci['query_ci_hi']:+.4f}] day_block_CI=[{ci['day_block_ci_lo']:+.4f},{ci['day_block_ci_hi']:+.4f}] (n_days={ci['n_days']})", flush=True)
    return ds_name, ci


def main() -> None:
    out_path = ROOT / "results" / "online_replay" / "v25_reviewer_fixes.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"simple_1slot_routed": {}, "day_block_bootstrap": {}}

    s1_jobs = [
        {"ds_name": "ICEWS14", "folder": "icews14", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "count"},
        {"ds_name": "ICEWS18", "folder": "icews18", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "count"},
        {"ds_name": "ICEWS05-15", "folder": "icews0515", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "count"},
        {"ds_name": "YAGO", "folder": "yago", "tau_sr": 0.5, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.02, "cold_key": "decay"},
        {"ds_name": "WIKI", "folder": "wiki", "tau_sr": 1.0, "hot_window": 1, "alpha": 0.98, "budget_ratio": 0.01, "cold_key": "decay"},
        {"ds_name": "GDELT", "folder": "gdelt", "tau_sr": 120.0, "hot_window": 60, "alpha": 0.35, "budget_ratio": 0.05, "cold_key": "decay", "hwm_ratio": 1.05},
    ]
    db_jobs = [
        {"ds_name": "ICEWS14", "folder": "icews14", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "ck_a": "count", "ck_b": "t_last"},
        {"ds_name": "ICEWS18", "folder": "icews18", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "ck_a": "count", "ck_b": "t_last"},
        {"ds_name": "ICEWS05-15", "folder": "icews0515", "tau_sr": 30.0, "hot_window": 14, "alpha": 0.35, "budget_ratio": 0.05, "ck_a": "count", "ck_b": "t_last"},
        {"ds_name": "YAGO", "folder": "yago", "tau_sr": 0.5, "hot_window": 1, "alpha": 0.35, "budget_ratio": 0.02, "ck_a": "decay", "ck_b": "count"},
        {"ds_name": "WIKI", "folder": "wiki", "tau_sr": 1.0, "hot_window": 1, "alpha": 0.35, "budget_ratio": 0.01, "ck_a": "decay", "ck_b": "count"},
    ]

    with ProcessPoolExecutor(max_workers=11) as ex:
        f1 = [ex.submit(_worker_simple1slot, j) for j in s1_jobs]
        f2 = [ex.submit(_worker_day_block_ci, j) for j in db_jobs]
        for f in as_completed(f1):
            k, v = f.result()
            report["simple_1slot_routed"][k] = v
        for f in as_completed(f2):
            k, v = f.result()
            report["day_block_bootstrap"][k] = v

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
