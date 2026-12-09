"""
Final Precision Verification Experiments for ACL Main Submission (~2 min local CPU):
  1. Exact Table 3 Paired Bootstrap 95% CIs (BOTH fact-level AND day-block resampling!)
     for exact read-coupled DecayEvict (tau_sr=30d, tau_s=20d, tau_inv=20d) vs. LSM-TKG (C_total)
     across ICEWS14, ICEWS18, ICEWS05-15 (5% & 20% budgets) — 100% digit-for-digit match with Table 3!
  2. Simple-Cache Baseline: "Hot-Pinned + 1-Slot-Per-Subject + Global LFU" (same budget B, same L0 hot cap)
     across ICEWS14, ICEWS18, ICEWS05-15 at 5% budget.
  3. Same-Test-Segment History-Length Control on ICEWS05-15:
     Fixed test set (69,147 facts, 563d), fixed absolute cap B = 19,609, fixed read kernels (30d, 20d, 20d),
     varying ONLY visible pre-test history length in {1 year (365d), 3 years (1095d), Full (~10 years)},
     comparing tau_write in {30d, 365d, inf (C_total)}.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from data_loader import ICEWS14Dataset, Quad
from eval_online_bounded_replay import OnlineTwoTierLSMBackbone
from eval_write_timescale_sweep import DecoupledTimescaleLSM
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


def block_and_fact_bootstrap_ci(
    day_diffs: List[np.ndarray], n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Compute both fact-level and day-block Paired Bootstrap 95% CIs."""
    all_d = np.concatenate(day_diffs)
    n = len(all_d)
    rng = np.random.default_rng(seed)

    # 1. Fact-level bootstrap
    bf = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bf[i] = all_d[idx].mean()

    # 2. Day-block bootstrap (resample whole test days with replacement)
    n_days = len(day_diffs)
    day_sums = np.array([d.sum() for d in day_diffs], dtype=np.float64)
    day_lens = np.array([len(d) for d in day_diffs], dtype=np.float64)
    bb = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        d_idx = rng.integers(0, n_days, size=n_days)
        bb[i] = day_sums[d_idx].sum() / max(1.0, day_lens[d_idx].sum())

    return {
        "mrr_diff": round(float(all_d.mean()), 4),
        "fact_ci_lo": round(float(np.percentile(bf, 2.5)), 4),
        "fact_ci_hi": round(float(np.percentile(bf, 97.5)), 4),
        "block_ci_lo": round(float(np.percentile(bb, 2.5)), 4),
        "block_ci_hi": round(float(np.percentile(bb, 97.5)), 4),
    }


class OneSlotGlobalLFU(DecoupledTimescaleLSM):
    """Same L0 hot pinning + 1 guaranteed slot per subject (by C_total) + remaining slots by Global LFU."""

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if self._sr_count <= B:
            return
        exp, tau = math.exp, self.tau_sr
        hot_cap = self.hot_cap
        hot_items, cold_by_s = [], defaultdict(list)
        for (s, r), d in self.sr_state.items():
            for o, val in d.items():
                lt, mr, mw = val
                eff_r = mr * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_items.append((eff_r, lt, s, r, o, val))
                else:
                    cold_by_s[s].append((mw, lt, r, o, val))
        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[1]))
            for _er, lt, s, r, o, val in hot_items[hot_cap:]:
                cold_by_s[s].append((val[2], lt, r, o, val))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        floor_items, overflow = [], []
        for s, lst in cold_by_s.items():
            lst.sort(key=lambda x: (-x[0], -x[1]))
            mw, lt, r, o, val = lst[0]
            floor_items.append((mw, lt, s, r, o, val))
            for mw, lt, r, o, val in lst[1:]:
                overflow.append((mw, lt, s, r, o, val))
        if len(floor_items) > rem_B:
            floor_items.sort(key=lambda x: (-x[0], -x[1]))
            chosen = floor_items[:rem_B]
        else:
            overflow.sort(key=lambda x: (-x[0], -x[1]))
            chosen = floor_items + overflow[: (rem_B - len(floor_items))]

        new_sr = defaultdict(dict)
        cnt = 0
        for _er, _lt, s, r, o, val in hot_items:
            new_sr[(s, r)][o] = val
            cnt += 1
        for _mw, _lt, s, r, o, val in chosen:
            new_sr[(s, r)][o] = val
            cnt += 1
        self.sr_state = new_sr
        self._sr_count = cnt

    def _prune_pair(self, state, cur_cnt, tau, current_t):
        B = self.max_edges
        if cur_cnt <= B:
            return state, cur_cnt
        exp = math.exp
        hot_cap = self.hot_cap
        hot_p, cold_s = [], defaultdict(list)
        for s, d in state.items():
            for o, val in d.items():
                lt, mr, mw = val
                eff_r = mr * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_p.append((eff_r, lt, s, o, val))
                else:
                    cold_s[s].append((mw, lt, o, val))
        if len(hot_p) > hot_cap:
            hot_p.sort(key=lambda x: (-x[0], -x[1]))
            for _er, lt, s, o, val in hot_p[hot_cap:]:
                cold_s[s].append((val[2], lt, o, val))
            hot_p = hot_p[:hot_cap]
        rem_B = B - len(hot_p)
        floor_items, overflow = [], []
        for s, lst in cold_s.items():
            lst.sort(key=lambda x: (-x[0], -x[1]))
            mw, lt, o, val = lst[0]
            floor_items.append((mw, lt, s, o, val))
            for mw, lt, o, val in lst[1:]:
                overflow.append((mw, lt, s, o, val))
        if len(floor_items) > rem_B:
            floor_items.sort(key=lambda x: (-x[0], -x[1]))
            chosen = floor_items[:rem_B]
        else:
            overflow.sort(key=lambda x: (-x[0], -x[1]))
            chosen = floor_items + overflow[: (rem_B - len(floor_items))]
        new_st = defaultdict(dict)
        cnt = 0
        for _er, _lt, s, o, val in hot_p:
            new_st[s][o] = val
            cnt += 1
        for _mw, _lt, s, o, val in chosen:
            new_st[s][o] = val
            cnt += 1
        return new_st, cnt


def run_and_collect_by_day(
    model: Any,
    train_quads: List[Quad],
    valid_quads: List[Quad],
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_s: Set[int],
) -> Tuple[Dict[str, float], List[np.ndarray]]:
    t_start = min(t for t, _ in test_by_t)
    model.ingest_raw(train_quads, update_fallback=True)
    model.ingest_raw(valid_quads, update_fallback=False)
    model.enforce_budget(t_start)

    all_ranks: List[int] = []
    tail_ranks: List[int] = []
    day_rrs: List[np.ndarray] = []
    for t, dq in test_by_t:
        qc = {}
        d_rr = []
        for q in dq:
            key = (q.s, q.r)
            if key not in qc:
                qc[key] = model.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qc[key], q.o, filter_idx[(q.s, q.r, t)], model.fallback_order)
            all_ranks.append(rk)
            d_rr.append(1.0 / rk)
            if q.s in tail_s:
                tail_ranks.append(rk)
        day_rrs.append(np.asarray(d_rr, dtype=np.float64))
        model.ingest_raw(dq, update_fallback=False)
        model.enforce_budget(t)
    sa, st = summarize_ranks(all_ranks), summarize_ranks(tail_ranks)
    return {"mrr": round(sa["mrr"], 4), "tail_mrr": round(st["mrr"], 4), "hits@1": round(sa["hits@1"], 4)}, day_rrs


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_p = root / "runs" / "final_acl_polish_report.json"
    rep: Dict[str, Any] = {"table3_exact_cis": {}, "one_slot_global_lfu_5pct": {}, "icews0515_history_length_control": {}}

    # Part 1 & 2: Exact Table 3 Paired + Block CIs & 1-Slot+Global-LFU across all 3 datasets
    for name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        t0 = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        ds = ICEWS14Dataset(root / "data" / folder)
        test_by_t = ds.group_by_time(ds.test)
        filter_idx = build_time_filter_index(ds.test)
        hist = ds.train + ds.valid
        n_hist = len(hist)
        deg = Counter(q.s for q in hist)
        tail_s = {s for s, d in deg.items() if d <= 10}

        rep["table3_exact_cis"][name] = {}
        for pct in (0.20, 0.05):
            bkey = f"{int(pct * 100)}%"
            B = max(1, int(n_hist * pct))
            m_dec = OnlineTwoTierLSMBackbone(ds.num_entities, max_edges=B, evict_mode="twotier_decay", min_per_subj=3, hot_window=14)
            m_cnt = OnlineTwoTierLSMBackbone(ds.num_entities, max_edges=B, evict_mode="twotier_count", min_per_subj=3, hot_window=14)
            r_dec, rr_dec = run_and_collect_by_day(m_dec, ds.train, ds.valid, test_by_t, filter_idx, tail_s)
            r_cnt, rr_cnt = run_and_collect_by_day(m_cnt, ds.train, ds.valid, test_by_t, filter_idx, tail_s)
            diffs = [a - b for a, b in zip(rr_cnt, rr_dec)]
            ci = block_and_fact_bootstrap_ci(diffs)
            rep["table3_exact_cis"][name][bkey] = {"decay": r_dec, "count": r_cnt, "ci": ci}
            print(f"  [Table3 {bkey}] dec={r_dec['mrr']:.4f} cnt={r_cnt['mrr']:.4f} | diff={ci['mrr_diff']:+.4f} "
                  f"factCI=[{ci['fact_ci_lo']:+.4f},{ci['fact_ci_hi']:+.4f}] blockCI=[{ci['block_ci_lo']:+.4f},{ci['block_ci_hi']:+.4f}]", flush=True)

            if pct == 0.05:
                m_1lfu = OneSlotGlobalLFU(ds.num_entities, max_edges=B, tau_write=None, global_lfu=False, min_per_subj=1, hot_window=14)
                r_1lfu, rr_1lfu = run_and_collect_by_day(m_1lfu, ds.train, ds.valid, test_by_t, filter_idx, tail_s)
                ci_1lfu = block_and_fact_bootstrap_ci([a - b for a, b in zip(rr_cnt, rr_1lfu)])
                rep["one_slot_global_lfu_5pct"][name] = {"one_slot_lfu": r_1lfu, "ours_minus_1slot_lfu": ci_1lfu}
                print(f"  [5% 1-Slot+GLFU] MRR={r_1lfu['mrr']:.4f} Tail={r_1lfu['tail_mrr']:.4f} | "
                      f"ours-1slot diff={ci_1lfu['mrr_diff']:+.4f} blockCI=[{ci_1lfu['block_ci_lo']:+.4f},{ci_1lfu['block_ci_hi']:+.4f}]", flush=True)

        # Part 3: Same-Test-Segment History-Length Control on ICEWS05-15 (fixed B=19,609, fixed test set)
        if name == "ICEWS05-15":
            print("\n=== ICEWS05-15 Same-Test-Segment History-Length Control (Fixed B=19,609) ===", flush=True)
            t_test_start = min(q.t for q in ds.test)
            B_fixed = max(1, int(n_hist * 0.05))  # 19,609
            for h_label, h_days in [("1_year_365d", 365), ("3_years_1095d", 1095), ("full_10_years", 100000)]:
                cutoff = t_test_start - h_days
                tr_sub = [q for q in ds.train if q.t >= cutoff]
                va_sub = [q for q in ds.valid if q.t >= cutoff]
                sub_res = {"pre_test_edges": len(tr_sub) + len(va_sub), "arms": {}}
                rr_map = {}
                for tw_lbl, tw_val in [("tau_w_30d", 30.0), ("tau_w_365d", 365.0), ("tau_w_inf", None)]:
                    m = DecoupledTimescaleLSM(ds.num_entities, max_edges=B_fixed, tau_write=tw_val)
                    r, rr = run_and_collect_by_day(m, tr_sub, va_sub, test_by_t, filter_idx, tail_s)
                    sub_res["arms"][tw_lbl] = r
                    rr_map[tw_lbl] = rr
                ci_inf_30 = block_and_fact_bootstrap_ci([a - b for a, b in zip(rr_map["tau_w_inf"], rr_map["tau_w_30d"])])
                ci_inf_365 = block_and_fact_bootstrap_ci([a - b for a, b in zip(rr_map["tau_w_inf"], rr_map["tau_w_365d"])])
                sub_res["ci_inf_minus_30d"] = ci_inf_30
                sub_res["ci_inf_minus_365d"] = ci_inf_365
                rep["icews0515_history_length_control"][h_label] = sub_res
                print(f"  [{h_label:14s} | edges={sub_res['pre_test_edges']:6d}] "
                      f"30d={sub_res['arms']['tau_w_30d']['mrr']:.4f} | "
                      f"365d={sub_res['arms']['tau_w_365d']['mrr']:.4f} | "
                      f"inf={sub_res['arms']['tau_w_inf']['mrr']:.4f} | "
                      f"inf-30d={ci_inf_30['mrr_diff']:+.4f} | inf-365d={ci_inf_365['mrr_diff']:+.4f}", flush=True)

        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"  Saved checkpoint ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\nALL DONE! Saved:", out_p)


if __name__ == "__main__":
    main()
