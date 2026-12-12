"""
Exp-2 (Paper 2.2 P0): Strict Controlled 3-Way Cold Eviction Key Ablation.
Fixes IDENTICAL (alpha, W_hot) AND IDENTICAL Phase-1 adaptive per-subject quota q[s],
varying ONLY the Phase-2 within-subject cold eviction key:
  - C_total: cumulative frequency (-c, -t_last)
  - t_last:  pure recency / LRU (-t_last, -c)
  - M_fast:  read-coupled short-decay mass (-eff_mass, -t_last)
  - random:  deterministic pseudo-random control

Evaluated on:
  - ICEWS14 @ 5%, ICEWS18 @ 5%, ICEWS05-15 @ 5% (alpha=0.35, W_hot=14)
  - YAGO @ 2% (tau=0.5yr, W_hot=1) at BOTH alpha=0.35 AND alpha=0.98
  - WIKI @ 1% (tau=1.0yr, W_hot=1) at BOTH alpha=0.35 AND alpha=0.98
with 1,000-resample Paired Bootstrap 95% CIs for all pairwise comparisons.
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
from eval_revision_p0_controls import FlexibleTwoTierLSM, paired_bootstrap_ci
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


class ColdKeyAblationLSM(FlexibleTwoTierLSM):
    """Same Phase-1 adaptive quota allocation; Phase-2 selects strictly by cold_key in {count, t_last, decay, random}."""

    def __init__(self, *args: Any, cold_key: str = "count", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cold_key = cold_key

    def _sort_cold_list_sr(self, lst: List[Tuple[float, int, int, int, int, Tuple[int, float, int]]]) -> None:
        ck = self.cold_key
        if ck == "count":
            lst.sort(key=lambda x: (-x[1], -x[2]))
        elif ck == "t_last":
            lst.sort(key=lambda x: (-x[2], -x[1]))
        elif ck == "decay":
            lst.sort(key=lambda x: (-x[0], -x[2]))
        elif ck == "random":
            # Deterministic hash order independent of recency/frequency
            lst.sort(key=lambda x: hash((x[3], x[4], 42)))
        else:
            raise ValueError(f"Unknown cold_key: {ck}")

    def _sort_cold_list_aux(self, lst: List[Tuple[float, int, int, int, Tuple[int, float, int]]]) -> None:
        ck = self.cold_key
        if ck == "count":
            lst.sort(key=lambda x: (-x[1], -x[2]))
        elif ck == "t_last":
            lst.sort(key=lambda x: (-x[2], -x[1]))
        elif ck == "decay":
            lst.sort(key=lambda x: (-x[0], -x[2]))
        elif ck == "random":
            lst.sort(key=lambda x: hash((x[3], 42)))
        else:
            raise ValueError(f"Unknown cold_key: {ck}")

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        exp = math.exp
        tau = self.tau_sr
        hot_cap = int(B * self.hot_cap_ratio)

        hot_items: List[Tuple[float, int, int, int, int, Tuple[int, float, int]]] = []
        cold_by_s: Dict[int, List[Tuple[float, int, int, int, int, Tuple[int, float, int]]]] = defaultdict(list)
        for (s, r), d in self.sr_state.items():
            for o, val in d.items():
                lt, m, c = val
                eff = m * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_items.append((eff, lt, s, r, o, val))
                else:
                    cold_by_s[s].append((eff, c, lt, r, o, val))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[1]))
            for eff, lt, s, r, o, val in hot_items[hot_cap:]:
                cold_by_s[s].append((eff, val[2], lt, r, o, val))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        new_sr: Dict[Tuple[int, int], Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
        new_cnt = 0
        for _eff, _lt, s, r, o, val in hot_items:
            new_sr[(s, r)][o] = val
            new_cnt += 1

        if rem_B > 0 and cold_by_s:
            k_min = self._effective_kmin(rem_B, len(cold_by_s))
            keep_q: Set[Tuple[int, int, int]] = set()
            overflow: List[Tuple[float, int, int, int]] = []
            for s, lst in cold_by_s.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:k_min]:
                    keep_q.add((s, item[3], item[4]))
                for item in lst[k_min:]:
                    overflow.append((item[0], s, item[3], item[4]))
            if len(keep_q) > rem_B:
                ks = sorted(
                    (
                        self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau),
                        s, r, o,
                    )
                    for s, r, o in keep_q
                )
                ks.reverse()
                keep_q = {(s, r, o) for _, s, r, o in ks[:rem_B]}
            else:
                r_slots = rem_B - len(keep_q)
                if r_slots > 0 and overflow:
                    overflow.sort(key=lambda x: -x[0])
                    for _, s, r, o in overflow[:r_slots]:
                        keep_q.add((s, r, o))
            quota: Dict[int, int] = defaultdict(int)
            for s, _r, _o in keep_q:
                quota[s] += 1
            for s, q_s in quota.items():
                lst = cold_by_s.get(s)
                if not lst:
                    continue
                self._sort_cold_list_sr(lst)
                for _eff, _c, _lt, r, o, val in lst[:q_s]:
                    new_sr[(s, r)][o] = val
                    new_cnt += 1

        self.sr_state = new_sr
        self._sr_count = new_cnt

    def _prune_pair_state(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, int]]],
        cur_count: int,
        tau: float,
        current_t: int,
    ) -> Tuple[Dict[int, Dict[int, Tuple[int, float, int]]], int]:
        return self._prune_aux(state, cur_count, tau, current_t)

    def _prune_aux(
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
        hot_cap = int(B * self.hot_cap_ratio)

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
            k_min = self._effective_kmin(rem_B, len(cold_by_k))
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


def run_setting(
    name: str,
    ds: ICEWS14Dataset,
    pct: float,
    alpha: float,
    hot_window: int,
    tau_sr: float,
) -> Dict[str, Any]:
    tau_s = tau_sr * (20.0 / 30.0)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * pct))
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    t_test_start = min(q.t for q in ds.test)

    print(f"\n  --- {name} @ {pct*100:.0f}% (B={B:,}, alpha={alpha}, W_hot={hot_window}, tau={tau_sr}) ---", flush=True)
    arms: Dict[str, Any] = {}
    ranks: Dict[str, Tuple[List[int], List[int]]] = {}
    for ck in ("count", "t_last", "decay", "random"):
        m = ColdKeyAblationLSM(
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
            cold_key=ck,
        )
        m.ingest_raw(ds.train, update_fallback=True)
        m.ingest_raw(ds.valid, update_fallback=False)
        m.enforce_budget(t_test_start)

        r_all: List[int] = []
        r_tail: List[int] = []
        for t, dq in test_by_t:
            qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
            for q in dq:
                key = (q.s, q.r)
                if key not in qcache:
                    qcache[key] = m.score_query(q.s, q.r, t)
                rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], m.fallback_order)
                r_all.append(rk)
                if q.s in tail_subjects:
                    r_tail.append(rk)
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)

        sa = summarize_ranks(r_all)
        st = summarize_ranks(r_tail)
        arms[ck] = {
            "mrr": round(sa["mrr"], 4),
            "hits@1": round(sa["hits@1"], 4),
            "hits@10": round(sa["hits@10"], 4),
            "tail_mrr": round(st["mrr"], 4),
            "end_subj_cov_pct": m.subject_coverage(all_hist_subjects),
        }
        ranks[ck] = (r_all, r_tail)
        print(
            f"    [cold_key={ck:6s}] MRR={arms[ck]['mrr']:.4f} | Tail={arms[ck]['tail_mrr']:.4f} | "
            f"H@1={arms[ck]['hits@1']:.4f} | cov={arms[ck]['end_subj_cov_pct']:5.1f}%",
            flush=True,
        )

    cis = {
        "count_minus_decay_all": paired_bootstrap_ci(ranks["count"][0], ranks["decay"][0]),
        "count_minus_tlast_all": paired_bootstrap_ci(ranks["count"][0], ranks["t_last"][0]),
        "decay_minus_tlast_all": paired_bootstrap_ci(ranks["decay"][0], ranks["t_last"][0]),
        "decay_minus_tlast_tail": paired_bootstrap_ci(ranks["decay"][1], ranks["t_last"][1]),
        "decay_minus_count_all": paired_bootstrap_ci(ranks["decay"][0], ranks["count"][0]),
        "tlast_minus_count_all": paired_bootstrap_ci(ranks["t_last"][0], ranks["count"][0]),
    }
    print(
        f"    CIs: count-tlast={cis['count_minus_tlast_all']['mrr_diff']:+.4f} "
        f"[{cis['count_minus_tlast_all']['ci_lo']:+.4f},{cis['count_minus_tlast_all']['ci_hi']:+.4f}] | "
        f"decay-tlast={cis['decay_minus_tlast_all']['mrr_diff']:+.4f} "
        f"[{cis['decay_minus_tlast_all']['ci_lo']:+.4f},{cis['decay_minus_tlast_all']['ci_hi']:+.4f}]",
        flush=True,
    )
    return {"budget_cap": B, "alpha": alpha, "hot_window": hot_window, "tau_sr": tau_sr, "arms": arms, "cis": cis}


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "paper22_cold_key_ablation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}

    specs = [
        ("ICEWS14_5pct_a35", "icews14", 0.05, 0.35, 14, 30.0),
        ("ICEWS18_5pct_a35", "icews18", 0.05, 0.35, 14, 30.0),
        ("ICEWS05-15_5pct_a35", "icews0515", 0.05, 0.35, 14, 30.0),
        ("YAGO_2pct_a35", "yago", 0.02, 0.35, 1, 0.5),
        ("YAGO_2pct_a98", "yago", 0.02, 0.98, 1, 0.5),
        ("WIKI_1pct_a35", "wiki", 0.01, 0.35, 1, 1.0),
        ("WIKI_1pct_a98", "wiki", 0.01, 0.98, 1, 1.0),
    ]
    ds_cache: Dict[str, ICEWS14Dataset] = {}
    for label, folder, pct, alpha, hw, tau in specs:
        if folder not in ds_cache:
            ds_cache[folder] = ICEWS14Dataset(root / "data" / folder)
        report[label] = run_setting(label, ds_cache[folder], pct, alpha, hw, tau)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEXP-2 DONE in {report['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
