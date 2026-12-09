"""
Adaptive L0 Hot-Cap Ablation for Two-Tier LSM-TKG on State-Persistent Graphs (YAGO & WIKI).

Tests whether relaxing the ICEWS-specific `hot_cap = 0.35 * B` cap (to 0.75, 0.90, 0.95, 1.00,
and testing min_per_subj=1 vs 3) allows `twotier_decay_online` to match/beat `global_decay_online`
on Overall MRR while preserving its large Tail MRR advantage.
"""
from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import OnlineTwoTierLSMBackbone
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


class AdaptiveTwoTierLSMBackbone(OnlineTwoTierLSMBackbone):
    """OnlineTwoTierLSMBackbone with configurable hot_cap_ratio."""

    def __init__(self, *args: Any, hot_cap_ratio: float = 0.90, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.hot_cap_ratio = hot_cap_ratio

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        if self.evict_mode not in ("twotier_decay", "twotier_count"):
            super()._prune_sr(current_t)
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
            k_min = self.min_per_subj
            keep_q: Set[Tuple[int, int, int]] = set()
            overflow_tt: List[Tuple[float, int, int, int]] = []
            for s, lst in cold_by_s.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:k_min]:
                    keep_q.add((s, item[3], item[4]))
                for item in lst[k_min:]:
                    overflow_tt.append((item[0], s, item[3], item[4]))
            if len(keep_q) > rem_B:
                ks = sorted(
                    (
                        (self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau), s, r, o)
                        for s, r, o in keep_q
                    ),
                    reverse=True,
                )
                keep_q = {(s, r, o) for _, s, r, o in ks[:rem_B]}
            else:
                r_slots = rem_B - len(keep_q)
                if r_slots > 0 and overflow_tt:
                    overflow_tt.sort(key=lambda x: -x[0])
                    for _, s, r, o in overflow_tt[:r_slots]:
                        keep_q.add((s, r, o))
            quota: Dict[int, int] = defaultdict(int)
            for s, _r, _o in keep_q:
                quota[s] += 1

            use_count = self.evict_mode == "twotier_count"
            for s, q_s in quota.items():
                lst = cold_by_s.get(s)
                if not lst:
                    continue
                if use_count:
                    lst.sort(key=lambda x: (-x[1], -x[2]))
                else:
                    lst.sort(key=lambda x: (-x[0], -x[2]))
                for _eff, _c, _lt, r, o, val in lst[:q_s]:
                    new_sr[(s, r)][o] = val
                    new_cnt += 1

        self.sr_state = new_sr
        self._sr_count = new_cnt


def eval_config(
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_subjects: Set[int],
    all_hist_subjects: Set[int],
    budget: int,
    tau_sr: float,
    hot_cap_ratio: float,
    min_per_subj: int,
) -> Dict[str, Any]:
    tau_s = tau_sr * (20.0 / 30.0)
    t_test_start = min(q.t for q in ds.test)
    model = AdaptiveTwoTierLSMBackbone(
        ds.num_entities,
        max_edges=budget,
        evict_mode="twotier_decay",
        min_per_subj=min_per_subj,
        hot_window=1,
        tau_sr=tau_sr,
        tau_s=tau_s,
        tau_inv=tau_s,
        hot_cap_ratio=hot_cap_ratio,
    )
    model.ingest_raw(ds.train, update_fallback=True)
    model.ingest_raw(ds.valid, update_fallback=False)
    model.enforce_budget(t_test_start)

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    for t, day_quads in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in day_quads:
            key = (q.s, q.r)
            if key not in qcache:
                qcache[key] = model.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], model.fallback_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        model.ingest_raw(day_quads, update_fallback=False)
        model.enforce_budget(t)

    end_cov = model.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    del model
    gc.collect()
    return {
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": end_cov,
    }


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "wiki_yago_adaptive_hotcap_report.json"

    specs = [
        ("YAGO", "yago", 0.5, [0.05, 0.02]),
        ("WIKI", "wiki", 1.0, [0.02, 0.01]),
    ]
    report: Dict[str, Any] = {}

    for name, folder, tau_sr, pcts in specs:
        print(f"\n{'='*72}\nAdaptive Hot-Cap Sweep: {name} (tau_sr={tau_sr})\n{'='*72}", flush=True)
        ds = ICEWS14Dataset(root / "data" / folder)
        test_by_t = ds.group_by_time(ds.test)
        filter_idx = build_time_filter_index(ds.test)
        hist = ds.train + ds.valid
        n_hist = len(hist)
        deg = Counter(q.s for q in hist)
        all_hist_subjects = set(deg.keys())
        tail_subjects = {s for s, d in deg.items() if d <= 10}

        report[name] = {}
        for pct in pcts:
            bkey = f"{int(pct * 100)}%"
            B = max(1, int(n_hist * pct))
            report[name][bkey] = {}
            print(f"  --- Budget {bkey} (B={B:,}) ---", flush=True)
            for hcr in (0.35, 0.75, 0.90, 0.98):
                for kmin in (1, 3):
                    label = f"hotcap={hcr:.2f}_kmin={kmin}"
                    r = eval_config(
                        ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
                        B, tau_sr, hot_cap_ratio=hcr, min_per_subj=kmin,
                    )
                    report[name][bkey][label] = r
                    print(
                        f"    [{label:22s}] MRR={r['mrr']:.4f} | H@1={r['hits@1']:.4f} | "
                        f"H@10={r['hits@10']:.4f} | Tail={r['tail_mrr']:.4f} | cov={r['end_subj_cov_pct']:5.1f}%",
                        flush=True,
                    )

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
