"""
P0 Revision Control Experiments (Strict Causal Streaming, Pure CPU):
  P0-1: Adaptive k_min* = clip(floor(B_cold / |S_cold|), 1, 3) & k_min in {1, 2, 3}
        vs. Hot-Pinned 1-slot + Global LFU across ICEWS14/18/05-15 (5% & 20%)
        AND cross-domain failure check of 1-slot + Global LFU on YAGO (2%) & WIKI (1%).
  P0-2: True Full-Lifecycle Streaming RAM Profile (day-by-day compaction during train+valid
        as well as test) to eliminate bulk pre-load peak RAM artifacts in Table 3.
  P0-3: Zero-Leakage Automatic Regime Router using valid-split t-1 continuation rate rho_1
        across all 5 benchmarks (ICEWS14, ICEWS18, ICEWS05-15, YAGO, WIKI).
"""
from __future__ import annotations

import gc
import json
import math
import time
import tracemalloc
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Set, Tuple

import numpy as np

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import (
    OnlineSlidingWindowBackbone,
    OnlineTwoTierLSMBackbone,
    percentile,
)
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


def paired_bootstrap_ci(
    ranks_a: List[int], ranks_b: List[int], n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    rr_diff = (1.0 / a) - (1.0 / b)
    rng = np.random.default_rng(seed)
    n = len(a)
    bs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bs[i] = rr_diff[idx].mean()
    return {
        "mrr_diff": round(float(rr_diff.mean()), 4),
        "ci_lo": round(float(np.percentile(bs, 2.5)), 4),
        "ci_hi": round(float(np.percentile(bs, 97.5)), 4),
    }


class FlexibleTwoTierLSM(OnlineTwoTierLSMBackbone):
    """
    Extends OnlineTwoTierLSMBackbone with:
      - configurable hot_cap_ratio (alpha)
      - adaptive_kmin: if True, sets k_min = clip(floor(B_cold / |S_cold|), 1, 3)
      - evict_mode="hot_1slot_lfu": Hot Pinning (alpha) + 1-slot/subject + Global LFU
    """

    def __init__(
        self,
        num_entities: int,
        max_edges: int | None,
        evict_mode: str = "twotier_count",
        min_per_subj: int = 3,
        adaptive_kmin: bool = False,
        hot_window: int = 14,
        hot_cap_ratio: float = 0.35,
        tau_sr: float = 30.0,
        tau_s: float = 20.0,
        tau_inv: float = 20.0,
    ) -> None:
        super().__init__(
            num_entities=num_entities,
            max_edges=max_edges,
            evict_mode=evict_mode,
            min_per_subj=min_per_subj,
            hot_window=hot_window,
            tau_sr=tau_sr,
            tau_s=tau_s,
            tau_inv=tau_inv,
        )
        self.adaptive_kmin = adaptive_kmin
        self.hot_cap_ratio = hot_cap_ratio
        self.kmin_used_log: List[int] = []

    def _effective_kmin(self, rem_B: int, num_cold_subjs: int) -> int:
        if not self.adaptive_kmin:
            return self.min_per_subj
        if num_cold_subjs <= 0:
            return 1
        return max(1, min(3, rem_B // num_cold_subjs))

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        exp = math.exp
        tau = self.tau_sr
        mode = self.evict_mode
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
            if mode == "hot_1slot_lfu":
                # 1-slot per subject (by C_total, t_last) + Global LFU for remaining slots
                floor_items: List[Tuple[int, int, int, int, int, Tuple[int, float, int]]] = []
                overflow: List[Tuple[int, int, int, int, int, Tuple[int, float, int]]] = []
                for s, lst in cold_by_s.items():
                    lst.sort(key=lambda x: (-x[1], -x[2]))
                    best = lst[0]
                    floor_items.append((best[1], best[2], s, best[3], best[4], best[5]))
                    for item in lst[1:]:
                        overflow.append((item[1], item[2], s, item[3], item[4], item[5]))
                if len(floor_items) > rem_B:
                    floor_items.sort(key=lambda x: (-x[0], -x[1]))
                    chosen = floor_items[:rem_B]
                else:
                    chosen = list(floor_items)
                    r_slots = rem_B - len(chosen)
                    if r_slots > 0 and overflow:
                        overflow.sort(key=lambda x: (-x[0], -x[1]))
                        chosen.extend(overflow[:r_slots])
                for _c, _lt, s, r, o, val in chosen:
                    new_sr[(s, r)][o] = val
                    new_cnt += 1
            else:
                k_min = self._effective_kmin(rem_B, len(cold_by_s))
                self.kmin_used_log.append(k_min)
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
                            self.sr_state[(s, r)][o][1]
                            * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau),
                            s,
                            r,
                            o,
                        )
                        for s, r, o in keep_q
                    )
                    ks.reverse()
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
                use_count = mode == "twotier_count"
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
        mode = self.evict_mode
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
            if mode == "hot_1slot_lfu":
                floor_items: List[Tuple[int, int, int, int, Tuple[int, float, int]]] = []
                overflow: List[Tuple[int, int, int, int, Tuple[int, float, int]]] = []
                for k, lst in cold_by_k.items():
                    lst.sort(key=lambda x: (-x[1], -x[2]))
                    best = lst[0]
                    floor_items.append((best[1], best[2], k, best[3], best[4]))
                    for item in lst[1:]:
                        overflow.append((item[1], item[2], k, item[3], item[4]))
                if len(floor_items) > rem_B:
                    floor_items.sort(key=lambda x: (-x[0], -x[1]))
                    chosen = floor_items[:rem_B]
                else:
                    chosen = list(floor_items)
                    r_slots = rem_B - len(chosen)
                    if r_slots > 0 and overflow:
                        overflow.sort(key=lambda x: (-x[0], -x[1]))
                        chosen.extend(overflow[:r_slots])
                for _c, _lt, k, v, val in chosen:
                    new_st[k][v] = val
                    new_cnt += 1
            else:
                k_min = self._effective_kmin(rem_B, len(cold_by_k))
                keep_q: Set[Tuple[int, int]] = set()
                overflow_tt: List[Tuple[float, int, int]] = []
                for k, lst in cold_by_k.items():
                    lst.sort(key=lambda x: -x[0])
                    for item in lst[:k_min]:
                        keep_q.add((k, item[3]))
                    for item in lst[k_min:]:
                        overflow_tt.append((item[0], k, item[3]))
                if len(keep_q) > rem_B:
                    ks = sorted(
                        (
                            state[k][v][1] * exp(-(current_t - state[k][v][0]) / tau),
                            k,
                            v,
                        )
                        for k, v in keep_q
                    )
                    ks.reverse()
                    keep_q = {(k, v) for _, k, v in ks[:rem_B]}
                else:
                    r_slots = rem_B - len(keep_q)
                    if r_slots > 0 and overflow_tt:
                        overflow_tt.sort(key=lambda x: -x[0])
                        for _, k, v in overflow_tt[:r_slots]:
                            keep_q.add((k, v))
                quota: Dict[int, int] = defaultdict(int)
                for k, _v in keep_q:
                    quota[k] += 1
                use_count = mode == "twotier_count"
                for k, q_k in quota.items():
                    lst = cold_by_k.get(k)
                    if not lst:
                        continue
                    if use_count:
                        lst.sort(key=lambda x: (-x[1], -x[2]))
                    else:
                        lst.sort(key=lambda x: (-x[0], -x[2]))
                    for _eff, _c, _lt, v, val in lst[:q_k]:
                        new_st[k][v] = val
                        new_cnt += 1

        return new_st, new_cnt


def eval_flex_arm(
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_subjects: Set[int],
    all_hist_subjects: Set[int],
    budget: int,
    evict_mode: str,
    min_per_subj: int = 3,
    adaptive_kmin: bool = False,
    hot_window: int = 14,
    hot_cap_ratio: float = 0.35,
    tau_sr: float = 30.0,
    tau_s: float = 20.0,
    tau_inv: float = 20.0,
) -> Tuple[Dict[str, Any], List[int], List[int]]:
    t_test_start = min(q.t for q in ds.test)
    model = FlexibleTwoTierLSM(
        num_entities=ds.num_entities,
        max_edges=budget,
        evict_mode=evict_mode,
        min_per_subj=min_per_subj,
        adaptive_kmin=adaptive_kmin,
        hot_window=hot_window,
        hot_cap_ratio=hot_cap_ratio,
        tau_sr=tau_sr,
        tau_s=tau_s,
        tau_inv=tau_inv,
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

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    res = {
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": model.subject_coverage(all_hist_subjects),
    }
    if model.kmin_used_log:
        res["kmin_min_used"] = min(model.kmin_used_log)
        res["kmin_max_used"] = max(model.kmin_used_log)
    return res, ranks_all, ranks_tail


def run_p0_3_regime_router(root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 72 + "\n[P0-3] Zero-Leakage Validation Regime Router (rho_1)\n" + "=" * 72, flush=True)
    datasets = [
        ("ICEWS14", "icews14", "bursty_event"),
        ("ICEWS18", "icews18", "bursty_event"),
        ("ICEWS05-15", "icews0515", "bursty_event"),
        ("YAGO", "yago", "state_persistent"),
        ("WIKI", "wiki", "state_persistent"),
    ]
    out: Dict[str, Any] = {}
    for name, folder, expected in datasets:
        ds = ICEWS14Dataset(root / "data" / folder)
        # Compute rho_1 strictly on train+valid (zero test leakage!)
        pre_by_t = ds.group_by_time(ds.train + ds.valid)
        valid_ts = {q.t for q in ds.valid}
        prev_edges: Set[Tuple[int, int, int]] = set()
        valid_cont_rates: List[float] = []
        valid_num = 0
        valid_den = 0
        for t, quads in pre_by_t:
            cur_edges = {(q.s, q.r, q.o) for q in quads}
            if t in valid_ts and prev_edges and cur_edges:
                inter = len(cur_edges & prev_edges)
                valid_cont_rates.append(inter / len(cur_edges))
                valid_num += inter
                valid_den += len(cur_edges)
            prev_edges = cur_edges

        rho1_macro = float(np.mean(valid_cont_rates)) if valid_cont_rates else 0.0
        rho1_micro = valid_num / max(1, valid_den)
        unique_triples = len({(q.s, q.r, q.o) for q in ds.train + ds.valid})
        dedup_pct = 100.0 * unique_triples / max(1, len(ds.train) + len(ds.valid))

        predicted = "state_persistent" if rho1_micro > 0.50 else "bursty_event"
        routed_cfg = (
            {"cold_key": "M_fast", "alpha": 0.98, "hot_window": 1}
            if predicted == "state_persistent"
            else {"cold_key": "C_total", "alpha": 0.35, "hot_window": 14}
        )
        out[name] = {
            "valid_rho1_micro": round(rho1_micro, 4),
            "valid_rho1_macro": round(rho1_macro, 4),
            "pre_test_unique_pct": round(dedup_pct, 2),
            "predicted_regime": predicted,
            "expected_regime": expected,
            "exact_match": predicted == expected,
            "routed_config": routed_cfg,
        }
        print(
            f"  [{name:10s}] valid rho_1(micro/macro)={rho1_micro:.4f}/{rho1_macro:.4f} | "
            f"unique={dedup_pct:5.1f}% -> {predicted:16s} (match={predicted == expected})",
            flush=True,
        )
    return out


def run_p0_1_adaptive_kmin_and_lfu(root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 72 + "\n[P0-1] Adaptive k_min* & Cross-Domain 1-slot Global LFU Controls\n" + "=" * 72, flush=True)
    out: Dict[str, Any] = {"icews": {}, "state_graphs": {}}

    for name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        ds = ICEWS14Dataset(root / "data" / folder)
        test_by_t = ds.group_by_time(ds.test)
        filter_idx = build_time_filter_index(ds.test)
        hist = ds.train + ds.valid
        n_hist = len(hist)
        deg = Counter(q.s for q in hist)
        all_hist_subjects = set(deg.keys())
        tail_subjects = {s for s, d in deg.items() if d <= 10}

        out["icews"][name] = {"pre_test_subjects": len(all_hist_subjects), "budgets": {}}
        for pct in (0.05, 0.20):
            bkey = f"{int(pct * 100)}%"
            B = max(1, int(n_hist * pct))
            print(f"  --- {name} @ {bkey} (B={B:,}, |S|={len(all_hist_subjects):,}) ---", flush=True)
            arms_res: Dict[str, Any] = {}
            ranks_map: Dict[str, Tuple[List[int], List[int]]] = {}
            specs = [
                ("hot_1slot_lfu", "hot_1slot_lfu", 1, False),
                ("lsm_kmin1", "twotier_count", 1, False),
                ("lsm_kmin2", "twotier_count", 2, False),
                ("lsm_kmin3", "twotier_count", 3, False),
                ("lsm_adaptive_kmin", "twotier_count", 3, True),
            ]
            for label, mode, km, adapt in specs:
                r, ra, rt = eval_flex_arm(
                    ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
                    budget=B, evict_mode=mode, min_per_subj=km, adaptive_kmin=adapt,
                    hot_window=14, hot_cap_ratio=0.35, tau_sr=30.0, tau_s=20.0, tau_inv=20.0,
                )
                arms_res[label] = r
                ranks_map[label] = (ra, rt)
                extra = f" kmin=[{r['kmin_min_used']},{r['kmin_max_used']}]" if "kmin_min_used" in r else ""
                print(
                    f"    [{label:20s}] MRR={r['mrr']:.4f} | Tail={r['tail_mrr']:.4f} | "
                    f"cov={r['end_subj_cov_pct']:5.1f}%{extra}",
                    flush=True,
                )
            ci_adapt_vs_k3 = paired_bootstrap_ci(ranks_map["lsm_adaptive_kmin"][0], ranks_map["lsm_kmin3"][0])
            ci_adapt_vs_lfu = paired_bootstrap_ci(ranks_map["lsm_adaptive_kmin"][0], ranks_map["hot_1slot_lfu"][0])
            ci_adapt_vs_lfu_tail = paired_bootstrap_ci(ranks_map["lsm_adaptive_kmin"][1], ranks_map["hot_1slot_lfu"][1])
            out["icews"][name]["budgets"][bkey] = {
                "budget_cap": B,
                "arms": arms_res,
                "ci_adaptive_vs_kmin3": ci_adapt_vs_k3,
                "ci_adaptive_vs_hot_1slot_lfu_all": ci_adapt_vs_lfu,
                "ci_adaptive_vs_hot_1slot_lfu_tail": ci_adapt_vs_lfu_tail,
            }

    # State-persistent graphs: YAGO (2%, tau=0.5) & WIKI (1%, tau=1.0)
    state_specs = [
        ("YAGO", "yago", 0.02, 0.5),
        ("WIKI", "wiki", 0.01, 1.0),
    ]
    for name, folder, pct, tau_sr in state_specs:
        tau_s = tau_sr * (20.0 / 30.0)
        ds = ICEWS14Dataset(root / "data" / folder)
        test_by_t = ds.group_by_time(ds.test)
        filter_idx = build_time_filter_index(ds.test)
        hist = ds.train + ds.valid
        n_hist = len(hist)
        B = max(1, int(n_hist * pct))
        deg = Counter(q.s for q in hist)
        all_hist_subjects = set(deg.keys())
        tail_subjects = {s for s, d in deg.items() if d <= 10}
        bkey = f"{int(pct * 100)}%"
        print(f"  --- {name} @ {bkey} (B={B:,}, tau={tau_sr}yr) ---", flush=True)
        arms_res = {}
        ranks_map = {}
        specs = [
            ("hot_1slot_lfu_a35", "hot_1slot_lfu", 1, False, 0.35),
            ("hot_1slot_lfu_a98", "hot_1slot_lfu", 1, False, 0.98),
            ("lsm_decay_kmin3_a98", "twotier_decay", 3, False, 0.98),
            ("lsm_decay_adapt_a98", "twotier_decay", 3, True, 0.98),
        ]
        for label, mode, km, adapt, alpha in specs:
            r, ra, rt = eval_flex_arm(
                ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects,
                budget=B, evict_mode=mode, min_per_subj=km, adaptive_kmin=adapt,
                hot_window=1, hot_cap_ratio=alpha, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
            )
            arms_res[label] = r
            ranks_map[label] = (ra, rt)
            print(
                f"    [{label:22s}] MRR={r['mrr']:.4f} | Tail={r['tail_mrr']:.4f} | "
                f"H@1={r['hits@1']:.4f} | cov={r['end_subj_cov_pct']:5.1f}%",
                flush=True,
            )
        out["state_graphs"][name] = {
            "budget_key": bkey,
            "budget_cap": B,
            "tau_sr": tau_sr,
            "arms": arms_res,
            "ci_lsm_adapt_vs_lfu_a35": paired_bootstrap_ci(
                ranks_map["lsm_decay_adapt_a98"][0], ranks_map["hot_1slot_lfu_a35"][0]
            ),
            "ci_lsm_adapt_vs_lfu_a98": paired_bootstrap_ci(
                ranks_map["lsm_decay_adapt_a98"][0], ranks_map["hot_1slot_lfu_a98"][0]
            ),
        }
    return out


def measure_true_streaming_lifecycle(
    arm_name: str,
    ds: ICEWS14Dataset,
    pre_by_t: List[Tuple[int, List[Quad]]],
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_subjects: Set[int],
    budget: int | None,
    evict_mode: str,
) -> Dict[str, Any]:
    """
    True full-lifecycle streaming: ingest train+valid day-by-day and enforce budget daily
    (no uncompacted bulk load!), then replay test day-by-day.
    Measures both exact MRR/Tail-MRR and true full-lifecycle tracemalloc steady & peak RAM.
    """
    # Build train fallback order deterministically once
    obj_freq: Counter[int] = Counter(q.o for q in ds.train)
    ordered = [e for e, _ in obj_freq.most_common()]
    seen = set(ordered)
    for e in range(ds.num_entities):
        if e not in seen:
            ordered.append(e)
    fb_order = {e: idx for idx, e in enumerate(ordered)}

    # Pass 1: Accuracy under true full-lifecycle streaming compaction
    if arm_name == "raw_unbounded":
        m: Any = RecencyBackbone(ds.num_entities)
        for _t, dq in pre_by_t:
            m.ingest(dq, update_fallback=False)
        m.fallback_order = fb_order
    elif arm_name == "sw_online":
        assert budget is not None
        m = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget)
        for _t, dq in pre_by_t:
            m.ingest(dq, update_fallback=False)
        m.fallback_order = fb_order
    else:
        m = OnlineTwoTierLSMBackbone(
            ds.num_entities, max_edges=budget, evict_mode=evict_mode, min_per_subj=3, hot_window=14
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
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], m.fallback_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        if arm_name in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
        else:
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    del m
    gc.collect()

    # Pass 2: True full-lifecycle tracemalloc RAM (no bulk pre-load!)
    gc.collect()
    tracemalloc.start()
    if arm_name == "raw_unbounded":
        m2: Any = RecencyBackbone(ds.num_entities)
        for _t, dq in pre_by_t:
            m2.ingest(dq, update_fallback=False)
    elif arm_name == "sw_online":
        assert budget is not None
        m2 = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget)
        for _t, dq in pre_by_t:
            m2.ingest(dq, update_fallback=False)
    else:
        m2 = OnlineTwoTierLSMBackbone(
            ds.num_entities, max_edges=budget, evict_mode=evict_mode, min_per_subj=3, hot_window=14
        )
        for t, dq in pre_by_t:
            m2.ingest_raw(dq, update_fallback=False)
            m2.enforce_budget(t)

    for t, dq in test_by_t[:30]:
        if arm_name in ("raw_unbounded", "sw_online"):
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            m2.enforce_budget(t)

    gc.collect()
    end_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()
    mb = 1024.0 * 1024.0
    return {
        "mrr": round(s_all["mrr"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "steady_ram_mb": round(end_b / mb, 2),
        "peak_ram_mb": round(peak_b / mb, 2),
    }


def run_p0_2_true_streaming_ram(root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 72 + "\n[P0-2] True Full-Lifecycle Streaming RAM Profile\n" + "=" * 72, flush=True)
    out: Dict[str, Any] = {}
    for name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        ds = ICEWS14Dataset(root / "data" / folder)
        pre_by_t = ds.group_by_time(ds.train + ds.valid)
        test_by_t = ds.group_by_time(ds.test)
        filter_idx = build_time_filter_index(ds.test)
        hist = ds.train + ds.valid
        n_hist = len(hist)
        deg = Counter(q.s for q in hist)
        tail_subjects = {s for s, d in deg.items() if d <= 10}

        out[name] = {}
        r_raw = measure_true_streaming_lifecycle(
            "raw_unbounded", ds, pre_by_t, test_by_t, filter_idx, tail_subjects, None, "none"
        )
        out[name]["raw_unbounded"] = r_raw
        print(
            f"  [{name:10s}] raw_unbounded  | MRR={r_raw['mrr']:.4f} | "
            f"RAM(steady/peak)={r_raw['steady_ram_mb']:5.1f}/{r_raw['peak_ram_mb']:5.1f} MB",
            flush=True,
        )
        for pct in (0.20, 0.05):
            bkey = f"{int(pct * 100)}%"
            B = max(1, int(n_hist * pct))
            out[name][bkey] = {"budget_cap": B}
            for arm, mode in [("sw_online", "sw"), ("twotier_count_online", "twotier_count")]:
                r = measure_true_streaming_lifecycle(
                    arm, ds, pre_by_t, test_by_t, filter_idx, tail_subjects, B, mode
                )
                out[name][bkey][arm] = r
                print(
                    f"  [{name:10s}] {bkey:3s} {arm:20s} | MRR={r['mrr']:.4f} | Tail={r['tail_mrr']:.4f} | "
                    f"RAM(steady/peak)={r['steady_ram_mb']:5.1f}/{r['peak_ram_mb']:5.1f} MB",
                    flush=True,
                )
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "revision_p0_controls_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    report: Dict[str, Any] = {}
    report["p0_3_regime_router"] = run_p0_3_regime_router(root)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["p0_1_adaptive_kmin_and_lfu"] = run_p0_1_adaptive_kmin_and_lfu(root)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["p0_2_true_streaming_ram"] = run_p0_2_true_streaming_ram(root)
    report["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL P0 CPU REVISION EXPERIMENTS DONE in {report['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
