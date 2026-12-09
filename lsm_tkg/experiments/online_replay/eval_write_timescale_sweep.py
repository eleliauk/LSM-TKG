"""
Decisive ACL Rebuttal / Revision Experiment (Local CPU, ~2 min):
  1. Independent Write-Timescale Sweep (FIXED tau_read = 30d, FIXED L0 Hot Pinning + Per-Subject Quota):
       tau_write in {30d, 90d, 365d, inf (C_total)}
     + Hot-Pinned Global LFU (same L0 hot pinning, NO per-subject quota)
     across ICEWS14, ICEWS18, ICEWS05-15 at strict online 5% daily budget.
  2. Exact 1,000-sample Paired Bootstrap 95% CI for Table 3:
       LSM-TKG (tau_write = inf) vs. LSM-TKG (tau_write = 30d)
     across ALL 6 cells (3 datasets x 20% & 5% strict online budgets).
  3. Exact verification of hard-capped L0_ring (|L0_ring| <= floor(0.35 * B)) daily maximums.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Set, Tuple

import numpy as np

from data_loader import ICEWS14Dataset, Quad
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


def paired_bootstrap_ci(ranks_a: List[int], ranks_b: List[int], n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    rr_diff = (1.0 / a) - (1.0 / b)
    rng = np.random.default_rng(seed)
    n = len(a)
    # Chunked bootstrap to keep memory small even for 69K facts
    bs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bs[i] = rr_diff[idx].mean()
    return {
        "mrr_diff": round(float(rr_diff.mean()), 4),
        "ci_lo": round(float(np.percentile(bs, 2.5)), 4),
        "ci_hi": round(float(np.percentile(bs, 97.5)), 4),
    }


class DecoupledTimescaleLSM:
    """
    Strictly bounded online LSM-TKG where:
      - Read scoring kernel is FIXED at tau_read = 30d (sr), 20d (s), 20d (inv).
      - Cold write-eviction kernel tau_write is INDEPENDENTLY parameterized:
          tau_write in {30.0, 90.0, 365.0, None (infinity = C_total)}.
      - Optional global_lfu=True removes per-subject quota while keeping IDENTICAL L0 hot pinning.
      - L0_ring raw-event buffer is ALSO hard-capped at floor(alpha * B) raw events.
    """

    def __init__(
        self,
        num_entities: int,
        max_edges: int,
        tau_write: float | None,
        global_lfu: bool = False,
        min_per_subj: int = 3,
        hot_window: int = 14,
        alpha: float = 0.35,
    ) -> None:
        self.num_entities = num_entities
        self.max_edges = max_edges
        self.tau_write = tau_write
        self.global_lfu = global_lfu
        self.min_per_subj = min_per_subj
        self.hot_window = hot_window
        self.alpha = alpha
        self.hot_cap = int(max_edges * alpha)

        # Fixed read-time scoring hyperparameters
        self.w_sr, self.w_s, self.w_inv = 1.0, 0.25, 0.15
        self.tau_sr, self.tau_s, self.tau_inv = 30.0, 20.0, 20.0

        # Hard-capped L0_ring (strictly <= hot_cap raw events AND age <= hot_window)
        self.l0_ring: Deque[Quad] = deque()
        self.max_l0_seen = 0

        # L1 states: (t_last, M_read, M_write)
        self.sr_state: Dict[Tuple[int, int], Dict[int, Tuple[int, float, float]]] = defaultdict(dict)
        self.s_state: Dict[int, Dict[int, Tuple[int, float, float]]] = defaultdict(dict)
        self.o_state: Dict[int, Dict[int, Tuple[int, float, float]]] = defaultdict(dict)
        self._sr_count = 0
        self._s_count = 0
        self._o_count = 0

        self.obj_freq: Counter[int] = Counter()
        self.fallback_order: Dict[int, int] = {}

    def ingest_raw(self, quads: List[Quad], update_fallback: bool = False) -> None:
        exp = math.exp
        tau_sr, tau_s, tau_inv = self.tau_sr, self.tau_s, self.tau_inv
        tw = self.tau_write
        max_t = -1
        for q in quads:
            s, r, o, t = q.s, q.r, q.o, q.t
            if t > max_t:
                max_t = t
            self.l0_ring.append(q)
            if len(self.l0_ring) > self.hot_cap:
                self.l0_ring.popleft()

            # Primary (s, r, o)
            d_sr = self.sr_state[(s, r)]
            prev = d_sr.get(o)
            if prev is None:
                d_sr[o] = (t, 1.0, 1.0)
                self._sr_count += 1
            else:
                lt, mr, mw = prev
                dt = t - lt
                new_mw = (mw + 1.0) if tw is None else (mw * exp(-dt / tw) + 1.0)
                d_sr[o] = (t, mr * exp(-dt / tau_sr) + 1.0, new_mw)

            # Aux s -> o
            d_s = self.s_state[s]
            prev = d_s.get(o)
            if prev is None:
                d_s[o] = (t, 1.0, 1.0)
                self._s_count += 1
            else:
                lt, mr, mw = prev
                dt = t - lt
                new_mw = (mw + 1.0) if tw is None else (mw * exp(-dt / tw) + 1.0)
                d_s[o] = (t, mr * exp(-dt / tau_s) + 1.0, new_mw)

            # Aux o -> s
            d_o = self.o_state[o]
            prev = d_o.get(s)
            if prev is None:
                d_o[s] = (t, 1.0, 1.0)
                self._o_count += 1
            else:
                lt, mr, mw = prev
                dt = t - lt
                new_mw = (mw + 1.0) if tw is None else (mw * exp(-dt / tw) + 1.0)
                d_o[s] = (t, mr * exp(-dt / tau_inv) + 1.0, new_mw)

            if update_fallback:
                self.obj_freq[o] += 1

        if max_t >= 0:
            cutoff = max_t - self.hot_window
            while self.l0_ring and self.l0_ring[0].t <= cutoff:
                self.l0_ring.popleft()
            if len(self.l0_ring) > self.max_l0_seen:
                self.max_l0_seen = len(self.l0_ring)

        if update_fallback:
            ordered = [e for e, _ in self.obj_freq.most_common()]
            seen = set(ordered)
            for e in range(self.num_entities):
                if e not in seen:
                    ordered.append(e)
            self.fallback_order = {e: idx for idx, e in enumerate(ordered)}

    def _evict_key(self, lt: int, mw: float, current_t: int) -> float:
        if self.tau_write is None:
            return mw
        return mw * math.exp(-(current_t - lt) / self.tau_write)

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if self._sr_count <= B:
            return
        exp, tau = math.exp, self.tau_sr
        hot_cap = self.hot_cap
        hot_items = []
        cold_by_s: Dict[int, List[Tuple[float, float, int, int, int, Tuple[int, float, float]]]] = defaultdict(list)

        for (s, r), d in self.sr_state.items():
            for o, val in d.items():
                lt, mr, mw = val
                eff_r = mr * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_items.append((eff_r, lt, s, r, o, val))
                else:
                    eff_w = mw if self.tau_write is None else (mw * exp(-(current_t - lt) / self.tau_write))
                    cold_by_s[s].append((eff_r, eff_w, lt, r, o, val))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[1]))
            for eff_r, lt, s, r, o, val in hot_items[hot_cap:]:
                eff_w = val[2] if self.tau_write is None else (val[2] * exp(-(current_t - lt) / self.tau_write))
                cold_by_s[s].append((eff_r, eff_w, lt, r, o, val))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        new_sr: Dict[Tuple[int, int], Dict[int, Tuple[int, float, float]]] = defaultdict(dict)
        cnt = 0
        for _er, _lt, s, r, o, val in hot_items:
            new_sr[(s, r)][o] = val
            cnt += 1

        if self.global_lfu:
            all_cold = [(eff_w, lt, s, r, o, val) for s, lst in cold_by_s.items() for (_er, eff_w, lt, r, o, val) in lst]
            all_cold.sort(key=lambda x: (-x[0], -x[1]))
            for _ew, _lt, s, r, o, val in all_cold[:rem_B]:
                new_sr[(s, r)][o] = val
                cnt += 1
            self.sr_state = new_sr
            self._sr_count = cnt
            return

        # Phase 1: decay-aware per-subject quota
        keep_q: Set[Tuple[int, int, int]] = set()
        overflow = []
        k_min = self.min_per_subj
        for s, lst in cold_by_s.items():
            lst.sort(key=lambda x: -x[0])
            for item in lst[:k_min]:
                keep_q.add((s, item[3], item[4]))
            for item in lst[k_min:]:
                overflow.append((item[0], s, item[3], item[4]))
        if len(keep_q) > rem_B:
            ks = sorted(((self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau), s, r, o)
                         for s, r, o in keep_q), reverse=True)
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

        # Phase 2: within fixed quota, sort by independent write timescale eff_w
        for s, q_s in quota.items():
            lst = cold_by_s.get(s)
            if not lst:
                continue
            lst.sort(key=lambda x: (-x[1], -x[2]))
            for _er, _ew, _lt, r, o, val in lst[:q_s]:
                new_sr[(s, r)][o] = val
                cnt += 1
        self.sr_state = new_sr
        self._sr_count = cnt

    def _prune_pair(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, float]]],
        cur_cnt: int,
        tau: float,
        current_t: int,
    ) -> Tuple[Dict[int, Dict[int, Tuple[int, float, float]]], int]:
        B = self.max_edges
        if cur_cnt <= B:
            return state, cur_cnt
        exp = math.exp
        hot_cap = self.hot_cap
        hot_p = []
        cold_s: Dict[int, List[Tuple[float, float, int, int, Tuple[int, float, float]]]] = defaultdict(list)

        for s, d in state.items():
            for o, val in d.items():
                lt, mr, mw = val
                eff_r = mr * exp(-(current_t - lt) / tau)
                if current_t - lt <= self.hot_window:
                    hot_p.append((eff_r, lt, s, o, val))
                else:
                    eff_w = mw if self.tau_write is None else (mw * exp(-(current_t - lt) / self.tau_write))
                    cold_s[s].append((eff_r, eff_w, lt, o, val))

        if len(hot_p) > hot_cap:
            hot_p.sort(key=lambda x: (-x[0], -x[1]))
            for eff_r, lt, s, o, val in hot_p[hot_cap:]:
                eff_w = val[2] if self.tau_write is None else (val[2] * exp(-(current_t - lt) / self.tau_write))
                cold_s[s].append((eff_r, eff_w, lt, o, val))
            hot_p = hot_p[:hot_cap]

        rem_B = B - len(hot_p)
        new_st: Dict[int, Dict[int, Tuple[int, float, float]]] = defaultdict(dict)
        cnt = 0
        for _er, _lt, s, o, val in hot_p:
            new_st[s][o] = val
            cnt += 1

        if self.global_lfu:
            all_cold = [(eff_w, lt, s, o, val) for s, lst in cold_s.items() for (_er, eff_w, lt, o, val) in lst]
            all_cold.sort(key=lambda x: (-x[0], -x[1]))
            for _ew, _lt, s, o, val in all_cold[:rem_B]:
                new_st[s][o] = val
                cnt += 1
            return new_st, cnt

        keep_q: Set[Tuple[int, int]] = set()
        overflow = []
        k_min = self.min_per_subj
        for s, lst in cold_s.items():
            lst.sort(key=lambda x: -x[0])
            for item in lst[:k_min]:
                keep_q.add((s, item[3]))
            for item in lst[k_min:]:
                overflow.append((item[0], s, item[3]))
        if len(keep_q) > rem_B:
            ks = sorted(((state[s][o][1] * exp(-(current_t - state[s][o][0]) / tau), s, o) for s, o in keep_q), reverse=True)
            keep_q = {(s, o) for _, s, o in ks[:rem_B]}
        else:
            r_slots = rem_B - len(keep_q)
            if r_slots > 0 and overflow:
                overflow.sort(key=lambda x: -x[0])
                for _, s, o in overflow[:r_slots]:
                    keep_q.add((s, o))
        quota: Dict[int, int] = defaultdict(int)
        for s, _o in keep_q:
            quota[s] += 1

        for s, q_s in quota.items():
            lst = cold_s.get(s)
            if not lst:
                continue
            lst.sort(key=lambda x: (-x[1], -x[2]))
            for _er, _ew, _lt, o, val in lst[:q_s]:
                new_st[s][o] = val
                cnt += 1
        return new_st, cnt

    def enforce_budget(self, current_t: int) -> None:
        if self._sr_count > self.max_edges:
            self._prune_sr(current_t)
        if self._s_count > self.max_edges:
            self.s_state, self._s_count = self._prune_pair(self.s_state, self._s_count, self.tau_s, current_t)
        if self._o_count > self.max_edges:
            self.o_state, self._o_count = self._prune_pair(self.o_state, self._o_count, self.tau_inv, current_t)

    def score_query(self, s: int, r: int, t: int) -> Dict[int, float]:
        scores: Dict[int, float] = defaultdict(float)
        exp = math.exp
        d_sr = self.sr_state.get((s, r))
        if d_sr:
            w, tau = self.w_sr, self.tau_sr
            for o, (lt, mr, _mw) in d_sr.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w * mr * exp(-dt / tau)
        d_s = self.s_state.get(s)
        if d_s:
            w, tau = self.w_s, self.tau_s
            for o, (lt, mr, _mw) in d_s.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w * mr * exp(-dt / tau)
        d_o = self.o_state.get(s)
        if d_o:
            w, tau = self.w_inv, self.tau_inv
            for o, (lt, mr, _mw) in d_o.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w * mr * exp(-dt / tau)
        return dict(scores)


def eval_config(
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    filter_idx: Any,
    tail_s: Set[int],
    B: int,
    tau_write: float | None,
    global_lfu: bool = False,
) -> Tuple[Dict[str, Any], List[int]]:
    t_start = min(q.t for q in ds.test)
    m = DecoupledTimescaleLSM(ds.num_entities, max_edges=B, tau_write=tau_write, global_lfu=global_lfu)
    m.ingest_raw(ds.train, update_fallback=True)
    m.ingest_raw(ds.valid, update_fallback=False)
    m.enforce_budget(t_start)

    ranks, rt = [], []
    for t, dq in test_by_t:
        qc = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qc:
                qc[key] = m.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qc[key], q.o, filter_idx[(q.s, q.r, t)], m.fallback_order)
            ranks.append(rk)
            if q.s in tail_s:
                rt.append(rk)
        m.ingest_raw(dq, update_fallback=False)
        m.enforce_budget(t)

    sa, st = summarize_ranks(ranks), summarize_ranks(rt)
    return {
        "mrr": round(sa["mrr"], 4),
        "hits@1": round(sa["hits@1"], 4),
        "hits@10": round(sa["hits@10"], 4),
        "tail_mrr": round(st["mrr"], 4),
        "max_l0_ring": m.max_l0_seen,
        "end_l1_sr": m._sr_count,
    }, ranks


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_p = root / "runs" / "write_timescale_sweep_report.json"
    report: Dict[str, Any] = {}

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

        ds_res: Dict[str, Any] = {"5%_write_sweep": {}, "paired_ci_inf_vs_30d": {}}

        # 1. 5% independent write-timescale sweep + hot-pinned global LFU
        B5 = max(1, int(n_hist * 0.05))
        r5_map: Dict[str, List[int]] = {}
        configs_5 = [
            ("hot_global_lfu_no_quota", None, True),
            ("tau_write_30d", 30.0, False),
            ("tau_write_90d", 90.0, False),
            ("tau_write_365d", 365.0, False),
            ("tau_write_inf_count", None, False),
        ]
        for label, tw, glfu in configs_5:
            res, rks = eval_config(ds, test_by_t, filter_idx, tail_s, B5, tw, glfu)
            ds_res["5%_write_sweep"][label] = res
            r5_map[label] = rks
            print(f"  [5% {label:24s}] MRR={res['mrr']:.4f} | Tail={res['tail_mrr']:.4f} | maxL0={res['max_l0_ring']} | endL1={res['end_l1_sr']}", flush=True)

        ci5 = paired_bootstrap_ci(r5_map["tau_write_inf_count"], r5_map["tau_write_30d"])
        ci5_glfu = paired_bootstrap_ci(r5_map["tau_write_inf_count"], r5_map["hot_global_lfu_no_quota"])
        ds_res["paired_ci_inf_vs_30d"]["5%"] = ci5
        ds_res["paired_ci_inf_vs_hot_global_lfu_5%"] = ci5_glfu
        print(f"  [5% CI inf - 30d]       diff={ci5['mrr_diff']:+.4f} CI=[{ci5['ci_lo']:+.4f}, {ci5['ci_hi']:+.4f}]", flush=True)
        print(f"  [5% CI inf - glob_lfu]  diff={ci5_glfu['mrr_diff']:+.4f} CI=[{ci5_glfu['ci_lo']:+.4f}, {ci5_glfu['ci_hi']:+.4f}]", flush=True)

        # 2. 20% paired CI (inf vs 30d)
        B20 = max(1, int(n_hist * 0.20))
        res20_30, rk20_30 = eval_config(ds, test_by_t, filter_idx, tail_s, B20, 30.0, False)
        res20_inf, rk20_inf = eval_config(ds, test_by_t, filter_idx, tail_s, B20, None, False)
        ci20 = paired_bootstrap_ci(rk20_inf, rk20_30)
        ds_res["20%_pair"] = {"tau_write_30d": res20_30, "tau_write_inf_count": res20_inf}
        ds_res["paired_ci_inf_vs_30d"]["20%"] = ci20
        print(f"  [20% CI inf - 30d]      30d={res20_30['mrr']:.4f} inf={res20_inf['mrr']:.4f} diff={ci20['mrr_diff']:+.4f} CI=[{ci20['ci_lo']:+.4f}, {ci20['ci_hi']:+.4f}] ({time.perf_counter()-t0:.1f}s)", flush=True)

        report[name] = ds_res
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSaved:", out_p)


if __name__ == "__main__":
    main()
