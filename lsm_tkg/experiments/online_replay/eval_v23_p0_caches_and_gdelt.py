"""
Paper 2.3 P0/P1 Extended Modern Caches & 6th Benchmark (GDELT) + Dimensionless W_hot:
  Part A: S3-FIFO (SOSP'23), Per-Subject-Floor W-TinyLFU, Per-Subject-Floor ARC vs.
          Auto-Routed Adaptive LSM-TKG across all 5 benchmarks (full-lifecycle streaming)
          with 1,000-resample Paired Bootstrap 95% CIs.
  Part B: 6th Benchmark GDELT (15-min high-frequency event stream, 3rd domain family):
          - Zero-leakage valid rho_1 auto-routing check
          - Valid-only tau_sr calibration
          - Dimensionless W_hot = max(1, floor(0.5 * tau_sr))
          - Full-lifecycle streaming replay @ 20% & 5% (SW, Global Decay, W-TinyLFU, ARC,
            S3-FIFO, Coupled-Decay, LSM-TKG) with Paired Bootstrap 95% CIs.
  Part C: Dimensionless W_hot = max(1, floor(0.5 * tau_sr)) verification on ICEWS14/18/05-15.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Hashable, List, Set, Tuple

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import (
    OnlineSlidingWindowBackbone,
    OnlineTwoTierLSMBackbone,
    percentile,
)
from eval_paper22_modern_caches import (
    ARCIndex,
    ModernCacheBackbone,
    WTinyLFUIndex,
)
from eval_revision_p0_controls import FlexibleTwoTierLSM, paired_bootstrap_ci
from eval_v23_p0_unified_suite import _build_fallback_order
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


# =============================================================================
# S3-FIFO (Yang et al., SOSP 2023)
# =============================================================================

class S3FIFOIndex:
    """
    Faithful S3-FIFO (Yang et al., SOSP 2023) per-index cache:
      - Small FIFO queue S (10% of B)
      - Main FIFO queue M (90% of B)
      - Ghost FIFO queue G (90% of B, stores keys only)
      - Per-entry access counter freq in {0, 1, 2, 3}
      - Stores folded exponential-decay state (t_last, M_fast, C_total)
    """

    def __init__(self, cap: int, tau: float, small_ratio: float = 0.10) -> None:
        self.cap = max(2, cap)
        self.tau = tau
        self.s_cap = max(1, int(self.cap * small_ratio))
        self.m_cap = max(1, self.cap - self.s_cap)
        self.g_cap = self.m_cap
        # key -> (t_last, M_fast, C_total, freq)
        self.small: OrderedDict[Hashable, Tuple[int, float, int, int]] = OrderedDict()
        self.main: OrderedDict[Hashable, Tuple[int, float, int, int]] = OrderedDict()
        self.ghost: OrderedDict[Hashable, None] = OrderedDict()

    def _evict_main(self) -> None:
        while len(self.main) > self.m_cap:
            k, (lt, m, c, freq) = self.main.popitem(last=False)
            if freq > 0:
                self.main[k] = (lt, m, c, freq - 1)
            else:
                return

    def _evict_small(self) -> None:
        while len(self.small) > self.s_cap:
            k, (lt, m, c, freq) = self.small.popitem(last=False)
            if freq > 0:
                self.main[k] = (lt, m, c, 0)
                if len(self.main) > self.m_cap:
                    self._evict_main()
            else:
                self.ghost[k] = None
                if len(self.ghost) > self.g_cap:
                    self.ghost.popitem(last=False)

    def put(self, key: Hashable, t: int) -> None:
        exp = math.exp
        if key in self.main:
            lt, m, c, freq = self.main[key]
            self.main[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1, min(3, freq + 1))
            return
        if key in self.small:
            lt, m, c, freq = self.small[key]
            self.small[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1, min(3, freq + 1))
            return

        if key in self.ghost:
            del self.ghost[key]
            self.main[key] = (t, 1.0, 1, 0)
            if len(self.main) > self.m_cap:
                self._evict_main()
        else:
            self.small[key] = (t, 1.0, 1, 0)
            if len(self.small) > self.s_cap:
                self._evict_small()

    def items(self):
        for k, (lt, m, c, _f) in self.small.items():
            yield k, (lt, m, c)
        for k, (lt, m, c, _f) in self.main.items():
            yield k, (lt, m, c)


# =============================================================================
# Subject-Floor-Protected W-TinyLFU & ARC (De-confounding Phase 1 vs Phase 2)
# =============================================================================

def _subj_of(key: Hashable) -> int:
    # For primary index key=(s, r, o) or aux index key=(s, o), key[0] is always the subject/group id
    return key[0]  # type: ignore[index]


class FloorWTinyLFUIndex(WTinyLFUIndex):
    """
    W-TinyLFU augmented with a 1-slot per-subject floor protection:
    When main cache must pick a victim, it skips any entry that is the last remaining
    record for its subject (rotating it to MRU) up to a bounded probe, so high-frequency
    hubs cannot starve long-tail subjects out of the cache.
    """

    def __init__(self, cap: int, tau: float, win_ratio: float = 0.10) -> None:
        super().__init__(cap, tau, win_ratio=win_ratio)
        self.subj_cnt: Dict[int, int] = defaultdict(int)

    def _inc_s(self, k: Hashable) -> None:
        self.subj_cnt[_subj_of(k)] += 1

    def _dec_s(self, k: Hashable) -> None:
        s = _subj_of(k)
        c = self.subj_cnt.get(s, 0) - 1
        if c <= 0:
            self.subj_cnt.pop(s, None)
        else:
            self.subj_cnt[s] = c

    def put(self, key: Hashable, t: int) -> None:
        self._record_freq(key)
        exp = math.exp
        if key in self.main:
            lt, m, c = self.main[key]
            self.main[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            self.main.move_to_end(key)
            return
        if key in self.window:
            lt, m, c = self.window[key]
            self.window[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            self.window.move_to_end(key)
            return

        self.window[key] = (t, 1.0, 1)
        self._inc_s(key)
        if len(self.window) > self.win_cap:
            cand_k, cand_v = self.window.popitem(last=False)
            if len(self.main) < self.main_cap:
                self.main[cand_k] = cand_v
            else:
                # Find first evictable victim in main (preferring subj_cnt > 1)
                vict_k = None
                max_probes = min(32, len(self.main))
                for _ in range(max_probes):
                    k0, v0 = next(iter(self.main.items()))
                    if self.subj_cnt.get(_subj_of(k0), 0) > 1:
                        vict_k = k0
                        break
                    self.main.move_to_end(k0)
                if vict_k is None:
                    vict_k = next(iter(self.main.items()))[0]
                # Admit if candidate is sole entry for its subject OR passes TinyLFU frequency check
                cand_sole = self.subj_cnt.get(_subj_of(cand_k), 0) <= 1
                if cand_sole or self.sketch.get(cand_k, 0) >= self.sketch.get(vict_k, 0):
                    del self.main[vict_k]
                    self._dec_s(vict_k)
                    self.main[cand_k] = cand_v
                else:
                    self._dec_s(cand_k)


class FloorARCIndex(ARCIndex):
    """
    ARC augmented with a 1-slot per-subject floor protection during _replace().
    """

    def __init__(self, cap: int, tau: float) -> None:
        super().__init__(cap, tau)
        self.subj_cnt: Dict[int, int] = defaultdict(int)

    def _inc_s(self, k: Hashable) -> None:
        self.subj_cnt[_subj_of(k)] += 1

    def _dec_s(self, k: Hashable) -> None:
        s = _subj_of(k)
        c = self.subj_cnt.get(s, 0) - 1
        if c <= 0:
            self.subj_cnt.pop(s, None)
        else:
            self.subj_cnt[s] = c

    def _pop_with_floor(self, od: OrderedDict[Hashable, Tuple[int, float, int]]) -> Hashable:
        max_probes = min(32, len(od))
        for _ in range(max_probes):
            k0 = next(iter(od))
            if self.subj_cnt.get(_subj_of(k0), 0) > 1:
                od.pop(k0)
                self._dec_s(k0)
                return k0
            od.move_to_end(k0)
        k0, _ = od.popitem(last=False)
        self._dec_s(k0)
        return k0

    def _replace(self, in_b2: bool) -> None:
        if self.t1 and ((len(self.t1) > self.p) or (in_b2 and len(self.t1) == int(self.p))):
            old_k = self._pop_with_floor(self.t1)
            self.b1[old_k] = None
        elif self.t2:
            old_k = self._pop_with_floor(self.t2)
            self.b2[old_k] = None

    def put(self, key: Hashable, t: int) -> None:
        exp = math.exp
        if key in self.t1:
            lt, m, c = self.t1.pop(key)
            self.t2[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            return
        if key in self.t2:
            lt, m, c = self.t2[key]
            self.t2[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            self.t2.move_to_end(key)
            return

        if key in self.b1:
            delta = 1.0 if len(self.b1) >= len(self.b2) else float(len(self.b2)) / max(1, len(self.b1))
            self.p = min(float(self.cap), self.p + delta)
            self._replace(in_b2=False)
            del self.b1[key]
            self.t2[key] = (t, 1.0, 1)
            self._inc_s(key)
            return

        if key in self.b2:
            delta = 1.0 if len(self.b2) >= len(self.b1) else float(len(self.b1)) / max(1, len(self.b2))
            self.p = max(0.0, self.p - delta)
            self._replace(in_b2=True)
            del self.b2[key]
            self.t2[key] = (t, 1.0, 1)
            self._inc_s(key)
            return

        l1 = len(self.t1) + len(self.b1)
        if l1 == self.cap:
            if len(self.t1) < self.cap:
                self.b1.popitem(last=False)
                self._replace(in_b2=False)
            else:
                self._pop_with_floor(self.t1)
        elif l1 < self.cap:
            total = l1 + len(self.t2) + len(self.b2)
            if total >= self.cap:
                if total == 2 * self.cap and self.b2:
                    self.b2.popitem(last=False)
                self._replace(in_b2=False)
        self.t1[key] = (t, 1.0, 1)
        self._inc_s(key)


class ExtendedModernCacheBackbone(ModernCacheBackbone):
    """Extends ModernCacheBackbone with s3fifo, floor_wtinylfu, floor_arc."""

    def __init__(
        self,
        num_entities: int,
        budget: int,
        policy: str,
        tau_sr: float = 30.0,
        tau_s: float = 20.0,
        tau_inv: float = 20.0,
    ) -> None:
        self.num_entities = num_entities
        self.cap = budget
        self.policy = policy
        self.w_sr, self.w_s, self.w_inv = 1.0, 0.25, 0.15
        self.tau_sr, self.tau_s, self.tau_inv = tau_sr, tau_s, tau_inv
        cls_map = {
            "wtinylfu": WTinyLFUIndex,
            "arc": ARCIndex,
            "s3fifo": S3FIFOIndex,
            "floor_wtinylfu": FloorWTinyLFUIndex,
            "floor_arc": FloorARCIndex,
        }
        cls = cls_map[policy]
        self.idx_sr = cls(budget, tau_sr)
        self.idx_s = cls(budget, tau_s)
        self.idx_o = cls(budget, tau_inv)
        self.fallback_order: Dict[int, int] = {}
        self._sr_view: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        self._s_view: Dict[int, List[Tuple[int, int, float]]] = {}
        self._o_view: Dict[int, List[Tuple[int, int, float]]] = {}
        self._dirty = True


def compute_valid_rho1(ds: ICEWS14Dataset) -> Dict[str, Any]:
    """Zero-leakage valid-split untimed-triple t-1 continuation rate rho_1."""
    pre_by_t = dict(ds.group_by_time(ds.train + ds.valid))
    all_ts = sorted(pre_by_t.keys())
    ts_pos = {t: i for i, t in enumerate(all_ts)}
    valid_ts = sorted({q.t for q in ds.valid})
    num, den = 0, 0
    for t in valid_ts:
        idx = ts_pos[t]
        if idx == 0:
            continue
        t_prev = all_ts[idx - 1]
        cur_set = {(q.s, q.r, q.o) for q in pre_by_t[t]}
        prev_set = {(q.s, q.r, q.o) for q in pre_by_t[t_prev]}
        num += len(cur_set & prev_set)
        den += len(cur_set)
    rho1 = num / max(1, den)
    return {"rho_1": round(rho1, 4), "num": num, "den": den, "regime": "state_persistent" if rho1 > 0.5 else "bursty_event"}


# =============================================================================
# PART A WORKER: Extended Modern Caches across all 5 benchmarks
# =============================================================================

def _worker_cache_5bench(payload: Tuple[str, str, float, float, float, int, str, str]) -> Tuple[str, str, Dict[str, Any], List[int], List[int]]:
    ds_name, folder, pct, tau_sr, alpha, whot, cold_key, arm = payload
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

    if arm == "lsm_tkg":
        ev_mode = "twotier_count" if cold_key == "count" else "twotier_decay"
        m = FlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode=ev_mode,
            min_per_subj=3, adaptive_kmin=True, hot_window=whot, hot_cap_ratio=alpha,
            tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
        )
        for t, dq in pre_by_t:
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        m.fallback_order = fb_order
    else:
        m = ExtendedModernCacheBackbone(
            ds.num_entities, budget=B, policy=arm, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s
        )
        for _t, dq in pre_by_t:
            m.ingest(dq)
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
        if arm == "lsm_tkg":
            m.ingest_raw(dq, update_fallback=False)
            m.enforce_budget(t)
        else:
            m.ingest(dq)

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    cov = m.subject_coverage(all_hist_subjects)
    res = {
        "budget_cap": B,
        "mrr": round(s_all["mrr"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": cov,
    }
    print(f"  [Caches][{ds_name:10s}][{arm:14s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} cov={cov:5.1f}%", flush=True)
    return ds_name, arm, res, ranks_all, ranks_tail


# =============================================================================
# PART B: GDELT (6th Benchmark) Valid-Only Calibration + Full-Lifecycle Replay
# =============================================================================

def calibrate_gdelt_tau(ds: ICEWS14Dataset) -> Dict[str, Any]:
    """Strict zero-leakage valid-only tau_sr calibration on GDELT (15-min steps)."""
    train_by_t = ds.group_by_time(ds.train)
    valid_by_t = ds.group_by_time(ds.valid)
    filter_idx = build_time_filter_index(ds.valid)
    fb_order = _build_fallback_order(ds)

    grid = [10.0, 30.0, 60.0, 120.0, 240.0]
    scores: Dict[str, float] = {}
    best_tau = 30.0
    best_mrr = -1.0
    for tau_sr in grid:
        tau_s = tau_sr * (20.0 / 30.0)
        m = OnlineTwoTierLSMBackbone(
            ds.num_entities, max_edges=None, evict_mode="none",
            hot_window=max(1, int(0.5 * tau_sr)), tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
        )
        for _t, dq in train_by_t:
            m.ingest_raw(dq, update_fallback=False)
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
        mrr = round(summarize_ranks(ranks)["mrr"], 4)
        scores[str(tau_sr)] = mrr
        print(f"  [GDELT Valid Calib] tau_sr={tau_sr:5.1f} -> valid MRR={mrr:.4f}", flush=True)
        if mrr > best_mrr:
            best_mrr = mrr
            best_tau = tau_sr
    return {"best_tau_sr": best_tau, "best_valid_mrr": best_mrr, "grid": scores}


def _worker_gdelt(payload: Tuple[str, float, int | None, float, int]) -> Tuple[str, str, Dict[str, Any], List[int], List[int]]:
    arm, tau_sr, budget, alpha, whot = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / "gdelt")
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)
    tau_s = tau_sr * (20.0 / 30.0)

    if arm == "raw_unbounded":
        m = RecencyBackbone(ds.num_entities, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
    elif arm == "lsm_folded":
        m = OnlineTwoTierLSMBackbone(ds.num_entities, max_edges=None, evict_mode="none", hot_window=whot, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
    elif arm == "sw_online":
        assert budget is not None
        m = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
    elif arm == "global_decay":
        assert budget is not None
        m = OnlineTwoTierLSMBackbone(ds.num_entities, max_edges=budget, evict_mode="global_decay", hot_window=whot, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
    elif arm in ("wtinylfu", "arc", "s3fifo", "floor_wtinylfu", "floor_arc"):
        assert budget is not None
        m = ExtendedModernCacheBackbone(ds.num_entities, budget=budget, policy=arm, tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s)
    elif arm == "lsm_coupled_decay":
        assert budget is not None
        m = FlexibleTwoTierLSM(
            ds.num_entities, max_edges=budget, evict_mode="twotier_decay",
            min_per_subj=3, adaptive_kmin=True, hot_window=whot, hot_cap_ratio=alpha,
            tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
        )
    elif arm == "lsm_tkg":
        assert budget is not None
        m = FlexibleTwoTierLSM(
            ds.num_entities, max_edges=budget, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=whot, hot_cap_ratio=alpha,
            tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
        )
    else:
        raise ValueError(f"Unknown GDELT arm: {arm}")

    for t, dq in pre_by_t:
        if arm in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
        elif arm in ("wtinylfu", "arc", "s3fifo", "floor_wtinylfu", "floor_arc"):
            m.ingest(dq)
        else:
            m.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m.enforce_budget(t)
    m.fallback_order = fb_order

    ranks_all: List[int] = []
    ranks_tail: List[int] = []
    lat_us: List[float] = []
    for t, dq in test_by_t:
        qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                tq0 = time.perf_counter_ns()
                qcache[key] = m.score_query(q.s, q.r, t)
                lat_us.append((time.perf_counter_ns() - tq0) / 1000.0)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            ranks_all.append(rk)
            if q.s in tail_subjects:
                ranks_tail.append(rk)
        if arm in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
        elif arm in ("wtinylfu", "arc", "s3fifo", "floor_wtinylfu", "floor_arc"):
            m.ingest(dq)
        else:
            m.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m.enforce_budget(t)

    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    cov = 100.0 if arm == "raw_unbounded" else m.subject_coverage(all_hist_subjects)
    res = {
        "budget_cap": budget,
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "p95_us": round(percentile(lat_us, 0.95), 1),
        "end_subj_cov_pct": cov,
    }
    btag = "unbounded" if budget is None else str(budget)
    print(
        f"  [GDELT][{btag:9s}][{arm:17s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} "
        f"P95={res['p95_us']:6.1f}us cov={cov:5.1f}%",
        flush=True,
    )
    return btag, arm, res, ranks_all, ranks_tail


# =============================================================================
# PART C: Dimensionless W_hot = max(1, floor(0.5 * tau_sr)) Verification
# =============================================================================

def _worker_dimless_whot(payload: Tuple[str, str, float, float]) -> Tuple[str, str, Dict[str, Any]]:
    ds_name, folder, pct, tau_sr = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * pct))
    deg = Counter(q.s for q in hist)
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)
    tau_s = tau_sr * (20.0 / 30.0)
    whot = max(1, int(0.5 * tau_sr))  # dimensionless: 15 for ICEWS, 1 for YAGO/WIKI

    m = FlexibleTwoTierLSM(
        ds.num_entities, max_edges=B, evict_mode="twotier_count",
        min_per_subj=3, adaptive_kmin=True, hot_window=whot, hot_cap_ratio=0.35,
        tau_sr=tau_sr, tau_s=tau_s, tau_inv=tau_s,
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
    res = {"w_hot": whot, "mrr": round(s_all["mrr"], 4), "tail_mrr": round(s_tail["mrr"], 4)}
    print(f"  [DimlessWhot][{ds_name:10s}][{int(pct*100)}%][W_hot={whot}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f}", flush=True)
    return ds_name, f"{int(pct*100)}%", res


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "results" / "online_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(14, max(1, os.cpu_count() or 4))
    t0 = time.perf_counter()

    # --- PART A: Extended Modern Caches (S3-FIFO + Floor-WTinyLFU + Floor-ARC) ---
    p_a = out_dir / "v23_extended_modern_caches.json"
    rep_a: Dict[str, Any] = json.loads(p_a.read_text(encoding="utf-8")) if p_a.exists() else {}
    print(f"=== PART A: Extended Modern Caches (S3-FIFO + Floor-W-TinyLFU + Floor-ARC) [{n_workers} workers] ===", flush=True)
    bench_cfg = [
        ("ICEWS14", "icews14", 0.05, 30.0, 0.35, 14, "count"),
        ("ICEWS18", "icews18", 0.05, 30.0, 0.35, 14, "count"),
        ("ICEWS05-15", "icews0515", 0.05, 30.0, 0.35, 14, "count"),
        ("YAGO", "yago", 0.02, 0.5, 0.98, 1, "decay"),
        ("WIKI", "wiki", 0.01, 1.0, 0.98, 1, "decay"),
    ]
    a_arms = ("s3fifo", "floor_wtinylfu", "floor_arc", "lsm_tkg")
    a_jobs = []
    for ds_name, folder, pct, tau_sr, alpha, whot, ck in bench_cfg:
        if ds_name in rep_a:
            print(f"  [PartA] skip {ds_name}", flush=True)
            continue
        for arm in a_arms:
            a_jobs.append((ds_name, folder, pct, tau_sr, alpha, whot, ck, arm))

    if a_jobs:
        a_store: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"arms": {}, "_ranks": {}})
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_worker_cache_5bench, j) for j in a_jobs]):
                ds_name, arm, res, r_all, r_tail = fut.result()
                a_store[ds_name]["arms"][arm] = res
                a_store[ds_name]["_ranks"][arm] = (r_all, r_tail)

        for ds_name, data in a_store.items():
            rk = data["_ranks"]
            cis = {}
            for base in ("s3fifo", "floor_wtinylfu", "floor_arc"):
                cis[f"lsm_minus_{base}_all"] = paired_bootstrap_ci(rk["lsm_tkg"][0], rk[base][0])
                cis[f"lsm_minus_{base}_tail"] = paired_bootstrap_ci(rk["lsm_tkg"][1], rk[base][1])
            rep_a[ds_name] = {"arms": data["arms"], "paired_bootstrap_95ci": cis}
        p_a.write_text(json.dumps(rep_a, indent=2), encoding="utf-8")

    # --- PART B: GDELT 6th Benchmark ---
    p_b = out_dir / "v23_gdelt_benchmark.json"
    rep_b: Dict[str, Any] = json.loads(p_b.read_text(encoding="utf-8")) if p_b.exists() else {}
    if "budgets" not in rep_b:
        print("\n=== PART B: 6th Benchmark GDELT (15-min High-Frequency Event Stream) ===", flush=True)
        ds_g = ICEWS14Dataset(root / "data" / "gdelt")
        rho1_info = compute_valid_rho1(ds_g)
        print(f"  [GDELT] summary={ds_g.summary()} | rho_1={rho1_info}", flush=True)
        calib = calibrate_gdelt_tau(ds_g)
        best_tau = float(calib["best_tau_sr"])
        whot_g = max(1, int(0.5 * best_tau))
        alpha_g = 0.98 if rho1_info["rho_1"] > 0.5 else 0.35
        n_hist_g = len(ds_g.train) + len(ds_g.valid)
        b20_g, b5_g = max(1, int(n_hist_g * 0.20)), max(1, int(n_hist_g * 0.05))
        g_summary = ds_g.summary()
        del ds_g
        gc.collect()

        g_jobs: List[Tuple[str, float, int | None, float, int]] = [
            ("raw_unbounded", best_tau, None, alpha_g, whot_g),
            ("lsm_folded", best_tau, None, alpha_g, whot_g),
        ]
        for b in (b20_g, b5_g):
            for arm in ("sw_online", "global_decay", "wtinylfu", "arc", "s3fifo", "lsm_coupled_decay", "lsm_tkg"):
                g_jobs.append((arm, best_tau, b, alpha_g, whot_g))

        rep_b = {
            "summary": g_summary,
            "rho_1": rho1_info,
            "valid_tau_calib": calib,
            "dimensionless_w_hot": whot_g,
            "routed_alpha": alpha_g,
            "pre_test_raw_edges": n_hist_g,
            "unbounded": {},
            "budgets": {"20%": {"budget_cap": b20_g, "arms": {}}, "5%": {"budget_cap": b5_g, "arms": {}}},
        }
        g_ranks: Dict[Tuple[str, str], Tuple[List[int], List[int]]] = {}
        with ProcessPoolExecutor(max_workers=min(8, n_workers)) as ex:
            for fut in as_completed([ex.submit(_worker_gdelt, j) for j in g_jobs]):
                btag, arm, res, r_all, r_tail = fut.result()
                if btag == "unbounded":
                    rep_b["unbounded"][arm] = res
                elif int(btag) == b20_g:
                    rep_b["budgets"]["20%"]["arms"][arm] = res
                    g_ranks[("20%", arm)] = (r_all, r_tail)
                else:
                    rep_b["budgets"]["5%"]["arms"][arm] = res
                    g_ranks[("5%", arm)] = (r_all, r_tail)

        for bname in ("20%", "5%"):
            cis = {}
            r_lsm_all, r_lsm_tail = g_ranks[(bname, "lsm_tkg")]
            for base in ("sw_online", "global_decay", "wtinylfu", "arc", "s3fifo", "lsm_coupled_decay"):
                cis[f"lsm_minus_{base}_all"] = paired_bootstrap_ci(r_lsm_all, g_ranks[(bname, base)][0])
                cis[f"lsm_minus_{base}_tail"] = paired_bootstrap_ci(r_lsm_tail, g_ranks[(bname, base)][1])
            rep_b["budgets"][bname]["paired_bootstrap_95ci"] = cis
        p_b.write_text(json.dumps(rep_b, indent=2), encoding="utf-8")

    # --- PART C: Dimensionless W_hot = max(1, floor(0.5*tau_sr)) on ICEWS ---
    p_c = out_dir / "v23_dimensionless_whot_check.json"
    if not p_c.exists():
        print("\n=== PART C: Dimensionless W_hot Check on ICEWS ===", flush=True)
        c_jobs = [
            ("ICEWS14", "icews14", 0.20, 30.0),
            ("ICEWS14", "icews14", 0.05, 30.0),
            ("ICEWS18", "icews18", 0.20, 30.0),
            ("ICEWS18", "icews18", 0.05, 30.0),
            ("ICEWS05-15", "icews0515", 0.20, 30.0),
            ("ICEWS05-15", "icews0515", 0.05, 30.0),
        ]
        rep_c: Dict[str, Any] = defaultdict(dict)
        with ProcessPoolExecutor(max_workers=6) as ex:
            for fut in as_completed([ex.submit(_worker_dimless_whot, j) for j in c_jobs]):
                ds_name, bname, res = fut.result()
                rep_c[ds_name][bname] = res
        p_c.write_text(json.dumps(rep_c, indent=2), encoding="utf-8")

    print(f"\nALL V2.3 CACHES + GDELT DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
