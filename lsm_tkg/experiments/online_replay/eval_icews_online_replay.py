"""
Unified Strict Online Fixed-Budget Daily Replay Evaluation for Two-Tier LSM-TKG.

Addresses every core systems & methodological requirement in a SINGLE unified implementation:
  1. Strict daily budget enforcement throughout the ENTIRE test period (predict day t ->
     ingest day t into L0 + L1 -> immediately evict if active entries > B).
  2. Explicit accounting of L0 hot ring buffer (W_hot = 14d), L1 primary (sr_state),
     L1 auxiliary indices (s_state, o_state), and cumulative counts C_total (track_counts=True).
  3. Exact same run produces:
       - Overall MRR / H@1 / H@3 / H@10
       - Long-Tail Subject MRR (subjects with pre-test degree <= 10)
       - Exact P50 / P95 query latency (us)
       - Steady-state RAM (MB), Peak RAM during compaction (MB), write+evict time (ms)
       - Daily occupancy trace (day_t, sr_edges, l1_total_entries, l0_edges, evict_ms)
  4. Compares all 7 arms under identical daily cap B (20% and 5% of pre-test raw edges):
       - raw_unbounded
       - lsm_natural (lossless L1 + L0, no eviction)
       - sw_online (strictly bounded rolling deque of cap B every day)
       - global_decay_online (no per-subject quota, online evicted)
       - lsm_decay_quota_online (per-subject quota k_min=3, decay eviction)
       - lsm_count_hybrid_online (decay-allocated per-subject quota + within-subject C_total eviction)
       - lsm_pure_count_online (pure C_total quota + C_total eviction, exact Algorithm 1)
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

from data_loader import ICEWS14Dataset, Quad
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


class OnlineSlidingWindowBackbone:
    """Strictly bounded online rolling sliding window with exact raw edge cap B every day."""

    def __init__(
        self,
        num_entities: int,
        max_raw_edges: int,
        w_sr: float = 1.0,
        w_s: float = 0.25,
        w_inv: float = 0.15,
        tau_sr: float = 30.0,
        tau_s: float = 20.0,
        tau_inv: float = 20.0,
    ) -> None:
        self.num_entities = num_entities
        self.max_raw_edges = max_raw_edges
        self.w_sr = w_sr
        self.w_s = w_s
        self.w_inv = w_inv
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.tau_inv = tau_inv

        self.window: Deque[Quad] = deque()
        self.sr_hist: Dict[Tuple[int, int], Deque[Tuple[int, int]]] = defaultdict(deque)
        self.s_hist: Dict[int, Deque[Tuple[int, int]]] = defaultdict(deque)
        self.o_hist: Dict[int, Deque[Tuple[int, int]]] = defaultdict(deque)
        self.obj_freq: Counter[int] = Counter()
        self.fallback_order: Dict[int, int] = {}

    def _evict_one(self) -> None:
        old = self.window.popleft()
        sr_dq = self.sr_hist.get((old.s, old.r))
        if sr_dq:
            sr_dq.popleft()
            if not sr_dq:
                del self.sr_hist[(old.s, old.r)]
        s_dq = self.s_hist.get(old.s)
        if s_dq:
            s_dq.popleft()
            if not s_dq:
                del self.s_hist[old.s]
        o_dq = self.o_hist.get(old.o)
        if o_dq:
            o_dq.popleft()
            if not o_dq:
                del self.o_hist[old.o]

    def ingest(self, quads: List[Quad], update_fallback: bool = False) -> float:
        t0 = time.perf_counter()
        for q in quads:
            self.window.append(q)
            self.sr_hist[(q.s, q.r)].append((q.t, q.o))
            self.s_hist[q.s].append((q.t, q.o))
            self.o_hist[q.o].append((q.t, q.s))
            if update_fallback:
                self.obj_freq[q.o] += 1
            while len(self.window) > self.max_raw_edges:
                self._evict_one()
        if update_fallback:
            ordered = [e for e, _ in self.obj_freq.most_common()]
            seen = set(ordered)
            for e in range(self.num_entities):
                if e not in seen:
                    ordered.append(e)
            self.fallback_order = {e: idx for idx, e in enumerate(ordered)}
        return (time.perf_counter() - t0) * 1000.0

    def active_edges(self) -> int:
        return len(self.window)

    def subject_coverage(self, all_subjects: Set[int]) -> float:
        active_s = {s for s, dq in self.s_hist.items() if dq}
        return round(100.0 * len(active_s & all_subjects) / max(1, len(all_subjects)), 2)

    def score_query(self, s: int, r: int, t: int) -> Dict[int, float]:
        scores: Dict[int, float] = defaultdict(float)
        exp = math.exp
        sr_dq = self.sr_hist.get((s, r))
        if sr_dq:
            w_sr, tau_sr = self.w_sr, self.tau_sr
            for tau, o in sr_dq:
                dt = t - tau
                if dt > 0:
                    scores[o] += w_sr * exp(-dt / tau_sr)
        s_dq = self.s_hist.get(s)
        if s_dq:
            w_s, tau_s = self.w_s, self.tau_s
            for tau, o in s_dq:
                dt = t - tau
                if dt > 0:
                    scores[o] += w_s * exp(-dt / tau_s)
        o_dq = self.o_hist.get(s)
        if o_dq:
            w_inv, tau_inv = self.w_inv, self.tau_inv
            for tau, o in o_dq:
                dt = t - tau
                if dt > 0:
                    scores[o] += w_inv * exp(-dt / tau_inv)
        return dict(scores)


class OnlineTwoTierLSMBackbone:
    """
    Full Two-Tier LSM-TKG implementation with:
      - L0 Hot Trajectory Ring Buffer (W_hot days, exact chronological events)
      - L1 Cold Compacted SSTable with explicit (t_last, M_fast, C_total)
      - Auxiliary L1 indices (s_state, o_state) ALSO strictly bounded by cap B
      - Online eviction triggered immediately whenever any L1 index exceeds B
    """

    def __init__(
        self,
        num_entities: int,
        max_edges: int | None,
        evict_mode: str = "pure_count",  # "none" | "global_decay" | "decay_quota" | "count_hybrid" | "pure_count"
        min_per_subj: int = 3,
        hot_window: int = 14,
        w_sr: float = 1.0,
        w_s: float = 0.25,
        w_inv: float = 0.15,
        tau_sr: float = 30.0,
        tau_s: float = 20.0,
        tau_inv: float = 20.0,
    ) -> None:
        self.num_entities = num_entities
        self.max_edges = max_edges
        self.evict_mode = evict_mode
        self.min_per_subj = min_per_subj
        self.hot_window = hot_window
        self.w_sr = w_sr
        self.w_s = w_s
        self.w_inv = w_inv
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.tau_inv = tau_inv

        # L0 Hot Trajectory Log (rolling window of exact recent events)
        self.l0_log: Deque[Quad] = deque()

        # L1 Primary & Auxiliary SSTables: value = (t_last, M_fast, C_total)
        self.sr_state: Dict[Tuple[int, int], Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
        self.s_state: Dict[int, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
        self.o_state: Dict[int, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
        self._sr_count = 0
        self._s_count = 0
        self._o_count = 0

        self.obj_freq: Counter[int] = Counter()
        self.fallback_order: Dict[int, int] = {}

    def ingest_raw(self, quads: List[Quad], update_fallback: bool = False) -> None:
        """O(1) per-edge write into L0 ring buffer and L1 folded SSTables."""
        exp = math.exp
        tau_sr, tau_s, tau_inv = self.tau_sr, self.tau_s, self.tau_inv
        max_t = -1
        for q in quads:
            s, r, o, t = q.s, q.r, q.o, q.t
            if t > max_t:
                max_t = t
            self.l0_log.append(q)

            # L1 primary (s, r, o)
            d_sr = self.sr_state[(s, r)]
            prev = d_sr.get(o)
            if prev is None:
                d_sr[o] = (t, 1.0, 1)
                self._sr_count += 1
            else:
                lt, m, c = prev
                d_sr[o] = (t, m * exp(-(t - lt) / tau_sr) + 1.0, c + 1)

            # L1 aux s -> o
            d_s = self.s_state[s]
            prev = d_s.get(o)
            if prev is None:
                d_s[o] = (t, 1.0, 1)
                self._s_count += 1
            else:
                lt, m, c = prev
                d_s[o] = (t, m * exp(-(t - lt) / tau_s) + 1.0, c + 1)

            # L1 aux o -> s
            d_o = self.o_state[o]
            prev = d_o.get(s)
            if prev is None:
                d_o[s] = (t, 1.0, 1)
                self._o_count += 1
            else:
                lt, m, c = prev
                d_o[s] = (t, m * exp(-(t - lt) / tau_inv) + 1.0, c + 1)

            if update_fallback:
                self.obj_freq[o] += 1

        # Roll L0 window strictly to (max_t - hot_window, max_t]
        if max_t >= 0:
            cutoff = max_t - self.hot_window
            while self.l0_log and self.l0_log[0].t <= cutoff:
                self.l0_log.popleft()

        if update_fallback:
            ordered = [e for e, _ in self.obj_freq.most_common()]
            seen = set(ordered)
            for e in range(self.num_entities):
                if e not in seen:
                    ordered.append(e)
            self.fallback_order = {e: idx for idx, e in enumerate(ordered)}

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        exp = math.exp
        tau = self.tau_sr
        mode = self.evict_mode

        # Two-Tier L0-Pinned Modes: pin fresh arrivals (age <= hot_window, capped at 35% of B),
        # allocate remaining cold budget (B - |L0_pinned|) via decay-aware per-subject quota,
        # and evict within each subject's cold quota by C_total (twotier_count) vs M_fast (twotier_decay).
        if mode in ("twotier_decay", "twotier_count"):
            hot_cap = int(B * 0.35)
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
                    ((self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau), s, r, o)
                     for s, r, o in keep_q),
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

            new_sr: Dict[Tuple[int, int], Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
            new_cnt = 0
            for _eff, _lt, s, r, o, val in hot_items:
                new_sr[(s, r)][o] = val
                new_cnt += 1
            use_count = (mode == "twotier_count")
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
            return

        k_min = 0 if mode == "global_decay" else self.min_per_subj

        if mode == "count_hybrid":
            # Single-tier (no L0 pinning) ablation: decay-allocated quota + within-subject C_total eviction
            by_s_decay: Dict[int, List[Tuple[float, int, int]]] = defaultdict(list)
            for (s, r), d in self.sr_state.items():
                for o, (lt, m, _c) in d.items():
                    by_s_decay[s].append((m * exp(-(current_t - lt) / tau), r, o))
            keep_q = set()
            overflow: List[Tuple[float, int, int, int]] = []
            for s, lst in by_s_decay.items():
                lst.sort(key=lambda x: -x[0])
                for _, r, o in lst[:k_min]:
                    keep_q.add((s, r, o))
                for sc, r, o in lst[k_min:]:
                    overflow.append((sc, s, r, o))
            if len(keep_q) > B:
                scored = [(self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / tau), s, r, o) for s, r, o in keep_q]
                scored.sort(key=lambda x: -x[0])
                keep_q = {(s, r, o) for _, s, r, o in scored[:B]}
            else:
                rem = B - len(keep_q)
                if rem > 0 and overflow:
                    overflow.sort(key=lambda x: -x[0])
                    for _, s, r, o in overflow[:rem]:
                        keep_q.add((s, r, o))
            quota = defaultdict(int)
            for s, _r, _o in keep_q:
                quota[s] += 1

            new_sr = defaultdict(dict)
            new_cnt = 0
            by_s_cnt: Dict[int, List[Tuple[int, int, int, int, Tuple[int, float, int]]]] = defaultdict(list)
            for (s, r), d in self.sr_state.items():
                if quota.get(s, 0) <= 0:
                    continue
                for o, val in d.items():
                    by_s_cnt[s].append((val[2], val[0], r, o, val))
            for s, q_s in quota.items():
                lst = by_s_cnt.get(s)
                if not lst:
                    continue
                lst.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, r, o, val in lst[:q_s]:
                    new_sr[(s, r)][o] = val
                    new_cnt += 1
            self.sr_state = new_sr
            self._sr_count = new_cnt
            return

        # Unified single-pass pruning for global_decay
        by_s: Dict[int, List[Tuple[float, int, int, int, Tuple[int, float, int]]]] = defaultdict(list)
        for (s, r), d in self.sr_state.items():
            for o, val in d.items():
                lt, m, c = val
                score = m * exp(-(current_t - lt) / tau)
                by_s[s].append((score, lt, r, o, val))

        kept: List[Tuple[float, int, int, int, int, Tuple[int, float, int]]] = []
        overflow_u: List[Tuple[float, int, int, int, int, Tuple[int, float, int]]] = []
        for s, lst in by_s.items():
            lst.sort(key=lambda x: (-x[0], -x[1]))
            if k_min > 0:
                for sc, lt, r, o, val in lst[:k_min]:
                    kept.append((sc, lt, s, r, o, val))
                for sc, lt, r, o, val in lst[k_min:]:
                    overflow_u.append((sc, lt, s, r, o, val))
            else:
                for sc, lt, r, o, val in lst:
                    overflow_u.append((sc, lt, s, r, o, val))

        if len(kept) > B:
            kept.sort(key=lambda x: (-x[0], -x[1]))
            final = kept[:B]
        else:
            rem = B - len(kept)
            if rem > 0 and overflow_u:
                overflow_u.sort(key=lambda x: (-x[0], -x[1]))
                final = kept + overflow_u[:rem]
            else:
                final = kept

        new_sr = defaultdict(dict)
        for _sc, _lt, s, r, o, val in final:
            new_sr[(s, r)][o] = val
        self.sr_state = new_sr
        self._sr_count = len(final)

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
        mode = self.evict_mode
        if mode in ("twotier_decay", "twotier_count"):
            hot_cap = int(B * 0.35)
            hot_p: List[Tuple[float, int, int, int, Tuple[int, float, int]]] = []
            cold_s: Dict[int, List[Tuple[float, int, int, int, Tuple[int, float, int]]]] = defaultdict(list)
            for s, d in state.items():
                for o, val in d.items():
                    lt, m, c = val
                    eff = m * exp(-(current_t - lt) / tau)
                    if current_t - lt <= self.hot_window:
                        hot_p.append((eff, lt, s, o, val))
                    else:
                        cold_s[s].append((eff, c, lt, o, val))
            if len(hot_p) > hot_cap:
                hot_p.sort(key=lambda x: (-x[0], -x[1]))
                for eff, lt, s, o, val in hot_p[hot_cap:]:
                    cold_s[s].append((eff, val[2], lt, o, val))
                hot_p = hot_p[:hot_cap]
            rem_B = B - len(hot_p)
            keep_q: Set[Tuple[int, int]] = set()
            overflow_p: List[Tuple[float, int, int]] = []
            for s, lst in cold_s.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:self.min_per_subj]:
                    keep_q.add((s, item[3]))
                for item in lst[self.min_per_subj:]:
                    overflow_p.append((item[0], s, item[3]))
            if len(keep_q) > rem_B:
                ks = sorted(((state[s][o][1] * exp(-(current_t - state[s][o][0]) / tau), s, o) for s, o in keep_q), reverse=True)
                keep_q = {(s, o) for _, s, o in ks[:rem_B]}
            else:
                r_slots = rem_B - len(keep_q)
                if r_slots > 0 and overflow_p:
                    overflow_p.sort(key=lambda x: -x[0])
                    for _, s, o in overflow_p[:r_slots]:
                        keep_q.add((s, o))
            quota: Dict[int, int] = defaultdict(int)
            for s, _o in keep_q:
                quota[s] += 1
            new_st: Dict[int, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
            new_cnt = 0
            for _eff, _lt, s, o, val in hot_p:
                new_st[s][o] = val
                new_cnt += 1
            use_count = (mode == "twotier_count")
            for s, q_s in quota.items():
                lst = cold_s.get(s)
                if not lst:
                    continue
                if use_count:
                    lst.sort(key=lambda x: (-x[1], -x[2]))
                else:
                    lst.sort(key=lambda x: (-x[0], -x[2]))
                for _eff, _c, _lt, o, val in lst[:q_s]:
                    new_st[s][o] = val
                    new_cnt += 1
            return new_st, new_cnt

        k_min = 0 if mode == "global_decay" else self.min_per_subj

        if mode == "count_hybrid":
            keep_q: Set[Tuple[int, int]] = set()
            overflow: List[Tuple[float, int, int]] = []
            for s, d in state.items():
                lst = [(m * exp(-(current_t - lt) / tau), o) for o, (lt, m, _c) in d.items()]
                lst.sort(key=lambda x: -x[0])
                for _, o in lst[:k_min]:
                    keep_q.add((s, o))
                for sc, o in lst[k_min:]:
                    overflow.append((sc, s, o))
            if len(keep_q) > B:
                scored = [(state[s][o][1] * exp(-(current_t - state[s][o][0]) / tau), s, o) for s, o in keep_q]
                scored.sort(key=lambda x: -x[0])
                keep_q = {(s, o) for _, s, o in scored[:B]}
            else:
                rem = B - len(keep_q)
                if rem > 0 and overflow:
                    overflow.sort(key=lambda x: -x[0])
                    for _, s, o in overflow[:rem]:
                        keep_q.add((s, o))
            quota: Dict[int, int] = defaultdict(int)
            for s, _o in keep_q:
                quota[s] += 1
            new_st: Dict[int, Dict[int, Tuple[int, float, int]]] = defaultdict(dict)
            new_cnt = 0
            for s, q_s in quota.items():
                d = state.get(s)
                if not d:
                    continue
                lst_c = [(val[2], val[0], o, val) for o, val in d.items()]
                lst_c.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, o, val in lst_c[:q_s]:
                    new_st[s][o] = val
                    new_cnt += 1
            return new_st, new_cnt

        use_count = (mode == "pure_count")
        kept: List[Tuple[float, int, int, int, Tuple[int, float, int]]] = []
        overflow_u: List[Tuple[float, int, int, int, Tuple[int, float, int]]] = []
        for s, d in state.items():
            lst = []
            for o, val in d.items():
                lt, m, c = val
                sc = float(c) if use_count else (m * exp(-(current_t - lt) / tau))
                lst.append((sc, lt, o, val))
            lst.sort(key=lambda x: (-x[0], -x[1]))
            if k_min > 0:
                for sc, lt, o, val in lst[:k_min]:
                    kept.append((sc, lt, s, o, val))
                for sc, lt, o, val in lst[k_min:]:
                    overflow_u.append((sc, lt, s, o, val))
            else:
                for sc, lt, o, val in lst:
                    overflow_u.append((sc, lt, s, o, val))
        if len(kept) > B:
            kept.sort(key=lambda x: (-x[0], -x[1]))
            final = kept[:B]
        else:
            rem = B - len(kept)
            if rem > 0 and overflow_u:
                overflow_u.sort(key=lambda x: (-x[0], -x[1]))
                final = kept + overflow_u[:rem]
            else:
                final = kept
        new_st = defaultdict(dict)
        for _sc, _lt, s, o, val in final:
            new_st[s][o] = val
        return new_st, len(final)

    def enforce_budget(self, current_t: int) -> float:
        """Enforce strict budget B on primary & auxiliary L1 SSTables. Returns eviction time (ms)."""
        if self.max_edges is None or self.evict_mode == "none":
            return 0.0
        if self._sr_count <= self.max_edges and self._s_count <= self.max_edges and self._o_count <= self.max_edges:
            return 0.0
        t0 = time.perf_counter()
        self._prune_sr(current_t)
        self.s_state, self._s_count = self._prune_pair_state(self.s_state, self._s_count, self.tau_s, current_t)
        self.o_state, self._o_count = self._prune_pair_state(self.o_state, self._o_count, self.tau_inv, current_t)
        return (time.perf_counter() - t0) * 1000.0

    def subject_coverage(self, all_subjects: Set[int]) -> float:
        active_s = {s for (s, _r), d in self.sr_state.items() if d}
        return round(100.0 * len(active_s & all_subjects) / max(1, len(all_subjects)), 2)

    def score_query(self, s: int, r: int, t: int) -> Dict[int, float]:
        scores: Dict[int, float] = defaultdict(float)
        exp = math.exp
        d_sr = self.sr_state.get((s, r))
        if d_sr:
            w_sr, tau_sr = self.w_sr, self.tau_sr
            for o, (lt, m, _c) in d_sr.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w_sr * m * exp(-dt / tau_sr)
        d_s = self.s_state.get(s)
        if d_s:
            w_s, tau_s = self.w_s, self.tau_s
            for o, (lt, m, _c) in d_s.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w_s * m * exp(-dt / tau_s)
        d_o = self.o_state.get(s)
        if d_o:
            w_inv, tau_inv = self.w_inv, self.tau_inv
            for o, (lt, m, _c) in d_o.items():
                dt = t - lt
                if dt > 0:
                    scores[o] += w_inv * m * exp(-dt / tau_inv)
        return dict(scores)


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def measure_ram_profile(
    arm_name: str,
    ds: ICEWS14Dataset,
    test_by_t: List[Tuple[int, List[Quad]]],
    budget: int | None,
    evict_mode: str,
) -> Dict[str, float]:
    """Measure exact tracemalloc RAM (start, end, peak during compaction) without distorting query latency."""
    gc.collect()
    tracemalloc.start()
    t_test_start = min(q.t for q in ds.test)

    if arm_name == "raw_unbounded":
        m: Any = RecencyBackbone(ds.num_entities)
        m.ingest(ds.train, update_fallback=True)
        m.ingest(ds.valid, update_fallback=False)
    elif arm_name == "sw_online":
        assert budget is not None
        m = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget)
        m.ingest(ds.train, update_fallback=True)
        m.ingest(ds.valid, update_fallback=False)
    else:
        m = OnlineTwoTierLSMBackbone(
            ds.num_entities, max_edges=budget, evict_mode=evict_mode, min_per_subj=3, hot_window=14
        )
        m.ingest_raw(ds.train, update_fallback=True)
        m.ingest_raw(ds.valid, update_fallback=False)
        m.enforce_budget(t_test_start)

    gc.collect()
    start_ram_b, _ = tracemalloc.get_traced_memory()

    # Replay up to 30 test days of writes & online evictions (no scoring) to capture true online steady & peak RAM
    for t, day_quads in test_by_t[:30]:
        if arm_name == "raw_unbounded":
            m.ingest(day_quads, update_fallback=False)
        elif arm_name == "sw_online":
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
) -> Dict[str, Any]:
    # Pass 1: Zero-overhead timing & exact online replay (NO tracemalloc distortion!)
    gc.collect()
    t_test_start = min(q.t for q in ds.test)
    t_write0 = time.perf_counter()

    if arm_name == "raw_unbounded":
        model: Any = RecencyBackbone(ds.num_entities)
        model.ingest(ds.train, update_fallback=True)
        model.ingest(ds.valid, update_fallback=False)
        pre_prune_ms = 0.0
    elif arm_name == "sw_online":
        assert budget is not None
        model = OnlineSlidingWindowBackbone(ds.num_entities, max_raw_edges=budget)
        model.ingest(ds.train, update_fallback=True)
        model.ingest(ds.valid, update_fallback=False)
        pre_prune_ms = 0.0
    else:
        model = OnlineTwoTierLSMBackbone(
            ds.num_entities,
            max_edges=budget,
            evict_mode=evict_mode,
            min_per_subj=3,
            hot_window=14,
        )
        model.ingest_raw(ds.train, update_fallback=True)
        model.ingest_raw(ds.valid, update_fallback=False)
        pre_prune_ms = model.enforce_budget(t_test_start)

    pre_ingest_s = time.perf_counter() - t_write0

    # Record start-of-test coverage & counts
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
    daily_trace: List[Dict[str, Any]] = []

    # Strict Online Daily Replay Loop
    for day_idx, (t, day_quads) in enumerate(test_by_t):
        # 1. Predict all queries on day t (strictly tau < t) & measure per-query latency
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

        # 2. Ingest day t & immediately enforce strict online budget B
        ev_ms = 0.0
        if arm_name == "raw_unbounded":
            model.ingest(day_quads, update_fallback=False)
            cur_primary = sum(len(ts) for d in model.sr_hist.values() for ts in d.values())
            cur_aux = cur_primary * 2
            cur_l0 = 0
        elif arm_name == "sw_online":
            ev_ms = model.ingest(day_quads, update_fallback=False)
            cur_primary = model.active_edges()
            cur_aux = cur_primary * 2
            cur_l0 = 0
        else:
            model.ingest_raw(day_quads, update_fallback=False)
            ev_ms = model.enforce_budget(t)
            if ev_ms > 0.0:
                evict_triggers += 1
                daily_evict_ms_total += ev_ms
            cur_primary = model._sr_count
            cur_aux = model._s_count + model._o_count
            cur_l0 = len(model.l0_log)

        stride = max(1, len(test_by_t) // 60)
        if day_idx % stride == 0 or day_idx == len(test_by_t) - 1:
            daily_trace.append({
                "t": int(t),
                "primary_edges": int(cur_primary),
                "aux_edges": int(cur_aux),
                "l0_edges": int(cur_l0),
                "evict_ms": round(ev_ms, 2),
            })

    end_cov = 100.0 if arm_name == "raw_unbounded" else model.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)

    del model
    gc.collect()

    # Pass 2: Exact tracemalloc RAM profile on the identical write + online eviction path
    ram = measure_ram_profile(arm_name, ds, test_by_t, budget, evict_mode)

    return {
        "budget_cap": budget,
        "start_primary_edges": start_sr,
        "end_primary_edges": daily_trace[-1]["primary_edges"],
        "max_primary_edges": max(d["primary_edges"] for d in daily_trace),
        "end_aux_edges": daily_trace[-1]["aux_edges"],
        "end_l0_edges": daily_trace[-1]["l0_edges"],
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
        "online_evict_total_ms": round(daily_evict_ms_total, 1),
        "online_evict_avg_ms": round(daily_evict_ms_total / max(1, evict_triggers), 1),
        "daily_trace": daily_trace,
    }


def run_dataset(name: str, data_dir: Path) -> Dict[str, Any]:
    print(f"\n{'='*72}\nRunning Strict Online Fixed-Budget Daily Replay: {name}\n{'='*72}", flush=True)
    ds = ICEWS14Dataset(data_dir)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    n_hist = len(hist)
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    print(f"  pre-test={n_hist:,}, test={len(ds.test):,}, test_days={len(test_by_t)}, "
          f"subjects={len(all_hist_subjects):,}, tail_subjs(deg<=10)={len(tail_subjects):,}", flush=True)

    res: Dict[str, Any] = {
        "pre_test_raw_edges": n_hist,
        "test_facts": len(ds.test),
        "test_days": len(test_by_t),
        "pre_test_subjects": len(all_hist_subjects),
        "tail_subjects_deg_le_10": len(tail_subjects),
        "unbounded": {},
        "budgets": {},
    }

    for arm, mode in [("raw_unbounded", "none"), ("lsm_natural", "none")]:
        r = run_single_arm(arm, ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects, None, mode)
        res["unbounded"][arm] = r
        print(f"  [{arm:22s}] MRR={r['mrr']:.4f} | Tail={r['tail_mrr']:.4f} | P95={r['p95_us']:6.1f}us | "
              f"RAM(end/pk)={r['end_ram_mb']:5.1f}/{r['peak_ram_mb']:5.1f}MB | edges={r['end_primary_edges']:,}", flush=True)

    for pct in (0.20, 0.05):
        bkey = f"{int(pct * 100)}%"
        B = max(1, int(n_hist * pct))
        res["budgets"][bkey] = {"budget_cap": B, "arms": {}}
        print(f"  --- Budget {bkey} (strict daily cap B = {B:,}) ---", flush=True)
        arm_specs = [
            ("sw_online", "sw"),
            ("global_decay_online", "global_decay"),
            ("single_tier_count_online", "count_hybrid"),
            ("twotier_decay_online", "twotier_decay"),
            ("twotier_count_online", "twotier_count"),
        ]
        for arm, mode in arm_specs:
            r = run_single_arm(arm, ds, test_by_t, filter_idx, tail_subjects, all_hist_subjects, B, mode)
            res["budgets"][bkey]["arms"][arm] = r
            print(
                f"  [{arm:24s}] MRR={r['mrr']:.4f} | Tail={r['tail_mrr']:.4f} | P95={r['p95_us']:6.1f}us | "
                f"RAM(end/pk)={r['end_ram_mb']:5.1f}/{r['peak_ram_mb']:5.1f}MB | "
                f"maxE={r['max_primary_edges']:,} | cov={r['start_subj_cov_pct']:.1f}%->{r['end_subj_cov_pct']:.1f}% | "
                f"evict={r['online_evict_triggers']}x({r['online_evict_avg_ms']}ms)",
                flush=True,
            )
    return res


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "online_bounded_replay_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {}
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    for name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        if name in report:
            print(f"Skipping already completed {name} (loaded from checkpoint).", flush=True)
            continue
        report[name] = run_dataset(name, root / "data" / folder)
        # Incremental save after each dataset
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  -> Saved checkpoint to {out_path}", flush=True)

    print("\nALL DONE! Final report saved to:", out_path)


if __name__ == "__main__":
    main()
