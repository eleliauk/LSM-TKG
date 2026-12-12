"""
Paper 2.3 P0 Unified Full-Lifecycle Experiment Suite (Pure CPU, Multi-Core):
  Part A: Unified Table 3 with In-Place Eviction (eliminating ~1.9x dict-rebuild heap spike)
          AND full test-phase End-to-End Wall Time (T_write + T_compact + T_query).
  Part B: Unified Full-Lifecycle Table 8 (3-Way Cold Eviction Key Ablation: count / t_last / decay / random)
          under the EXACT same full-lifecycle daily streaming protocol across all 5 benchmarks.
  Part C: Unified Full-Lifecycle Table 7B (Write Timescale Sweep: tau_write in {30d, 90d, 365d, inf}
          + Hot+Global LFU + Hot+1slot+Global LFU) under the EXACT same full-lifecycle protocol.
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

import numpy as np

from data_loader import ICEWS14Dataset, Quad
from eval_icews_online_replay import (
    OnlineSlidingWindowBackbone,
    OnlineTwoTierLSMBackbone,
    percentile,
)
from eval_paper22_cold_key_ablation import ColdKeyAblationLSM
from eval_revision_p0_controls import FlexibleTwoTierLSM, paired_bootstrap_ci
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks
from fast_backbone import RecencyBackbone


class InPlaceFlexibleTwoTierLSM(FlexibleTwoTierLSM):
    """
    Mathematically identical to FlexibleTwoTierLSM, but performs IN-PLACE dict deletion
    during compaction instead of rebuilding a duplicate dict (eliminating the ~1.9x peak
    Python heap allocation spike). Also supports arbitrary cold_key in
    {"count", "t_last", "decay", "random"} and independent tau_write.
    """

    def __init__(
        self,
        *args: Any,
        cold_key: str = "count",
        tau_write: float | None = None,
        global_lfu: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.cold_key = cold_key
        self.tau_write = tau_write  # if set, tracks decayed write-mass M_write in parallel
        self.global_lfu = global_lfu
        # Parallel write-mass maps used only when tau_write is finite
        self.sr_wmass: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
        self.s_wmass: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.o_wmass: Dict[int, Dict[int, float]] = defaultdict(dict)

    def ingest_raw(self, quads: List[Quad], update_fallback: bool = True) -> None:
        if self.tau_write is None:
            super().ingest_raw(quads, update_fallback=update_fallback)
            return
        exp = math.exp
        tau_sr, tau_s, tau_inv = self.tau_sr, self.tau_s, self.tau_inv
        tw = self.tau_write
        for q in quads:
            s, r, o, t = q.s, q.r, q.o, q.t
            if update_fallback:
                self.obj_freq[o] += 1

            # Primary (s, r, o)
            d = self.sr_state[(s, r)]
            prev = d.get(o)
            if prev is None:
                d[o] = (t, 1.0, 1)
                self.sr_wmass[(s, r)][o] = 1.0
                self._sr_count += 1
            else:
                lt, m, c = prev
                dt = t - lt
                d[o] = (t, m * exp(-dt / tau_sr) + 1.0, c + 1)
                wm = self.sr_wmass[(s, r)].get(o, 1.0)
                self.sr_wmass[(s, r)][o] = wm * exp(-dt / tw) + 1.0

            # Aux s -> o
            ds_map = self.s_state[s]
            prev_s = ds_map.get(o)
            if prev_s is None:
                ds_map[o] = (t, 1.0, 1)
                self.s_wmass[s][o] = 1.0
                self._s_count += 1
            else:
                lt, m, c = prev_s
                dt = t - lt
                ds_map[o] = (t, m * exp(-dt / tau_s) + 1.0, c + 1)
                wm = self.s_wmass[s].get(o, 1.0)
                self.s_wmass[s][o] = wm * exp(-dt / tw) + 1.0

            # Aux o -> s
            do_map = self.o_state[o]
            prev_o = do_map.get(s)
            if prev_o is None:
                do_map[s] = (t, 1.0, 1)
                self.o_wmass[o][s] = 1.0
                self._o_count += 1
            else:
                lt, m, c = prev_o
                dt = t - lt
                do_map[s] = (t, m * exp(-dt / tau_inv) + 1.0, c + 1)
                wm = self.o_wmass[o].get(s, 1.0)
                self.o_wmass[o][s] = wm * exp(-dt / tw) + 1.0

        if update_fallback:
            self._rebuild_fallback()

    def _sort_cold_sr(self, lst: List[Tuple[float, int, int, int, int, float]]) -> None:
        if self.tau_write is not None:
            lst.sort(key=lambda x: (-x[5], -x[2]))
            return
        ck = self.cold_key
        if ck == "count":
            lst.sort(key=lambda x: (-x[1], -x[2]))
        elif ck == "t_last":
            lst.sort(key=lambda x: (-x[2], -x[1]))
        elif ck == "decay":
            lst.sort(key=lambda x: (-x[0], -x[2]))
        elif ck == "random":
            lst.sort(key=lambda x: hash((x[3], x[4], 42)))
        else:
            raise ValueError(f"Unknown cold_key: {ck}")

    def _sort_cold_aux(self, lst: List[Tuple[float, int, int, int, float]]) -> None:
        if self.tau_write is not None:
            lst.sort(key=lambda x: (-x[4], -x[2]))
            return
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

    def _del_sr(self, s: int, r: int, o: int) -> None:
        d = self.sr_state.get((s, r))
        if d is not None and o in d:
            del d[o]
            self._sr_count -= 1
            if not d:
                del self.sr_state[(s, r)]
        if self.tau_write is not None:
            wd = self.sr_wmass.get((s, r))
            if wd is not None and o in wd:
                del wd[o]
                if not wd:
                    del self.sr_wmass[(s, r)]

    def _del_aux(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, int]]],
        wmass: Dict[int, Dict[int, float]],
        k: int,
        v: int,
    ) -> int:
        d = state.get(k)
        deleted = 0
        if d is not None and v in d:
            del d[v]
            deleted = 1
            if not d:
                del state[k]
        if self.tau_write is not None:
            wd = wmass.get(k)
            if wd is not None and v in wd:
                del wd[v]
                if not wd:
                    del wmass[k]
        return deleted

    def _prune_sr(self, current_t: int) -> None:
        B = self.max_edges
        if B is None or self._sr_count <= B:
            return
        exp = math.exp
        tau = self.tau_sr
        tw = self.tau_write
        hot_cap = int(B * self.hot_cap_ratio)

        hot_items: List[Tuple[float, int, int, int, int, float]] = []
        cold_by_s: Dict[int, List[Tuple[float, int, int, int, int, float]]] = defaultdict(list)
        for (s, r), d in self.sr_state.items():
            wd = self.sr_wmass.get((s, r)) if tw is not None else None
            for o, (lt, m, c) in d.items():
                dt = current_t - lt
                eff = m * exp(-dt / tau)
                wm_eff = (wd.get(o, 1.0) * exp(-dt / tw)) if (tw is not None and wd is not None) else float(c)
                if dt <= self.hot_window:
                    hot_items.append((eff, c, lt, s, r, o, wm_eff))  # type: ignore[arg-type]
                else:
                    cold_by_s[s].append((eff, c, lt, r, o, wm_eff))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[2]))
            for eff, c, lt, s, r, o, wm_eff in hot_items[hot_cap:]:  # type: ignore[misc]
                cold_by_s[s].append((eff, c, lt, r, o, wm_eff))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        if rem_B <= 0:
            for s, lst in cold_by_s.items():
                for _eff, _c, _lt, r, o, _wm in lst:
                    self._del_sr(s, r, o)
            return

        if not cold_by_s:
            return

        if self.global_lfu:
            # Hot pinning + Global LFU (no per-subject quota)
            all_cold: List[Tuple[int, int, int, int, int]] = []
            for s, lst in cold_by_s.items():
                for _eff, c, lt, r, o, _wm in lst:
                    all_cold.append((c, lt, s, r, o))
            if len(all_cold) > rem_B:
                all_cold.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, s, r, o in all_cold[rem_B:]:
                    self._del_sr(s, r, o)
            return

        if self.evict_mode == "hot_1slot_lfu":
            floor_items: List[Tuple[int, int, int, int, int]] = []
            overflow: List[Tuple[int, int, int, int, int]] = []
            for s, lst in cold_by_s.items():
                lst.sort(key=lambda x: (-x[1], -x[2]))
                best = lst[0]
                floor_items.append((best[1], best[2], s, best[3], best[4]))
                for item in lst[1:]:
                    overflow.append((item[1], item[2], s, item[3], item[4]))
            if len(floor_items) > rem_B:
                floor_items.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, s, r, o in floor_items[rem_B:]:
                    self._del_sr(s, r, o)
                for _c, _lt, s, r, o in overflow:
                    self._del_sr(s, r, o)
            else:
                r_slots = rem_B - len(floor_items)
                if len(overflow) > r_slots:
                    overflow.sort(key=lambda x: (-x[0], -x[1]))
                    for _c, _lt, s, r, o in overflow[r_slots:]:
                        self._del_sr(s, r, o)
            return

        # Standard Two-Stage: Phase 1 decay-aware adaptive quota + Phase 2 decoupled cold_key
        k_min = self._effective_kmin(rem_B, len(cold_by_s))
        self.kmin_used_log.append(k_min)
        keep_q: List[Tuple[float, int]] = []  # (eff, s)
        overflow_tt: List[Tuple[float, int]] = []
        for s, lst in cold_by_s.items():
            lst.sort(key=lambda x: -x[0])
            for item in lst[:k_min]:
                keep_q.append((item[0], s))
            for item in lst[k_min:]:
                overflow_tt.append((item[0], s))

        quota: Dict[int, int] = defaultdict(int)
        if len(keep_q) > rem_B:
            keep_q.sort(key=lambda x: -x[0])
            for _eff, s in keep_q[:rem_B]:
                quota[s] += 1
        else:
            for _eff, s in keep_q:
                quota[s] += 1
            r_slots = rem_B - len(keep_q)
            if r_slots > 0 and overflow_tt:
                overflow_tt.sort(key=lambda x: -x[0])
                for _eff, s in overflow_tt[:r_slots]:
                    quota[s] += 1

        # In-place deletion of non-selected cold edges
        for s, lst in cold_by_s.items():
            q_s = quota.get(s, 0)
            if q_s == 0:
                for _eff, _c, _lt, r, o, _wm in lst:
                    self._del_sr(s, r, o)
            elif q_s < len(lst):
                self._sort_cold_sr(lst)
                for _eff, _c, _lt, r, o, _wm in lst[q_s:]:
                    self._del_sr(s, r, o)

    def _prune_aux_inplace(
        self,
        state: Dict[int, Dict[int, Tuple[int, float, int]]],
        wmass: Dict[int, Dict[int, float]],
        cur_count: int,
        tau: float,
        current_t: int,
    ) -> int:
        B = self.max_edges
        if B is None or cur_count <= B:
            return cur_count
        exp = math.exp
        tw = self.tau_write
        hot_cap = int(B * self.hot_cap_ratio)

        hot_items: List[Tuple[float, int, int, int, int, float]] = []
        cold_by_k: Dict[int, List[Tuple[float, int, int, int, float]]] = defaultdict(list)
        for k, d in state.items():
            wd = wmass.get(k) if tw is not None else None
            for v, (lt, m, c) in d.items():
                dt = current_t - lt
                eff = m * exp(-dt / tau)
                wm_eff = (wd.get(v, 1.0) * exp(-dt / tw)) if (tw is not None and wd is not None) else float(c)
                if dt <= self.hot_window:
                    hot_items.append((eff, c, lt, k, v, wm_eff))
                else:
                    cold_by_k[k].append((eff, c, lt, v, wm_eff))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[2]))
            for eff, c, lt, k, v, wm_eff in hot_items[hot_cap:]:
                cold_by_k[k].append((eff, c, lt, v, wm_eff))
            hot_items = hot_items[:hot_cap]

        rem_B = B - len(hot_items)
        if rem_B <= 0:
            for k, lst in cold_by_k.items():
                for _eff, _c, _lt, v, _wm in lst:
                    cur_count -= self._del_aux(state, wmass, k, v)
            return cur_count

        if not cold_by_k:
            return cur_count

        if self.global_lfu:
            all_cold: List[Tuple[int, int, int, int]] = []
            for k, lst in cold_by_k.items():
                for _eff, c, lt, v, _wm in lst:
                    all_cold.append((c, lt, k, v))
            if len(all_cold) > rem_B:
                all_cold.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, k, v in all_cold[rem_B:]:
                    cur_count -= self._del_aux(state, wmass, k, v)
            return cur_count

        if self.evict_mode == "hot_1slot_lfu":
            floor_items: List[Tuple[int, int, int, int]] = []
            overflow: List[Tuple[int, int, int, int]] = []
            for k, lst in cold_by_k.items():
                lst.sort(key=lambda x: (-x[1], -x[2]))
                best = lst[0]
                floor_items.append((best[1], best[2], k, best[3]))
                for item in lst[1:]:
                    overflow.append((item[1], item[2], k, item[3]))
            if len(floor_items) > rem_B:
                floor_items.sort(key=lambda x: (-x[0], -x[1]))
                for _c, _lt, k, v in floor_items[rem_B:]:
                    cur_count -= self._del_aux(state, wmass, k, v)
                for _c, _lt, k, v in overflow:
                    cur_count -= self._del_aux(state, wmass, k, v)
            else:
                r_slots = rem_B - len(floor_items)
                if len(overflow) > r_slots:
                    overflow.sort(key=lambda x: (-x[0], -x[1]))
                    for _c, _lt, k, v in overflow[r_slots:]:
                        cur_count -= self._del_aux(state, wmass, k, v)
            return cur_count

        k_min = self._effective_kmin(rem_B, len(cold_by_k))
        keep_q: List[Tuple[float, int]] = []
        overflow_tt: List[Tuple[float, int]] = []
        for k, lst in cold_by_k.items():
            lst.sort(key=lambda x: -x[0])
            for item in lst[:k_min]:
                keep_q.append((item[0], k))
            for item in lst[k_min:]:
                overflow_tt.append((item[0], k))

        quota: Dict[int, int] = defaultdict(int)
        if len(keep_q) > rem_B:
            keep_q.sort(key=lambda x: -x[0])
            for _eff, k in keep_q[:rem_B]:
                quota[k] += 1
        else:
            for _eff, k in keep_q:
                quota[k] += 1
            r_slots = rem_B - len(keep_q)
            if r_slots > 0 and overflow_tt:
                overflow_tt.sort(key=lambda x: -x[0])
                for _eff, k in overflow_tt[:r_slots]:
                    quota[k] += 1

        for k, lst in cold_by_k.items():
            q_k = quota.get(k, 0)
            if q_k == 0:
                for _eff, _c, _lt, v, _wm in lst:
                    cur_count -= self._del_aux(state, wmass, k, v)
            elif q_k < len(lst):
                self._sort_cold_aux(lst)
                for _eff, _c, _lt, v, _wm in lst[q_k:]:
                    cur_count -= self._del_aux(state, wmass, k, v)
        return cur_count

    def enforce_budget(self, current_t: int) -> float:
        if self.max_edges is None:
            return 0.0
        t0 = time.perf_counter()
        self._prune_sr(current_t)
        self._s_count = self._prune_aux_inplace(self.s_state, self.s_wmass, self._s_count, self.tau_s, current_t)
        self._o_count = self._prune_aux_inplace(self.o_state, self.o_wmass, self._o_count, self.tau_inv, current_t)
        return (time.perf_counter() - t0) * 1000.0


def _build_fallback_order(ds: ICEWS14Dataset) -> Dict[int, int]:
    obj_freq: Counter[int] = Counter(q.o for q in ds.train)
    ordered = [e for e, _ in obj_freq.most_common()]
    seen = set(ordered)
    for e in range(ds.num_entities):
        if e not in seen:
            ordered.append(e)
    return {e: idx for idx, e in enumerate(ordered)}


# =============================================================================
# PART A: Unified Table 3 with In-Place Eviction + End-to-End Wall Time
# =============================================================================

def _build_part_a_model(arm: str, num_entities: int, budget: int | None) -> Any:
    if arm == "raw_unbounded":
        return RecencyBackbone(num_entities)
    if arm == "lsm_folded":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=None, evict_mode="none", hot_window=14)
    assert budget is not None
    if arm == "sw_online":
        return OnlineSlidingWindowBackbone(num_entities, max_raw_edges=budget)
    if arm == "global_decay_online":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=budget, evict_mode="global_decay", hot_window=14)
    if arm == "lsm_no_hot":
        return OnlineTwoTierLSMBackbone(num_entities, max_edges=budget, evict_mode="count_hybrid", min_per_subj=3, hot_window=14)
    if arm == "lsm_coupled_decay":
        return FlexibleTwoTierLSM(
            num_entities, max_edges=budget, evict_mode="twotier_decay",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35,
        )
    if arm == "lsm_adaptive_rebuild":
        return FlexibleTwoTierLSM(
            num_entities, max_edges=budget, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35,
        )
    if arm == "lsm_adaptive_inplace":
        return InPlaceFlexibleTwoTierLSM(
            num_entities, max_edges=budget, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, cold_key="count",
        )
    raise ValueError(f"Unknown arm: {arm}")


def _worker_part_a(payload: Tuple[str, str, str, int | None]) -> Tuple[str, str, Dict[str, Any], List[int]]:
    ds_name, folder, arm, budget = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)

    # Pass 1: Zero-overhead accuracy + full End-to-End timing
    gc.collect()
    m = _build_part_a_model(arm, ds.num_entities, budget)
    t_pre0 = time.perf_counter()
    for t, dq in pre_by_t:
        if arm in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
        else:
            m.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m.enforce_budget(t)
    pre_wall_s = time.perf_counter() - t_pre0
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
        if arm in ("raw_unbounded", "sw_online"):
            m.ingest(dq, update_fallback=False)
            write_total_s += time.perf_counter() - tw0
        else:
            m.ingest_raw(dq, update_fallback=False)
            write_total_s += time.perf_counter() - tw0
            if budget is not None:
                ev_ms = m.enforce_budget(t)
                if ev_ms > 0.0:
                    evict_total_s += ev_ms / 1000.0
                    evict_triggers += 1

    e2e_test_s = query_total_s + write_total_s + evict_total_s
    end_cov = 100.0 if arm == "raw_unbounded" else m.subject_coverage(all_hist_subjects)
    s_all = summarize_ranks(ranks_all)
    s_tail = summarize_ranks(ranks_tail)
    del m
    gc.collect()

    # Pass 2: Full-lifecycle tracemalloc Python heap RAM profile
    gc.collect()
    tracemalloc.start()
    m2 = _build_part_a_model(arm, ds.num_entities, budget)
    for t, dq in pre_by_t:
        if arm in ("raw_unbounded", "sw_online"):
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m2.enforce_budget(t)
    for t, dq in test_by_t[:30]:
        if arm in ("raw_unbounded", "sw_online"):
            m2.ingest(dq, update_fallback=False)
        else:
            m2.ingest_raw(dq, update_fallback=False)
            if budget is not None:
                m2.enforce_budget(t)
    gc.collect()
    steady_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del m2
    gc.collect()

    mb = 1024.0 * 1024.0
    res = {
        "budget_cap": budget,
        "mrr": round(s_all["mrr"], 4),
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "p50_us": round(percentile(latencies_us, 0.50), 1),
        "p95_us": round(percentile(latencies_us, 0.95), 1),
        "evict_avg_ms": round((evict_total_s * 1000.0) / max(1, evict_triggers), 1),
        "evict_triggers": evict_triggers,
        "test_query_s": round(query_total_s, 3),
        "test_write_s": round(write_total_s, 3),
        "test_compact_s": round(evict_total_s, 3),
        "test_e2e_s": round(e2e_test_s, 3),
        "pre_lifecycle_s": round(pre_wall_s, 2),
        "steady_heap_mb": round(steady_b / mb, 2),
        "peak_heap_mb": round(peak_b / mb, 2),
        "end_subj_cov_pct": end_cov,
    }
    bkey = "unbounded" if budget is None else str(budget)
    print(
        f"  [PartA][{ds_name:10s}][{bkey:9s}][{arm:20s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} "
        f"P95={res['p95_us']:6.1f}us E2E={res['test_e2e_s']:6.2f}s (Q={res['test_query_s']:.2f}+C={res['test_compact_s']:.2f}) "
        f"Heap={res['steady_heap_mb']:5.1f}/{res['peak_heap_mb']:5.1f}MB",
        flush=True,
    )
    return bkey, arm, res, ranks_all


# =============================================================================
# PART B: Full-Lifecycle Table 8 (3-Way Cold Eviction Key Ablation)
# =============================================================================

def _worker_part_b(payload: Tuple[str, str, float, float, int, float, str]) -> Tuple[str, str, Dict[str, Any], List[int], List[int]]:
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
        cold_key=cold_key,
    )
    # Full-lifecycle streaming across train + valid!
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
        "hits@1": round(s_all["hits@1"], 4),
        "hits@10": round(s_all["hits@10"], 4),
        "tail_mrr": round(s_tail["mrr"], 4),
        "end_subj_cov_pct": cov,
    }
    print(
        f"  [PartB][{label:24s}][{cold_key:6s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} cov={cov:5.1f}%",
        flush=True,
    )
    return label, cold_key, res, ranks_all, ranks_tail


# =============================================================================
# PART C: Full-Lifecycle Table 7B (Write Timescale Sweep + LFU Controls)
# =============================================================================

def _worker_part_c(payload: Tuple[str, str, str]) -> Tuple[str, str, Dict[str, Any], List[int], List[int]]:
    ds_name, folder, arm = payload
    root = Path(__file__).resolve().parent.parent.parent
    ds = ICEWS14Dataset(root / "data" / folder)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)

    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * 0.05))
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}
    fb_order = _build_fallback_order(ds)

    if arm == "hot_global_lfu":
        m = InPlaceFlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, global_lfu=True,
        )
    elif arm == "hot_1slot_lfu":
        m = InPlaceFlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="hot_1slot_lfu",
            min_per_subj=1, adaptive_kmin=False, hot_window=14, hot_cap_ratio=0.35,
        )
    elif arm == "tw_30d":
        m = InPlaceFlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, tau_write=30.0,
        )
    elif arm == "tw_90d":
        m = InPlaceFlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, tau_write=90.0,
        )
    elif arm == "tw_365d":
        m = InPlaceFlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35, tau_write=365.0,
        )
    elif arm == "tw_inf_fixed_k3":
        m = FlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=False, hot_window=14, hot_cap_ratio=0.35,
        )
    elif arm == "tw_inf_adaptive":
        m = FlexibleTwoTierLSM(
            ds.num_entities, max_edges=B, evict_mode="twotier_count",
            min_per_subj=3, adaptive_kmin=True, hot_window=14, hot_cap_ratio=0.35,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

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
    print(
        f"  [PartC][{ds_name:10s}][{arm:16s}] MRR={res['mrr']:.4f} Tail={res['tail_mrr']:.4f} cov={cov:5.1f}%",
        flush=True,
    )
    return ds_name, arm, res, ranks_all, ranks_tail


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "results" / "online_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, max(1, os.cpu_count() or 4))
    t0 = time.perf_counter()

    # --- PART A ---
    p_a = out_dir / "v23_unified_table3_inplace_e2e.json"
    rep_a: Dict[str, Any] = json.loads(p_a.read_text(encoding="utf-8")) if p_a.exists() else {}
    print(f"=== PART A: Unified Table 3 (In-Place + E2E Wall Time) [{n_workers} workers] ===", flush=True)
    for ds_name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        if ds_name in rep_a:
            print(f"  [PartA] skip {ds_name}", flush=True)
            continue
        ds = ICEWS14Dataset(root / "data" / folder)
        n_hist = len(ds.train) + len(ds.valid)
        b20, b5 = max(1, int(n_hist * 0.20)), max(1, int(n_hist * 0.05))
        del ds
        gc.collect()
        jobs: List[Tuple[str, str, str, int | None]] = [
            (ds_name, folder, "raw_unbounded", None),
            (ds_name, folder, "lsm_folded", None),
        ]
        for b in (b20, b5):
            for arm in (
                "sw_online",
                "global_decay_online",
                "lsm_no_hot",
                "lsm_coupled_decay",
                "lsm_adaptive_rebuild",
                "lsm_adaptive_inplace",
            ):
                jobs.append((ds_name, folder, arm, b))

        ds_res: Dict[str, Any] = {
            "pre_test_raw_edges": n_hist,
            "unbounded": {},
            "budgets": {"20%": {"budget_cap": b20, "arms": {}}, "5%": {"budget_cap": b5, "arms": {}}},
        }
        ranks_store: Dict[Tuple[str, str], List[int]] = {}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_worker_part_a, j) for j in jobs]):
                bkey, arm, res, r_all = fut.result()
                if bkey == "unbounded":
                    ds_res["unbounded"][arm] = res
                elif int(bkey) == b20:
                    ds_res["budgets"]["20%"]["arms"][arm] = res
                    ranks_store[("20%", arm)] = r_all
                else:
                    ds_res["budgets"]["5%"]["arms"][arm] = res
                    ranks_store[("5%", arm)] = r_all

        for btag in ("20%", "5%"):
            r_lsm = ranks_store[(btag, "lsm_adaptive_inplace")]
            ds_res["budgets"][btag]["ci_lsm_minus_coupled_decay"] = paired_bootstrap_ci(
                r_lsm, ranks_store[(btag, "lsm_coupled_decay")]
            )
            ds_res["budgets"][btag]["ci_lsm_minus_sw"] = paired_bootstrap_ci(
                r_lsm, ranks_store[(btag, "sw_online")]
            )
        rep_a[ds_name] = ds_res
        p_a.write_text(json.dumps(rep_a, indent=2), encoding="utf-8")

    # --- PART B ---
    p_b = out_dir / "v23_full_lifecycle_table8_cold_key.json"
    rep_b: Dict[str, Any] = json.loads(p_b.read_text(encoding="utf-8")) if p_b.exists() else {}
    print(f"\n=== PART B: Full-Lifecycle Table 8 (3-Way Cold Key Ablation) [{n_workers} workers] ===", flush=True)
    b_settings = [
        ("ICEWS14_5pct_a0.35", "icews14", 0.05, 0.35, 14, 30.0),
        ("ICEWS18_5pct_a0.35", "icews18", 0.05, 0.35, 14, 30.0),
        ("ICEWS05-15_5pct_a0.35", "icews0515", 0.05, 0.35, 14, 30.0),
        ("YAGO_2pct_a0.35", "yago", 0.02, 0.35, 1, 0.5),
        ("YAGO_2pct_a0.98", "yago", 0.02, 0.98, 1, 0.5),
        ("WIKI_1pct_a0.35", "wiki", 0.01, 0.35, 1, 1.0),
        ("WIKI_1pct_a0.98", "wiki", 0.01, 0.98, 1, 1.0),
    ]
    b_jobs = []
    for label, folder, pct, alpha, whot, tau_sr in b_settings:
        if label in rep_b:
            print(f"  [PartB] skip {label}", flush=True)
            continue
        for ck in ("count", "t_last", "decay", "random"):
            b_jobs.append((label, folder, pct, alpha, whot, tau_sr, ck))

    if b_jobs:
        b_store: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"arms": {}, "_ranks": {}})
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_worker_part_b, j) for j in b_jobs]):
                label, ck, res, r_all, r_tail = fut.result()
                b_store[label]["arms"][ck] = res
                b_store[label]["_ranks"][ck] = (r_all, r_tail)

        for label, data in b_store.items():
            rk = data["_ranks"]
            cis = {
                "count_minus_t_last_all": paired_bootstrap_ci(rk["count"][0], rk["t_last"][0]),
                "count_minus_decay_all": paired_bootstrap_ci(rk["count"][0], rk["decay"][0]),
                "decay_minus_t_last_all": paired_bootstrap_ci(rk["decay"][0], rk["t_last"][0]),
                "t_last_minus_count_all": paired_bootstrap_ci(rk["t_last"][0], rk["count"][0]),
                "count_minus_random_all": paired_bootstrap_ci(rk["count"][0], rk["random"][0]),
            }
            rep_b[label] = {"arms": data["arms"], "paired_bootstrap_95ci": cis}
        p_b.write_text(json.dumps(rep_b, indent=2), encoding="utf-8")

    # --- PART C ---
    p_c = out_dir / "v23_full_lifecycle_table7b_timescale.json"
    rep_c: Dict[str, Any] = json.loads(p_c.read_text(encoding="utf-8")) if p_c.exists() else {}
    print(f"\n=== PART C: Full-Lifecycle Table 7B (Write Timescale Sweep) [{n_workers} workers] ===", flush=True)
    c_arms = ("hot_global_lfu", "hot_1slot_lfu", "tw_30d", "tw_90d", "tw_365d", "tw_inf_fixed_k3", "tw_inf_adaptive")
    c_jobs = []
    for ds_name, folder in [("ICEWS14", "icews14"), ("ICEWS18", "icews18"), ("ICEWS05-15", "icews0515")]:
        if ds_name in rep_c:
            print(f"  [PartC] skip {ds_name}", flush=True)
            continue
        for arm in c_arms:
            c_jobs.append((ds_name, folder, arm))

    if c_jobs:
        c_store: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"arms": {}, "_ranks": {}})
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_worker_part_c, j) for j in c_jobs]):
                ds_name, arm, res, r_all, r_tail = fut.result()
                c_store[ds_name]["arms"][arm] = res
                c_store[ds_name]["_ranks"][arm] = (r_all, r_tail)

        for ds_name, data in c_store.items():
            rk = data["_ranks"]
            cis = {
                "tw_inf_adapt_minus_tw_30d_all": paired_bootstrap_ci(rk["tw_inf_adaptive"][0], rk["tw_30d"][0]),
                "tw_inf_adapt_minus_tw_30d_tail": paired_bootstrap_ci(rk["tw_inf_adaptive"][1], rk["tw_30d"][1]),
                "tw_inf_adapt_minus_tw_365d_all": paired_bootstrap_ci(rk["tw_inf_adaptive"][0], rk["tw_365d"][0]),
            }
            rep_c[ds_name] = {"arms": data["arms"], "paired_bootstrap_95ci": cis}
        p_c.write_text(json.dumps(rep_c, indent=2), encoding="utf-8")

    print(f"\nALL V2.3 P0 UNIFIED SUITE DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
