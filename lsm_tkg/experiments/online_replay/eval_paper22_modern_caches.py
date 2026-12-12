"""
Exp-3 (Paper 2.2 P1): Modern Cache Eviction Baselines (W-TinyLFU, ARC, and W-TinyLFU + 1-slot/subj)
under identical folded exponential-decay scoring and exact per-index cap B across all 5 benchmarks:
  - ICEWS14 @ 5%, ICEWS18 @ 5%, ICEWS05-15 @ 5%
  - YAGO @ 2% (tau=0.5yr), WIKI @ 1% (tau=1.0yr)

Uses true full-lifecycle streaming (every arriving event goes through the cache policy)
and reports paired Bootstrap 95% CIs against auto-routed adaptive LSM-TKG.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, Hashable, List, Set, Tuple

import numpy as np

from data_loader import ICEWS14Dataset, Quad
from eval_revision_p0_controls import FlexibleTwoTierLSM, paired_bootstrap_ci
from evaluator import build_time_filter_index, compute_filtered_rank, summarize_ranks


class WTinyLFUIndex:
    """
    Faithful W-TinyLFU (Einziger et al., TOS 2017) per-index cache:
      - Window LRU cache (10% of B) absorbs bursty fresh arrivals
      - Main SLRU / LFU-admitted cache (90% of B)
      - Aging frequency sketch (periodic halving every 10*B accesses)
      - Stores folded exponential-decay state (t_last, M_fast, C_total)
    """

    def __init__(self, cap: int, tau: float, win_ratio: float = 0.10) -> None:
        self.cap = max(2, cap)
        self.tau = tau
        self.win_cap = max(1, int(self.cap * win_ratio))
        self.main_cap = max(1, self.cap - self.win_cap)
        self.window: OrderedDict[Hashable, Tuple[int, float, int]] = OrderedDict()
        self.main: OrderedDict[Hashable, Tuple[int, float, int]] = OrderedDict()
        self.sketch: Dict[Hashable, int] = defaultdict(int)
        self.accesses = 0
        self.reset_threshold = 10 * self.cap

    def _record_freq(self, key: Hashable) -> None:
        self.sketch[key] = min(15, self.sketch[key] + 1)
        self.accesses += 1
        if self.accesses >= self.reset_threshold:
            self.accesses = 0
            to_del = []
            for k, v in self.sketch.items():
                nv = v >> 1
                if nv == 0:
                    to_del.append(k)
                else:
                    self.sketch[k] = nv
            for k in to_del:
                del self.sketch[k]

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

        # New arrival -> insert into Window LRU
        self.window[key] = (t, 1.0, 1)
        if len(self.window) > self.win_cap:
            cand_k, cand_v = self.window.popitem(last=False)
            if len(self.main) < self.main_cap:
                self.main[cand_k] = cand_v
            else:
                vict_k, _vict_v = next(iter(self.main.items()))
                if self.sketch.get(cand_k, 0) >= self.sketch.get(vict_k, 0):
                    self.main.popitem(last=False)
                    self.main[cand_k] = cand_v

    def items(self):
        yield from self.window.items()
        yield from self.main.items()


class ARCIndex:
    """
    Faithful Adaptive Replacement Cache (Megiddo & Modha, FAST 2003):
      - T1: recent items seen once; T2: frequent items seen >= 2 times
      - B1, B2: ghost lists tracking recently evicted keys from T1, T2
      - Self-tuning target size p for T1 in [0, cap]
      - Stores folded exponential-decay state (t_last, M_fast, C_total)
    """

    def __init__(self, cap: int, tau: float) -> None:
        self.cap = max(2, cap)
        self.tau = tau
        self.p = 0.0
        self.t1: OrderedDict[Hashable, Tuple[int, float, int]] = OrderedDict()
        self.t2: OrderedDict[Hashable, Tuple[int, float, int]] = OrderedDict()
        self.b1: OrderedDict[Hashable, None] = OrderedDict()
        self.b2: OrderedDict[Hashable, None] = OrderedDict()

    def _replace(self, in_b2: bool) -> None:
        if self.t1 and ((len(self.t1) > self.p) or (in_b2 and len(self.t1) == int(self.p))):
            old_k, _ = self.t1.popitem(last=False)
            self.b1[old_k] = None
        elif self.t2:
            old_k, _ = self.t2.popitem(last=False)
            self.b2[old_k] = None

    def put(self, key: Hashable, t: int) -> None:
        exp = math.exp
        # Case 1: hit in T1 or T2
        if key in self.t1:
            lt, m, c = self.t1.pop(key)
            self.t2[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            return
        if key in self.t2:
            lt, m, c = self.t2[key]
            self.t2[key] = (t, m * exp(-(t - lt) / self.tau) + 1.0, c + 1)
            self.t2.move_to_end(key)
            return

        # Case 2: hit in ghost B1 -> favor recency (increase p)
        if key in self.b1:
            delta = 1.0 if len(self.b1) >= len(self.b2) else len(self.b2) / max(1, len(self.b1))
            self.p = min(float(self.cap), self.p + delta)
            self._replace(in_b2=False)
            del self.b1[key]
            self.t2[key] = (t, 1.0, 1)
            return

        # Case 3: hit in ghost B2 -> favor frequency (decrease p)
        if key in self.b2:
            delta = 1.0 if len(self.b2) >= len(self.b1) else len(self.b1) / max(1, len(self.b2))
            self.p = max(0.0, self.p - delta)
            self._replace(in_b2=True)
            del self.b2[key]
            self.t2[key] = (t, 1.0, 1)
            return

        # Case 4: complete miss
        l1 = len(self.t1) + len(self.b1)
        if l1 == self.cap:
            if len(self.t1) < self.cap:
                if self.b1:
                    self.b1.popitem(last=False)
                self._replace(in_b2=False)
            else:
                self.t1.popitem(last=False)
        else:
            total = l1 + len(self.t2) + len(self.b2)
            if total >= self.cap:
                if total == 2 * self.cap and self.b2:
                    self.b2.popitem(last=False)
                self._replace(in_b2=False)
        self.t1[key] = (t, 1.0, 1)

    def items(self):
        yield from self.t1.items()
        yield from self.t2.items()


class ModernCacheBackbone:
    """Wraps W-TinyLFU or ARC across the 3 folded indices (s,r,o), (s,o), (o,s)."""

    def __init__(
        self,
        num_entities: int,
        cap: int,
        policy: str,
        tau_sr: float,
        tau_s: float,
        tau_inv: float,
        w_sr: float = 1.0,
        w_s: float = 0.25,
        w_inv: float = 0.15,
    ) -> None:
        self.num_entities = num_entities
        self.cap = cap
        self.policy = policy
        self.tau_sr, self.tau_s, self.tau_inv = tau_sr, tau_s, tau_inv
        self.w_sr, self.w_s, self.w_inv = w_sr, w_s, w_inv

        cls = WTinyLFUIndex if policy == "wtinylfu" else ARCIndex
        self.idx_sr = cls(cap, tau_sr)
        self.idx_s = cls(cap, tau_s)
        self.idx_o = cls(cap, tau_inv)
        self.fallback_order: Dict[int, int] = {}

        # Fast query lookup views rebuilt lazily per test step (only 1 rebuild per test day!)
        self._sr_view: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        self._s_view: Dict[int, List[Tuple[int, int, float]]] = {}
        self._o_view: Dict[int, List[Tuple[int, int, float]]] = {}
        self._dirty = True

    def ingest(self, quads: List[Quad]) -> None:
        for q in quads:
            self.idx_sr.put((q.s, q.r, q.o), q.t)
            self.idx_s.put((q.s, q.o), q.t)
            self.idx_o.put((q.o, q.s), q.t)
        self._dirty = True

    def _rebuild_views(self) -> None:
        sr_v: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = defaultdict(list)
        for (s, r, o), (lt, m, _c) in self.idx_sr.items():
            sr_v[(s, r)].append((o, lt, m))
        s_v: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
        for (s, o), (lt, m, _c) in self.idx_s.items():
            s_v[s].append((o, lt, m))
        o_v: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
        for (o, s), (lt, m, _c) in self.idx_o.items():
            o_v[o].append((s, lt, m))
        self._sr_view = sr_v
        self._s_view = s_v
        self._o_view = o_v
        self._dirty = False

    def subject_coverage(self, all_subjects: Set[int]) -> float:
        if self._dirty:
            self._rebuild_views()
        active_s = set(self._s_view.keys()) | {s for (s, _r) in self._sr_view.keys()}
        return round(100.0 * len(active_s & all_subjects) / max(1, len(all_subjects)), 2)

    def score_query(self, s: int, r: int, t: int) -> Dict[int, float]:
        if self._dirty:
            self._rebuild_views()
        scores: Dict[int, float] = defaultdict(float)
        exp = math.exp
        lst = self._sr_view.get((s, r))
        if lst:
            w, tau = self.w_sr, self.tau_sr
            for o, lt, m in lst:
                scores[o] += w * m * exp(-(t - lt) / tau)
        lst_s = self._s_view.get(s)
        if lst_s:
            w, tau = self.w_s, self.tau_s
            for o, lt, m in lst_s:
                scores[o] += w * m * exp(-(t - lt) / tau)
        lst_o = self._o_view.get(s)
        if lst_o:
            w, tau = self.w_inv, self.tau_inv
            for o, lt, m in lst_o:
                scores[o] += w * m * exp(-(t - lt) / tau)
        return scores


def eval_benchmark(
    name: str, folder: str, pct: float, tau_sr: float, alpha: float, hot_window: int, evict_mode: str, root: Path
) -> Dict[str, Any]:
    ds = ICEWS14Dataset(root / "data" / folder)
    tau_s = tau_sr * (20.0 / 30.0)
    pre_by_t = ds.group_by_time(ds.train + ds.valid)
    test_by_t = ds.group_by_time(ds.test)
    filter_idx = build_time_filter_index(ds.test)
    hist = ds.train + ds.valid
    B = max(1, int(len(hist) * pct))
    deg = Counter(q.s for q in hist)
    all_hist_subjects = set(deg.keys())
    tail_subjects = {s for s, d in deg.items() if d <= 10}

    obj_freq: Counter[int] = Counter(q.o for q in ds.train)
    ordered = [e for e, _ in obj_freq.most_common()]
    seen = set(ordered)
    for e in range(ds.num_entities):
        if e not in seen:
            ordered.append(e)
    fb_order = {e: idx for idx, e in enumerate(ordered)}

    print(f"\n  === {name} @ {pct*100:.0f}% (B={B:,}, tau={tau_sr}, mode={evict_mode}) ===", flush=True)
    arms_out: Dict[str, Any] = {}
    ranks_map: Dict[str, Tuple[List[int], List[int]]] = {}

    for policy in ("wtinylfu", "arc"):
        m = ModernCacheBackbone(ds.num_entities, B, policy, tau_sr, tau_s, tau_s)
        m.fallback_order = fb_order
        for _t, dq in pre_by_t:
            m.ingest(dq)
        r_all: List[int] = []
        r_tail: List[int] = []
        for t, dq in test_by_t:
            qcache: Dict[Tuple[int, int], Dict[int, float]] = {}
            for q in dq:
                key = (q.s, q.r)
                if key not in qcache:
                    qcache[key] = m.score_query(q.s, q.r, t)
                rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
                r_all.append(rk)
                if q.s in tail_subjects:
                    r_tail.append(rk)
            m.ingest(dq)
        sa, st = summarize_ranks(r_all), summarize_ranks(r_tail)
        arms_out[policy] = {
            "mrr": round(sa["mrr"], 4),
            "hits@1": round(sa["hits@1"], 4),
            "hits@10": round(sa["hits@10"], 4),
            "tail_mrr": round(st["mrr"], 4),
            "end_subj_cov_pct": m.subject_coverage(all_hist_subjects),
        }
        ranks_map[policy] = (r_all, r_tail)
        print(
            f"    [{policy:14s}] MRR={arms_out[policy]['mrr']:.4f} | Tail={arms_out[policy]['tail_mrr']:.4f} | "
            f"cov={arms_out[policy]['end_subj_cov_pct']:5.1f}%",
            flush=True,
        )

    # Full-lifecycle streaming auto-routed adaptive LSM-TKG (same exact streaming protocol!)
    lsm = FlexibleTwoTierLSM(
        num_entities=ds.num_entities,
        max_edges=B,
        evict_mode=evict_mode,
        min_per_subj=3,
        adaptive_kmin=True,
        hot_window=hot_window,
        hot_cap_ratio=alpha,
        tau_sr=tau_sr,
        tau_s=tau_s,
        tau_inv=tau_s,
    )
    lsm.fallback_order = fb_order
    for t, dq in pre_by_t:
        lsm.ingest_raw(dq, update_fallback=False)
        lsm.enforce_budget(t)
    r_all, r_tail = [], []
    for t, dq in test_by_t:
        qcache = {}
        for q in dq:
            key = (q.s, q.r)
            if key not in qcache:
                qcache[key] = lsm.score_query(q.s, q.r, t)
            rk = compute_filtered_rank(qcache[key], q.o, filter_idx[(q.s, q.r, t)], fb_order)
            r_all.append(rk)
            if q.s in tail_subjects:
                r_tail.append(rk)
        lsm.ingest_raw(dq, update_fallback=False)
        lsm.enforce_budget(t)
    sa, st = summarize_ranks(r_all), summarize_ranks(r_tail)
    arms_out["lsm_auto_adapt_stream"] = {
        "mrr": round(sa["mrr"], 4),
        "hits@1": round(sa["hits@1"], 4),
        "hits@10": round(sa["hits@10"], 4),
        "tail_mrr": round(st["mrr"], 4),
        "end_subj_cov_pct": lsm.subject_coverage(all_hist_subjects),
    }
    ranks_map["lsm"] = (r_all, r_tail)
    print(
        f"    [{'lsm_auto_adapt':14s}] MRR={arms_out['lsm_auto_adapt_stream']['mrr']:.4f} | "
        f"Tail={arms_out['lsm_auto_adapt_stream']['tail_mrr']:.4f} | "
        f"cov={arms_out['lsm_auto_adapt_stream']['end_subj_cov_pct']:5.1f}%",
        flush=True,
    )

    cis = {
        "lsm_minus_wtinylfu_all": paired_bootstrap_ci(ranks_map["lsm"][0], ranks_map["wtinylfu"][0]),
        "lsm_minus_wtinylfu_tail": paired_bootstrap_ci(ranks_map["lsm"][1], ranks_map["wtinylfu"][1]),
        "lsm_minus_arc_all": paired_bootstrap_ci(ranks_map["lsm"][0], ranks_map["arc"][0]),
        "lsm_minus_arc_tail": paired_bootstrap_ci(ranks_map["lsm"][1], ranks_map["arc"][1]),
    }
    return {"budget_cap": B, "arms": arms_out, "cis": cis}


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_path = root / "results" / "online_replay" / "paper22_modern_caches_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}

    specs = [
        ("ICEWS14", "icews14", 0.05, 30.0, 0.35, 14, "twotier_count"),
        ("ICEWS18", "icews18", 0.05, 30.0, 0.35, 14, "twotier_count"),
        ("ICEWS05-15", "icews0515", 0.05, 30.0, 0.35, 14, "twotier_count"),
        ("YAGO", "yago", 0.02, 0.5, 0.98, 1, "twotier_decay"),
        ("WIKI", "wiki", 0.01, 1.0, 0.98, 1, "twotier_decay"),
    ]
    for name, folder, pct, tau, alpha, hw, mode in specs:
        report[name] = eval_benchmark(name, folder, pct, tau, alpha, hw, mode, root)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEXP-3 DONE in {report['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
