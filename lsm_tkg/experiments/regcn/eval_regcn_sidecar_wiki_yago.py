"""
Official RE-GCN + LSM-TKG Sidecar Fusion Evaluation for WIKI and YAGO (Single RTX 4090).

Features:
  1. Zero-modification official Lee-zix/RE-GCN inference and `utils.get_total_rank` evaluation.
  2. Strict zero-leakage fusion weight lambda tuning on VALID, then frozen on TEST.
  3. Compares on 100% full bidirectional test set:
       - RE-GCN Only
       - RE-GCN + LSM-Natural (lossless folding: 4.1% edges on WIKI, 10.5% on YAGO)
       - RE-GCN + LSM-Bounded (Two-Tier Decay + Per-Subject Quota with adaptive hot_cap)
       - RE-GCN + SW-Matched (strictly matched unique directed edge count)
  4. Computes 1,000-resample Paired Bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def paired_bootstrap_ci(ranks_a, ranks_b, n_boot=1000, seed=42):
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    rr_diff = (1.0 / a) - (1.0 / b)
    h1_diff = (a <= 1.0).astype(np.float64) - (b <= 1.0).astype(np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = rr_diff[idx].mean(axis=1)
    bh = h1_diff[idx].mean(axis=1)
    return {
        "mrr_diff": round(float(rr_diff.mean()), 4),
        "mrr_ci_lo": round(float(np.percentile(bm, 2.5)), 4),
        "mrr_ci_hi": round(float(np.percentile(bm, 97.5)), 4),
        "h1_diff": round(float(h1_diff.mean()), 4),
        "h1_ci_lo": round(float(np.percentile(bh, 2.5)), 4),
        "h1_ci_hi": round(float(np.percentile(bh, 97.5)), 4),
    }


class BiDirLSMMemory:
    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        tau_sr: float = 1.0,
        tau_s: float = 0.667,
        w_sr: float = 1.0,
        w_s: float = 0.25,
    ):
        self.num_nodes = num_nodes
        self.num_rels = num_rels
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.w_sr = w_sr
        self.w_s = w_s
        self.sr_state = defaultdict(dict)  # (s, r) -> {o: (lt, mass, count)}
        self.s_state = defaultdict(dict)   # s -> {o: (lt, mass, count)}

    def ingest_snap(self, snap_triples, t: int):
        exp = math.exp
        tau_sr, tau_s, n_rel = self.tau_sr, self.tau_s, self.num_rels
        for s, r, o in snap_triples:
            s, r, o = int(s), int(r), int(o)
            for (u, rel, v) in ((s, r, o), (o, r + n_rel, s)):
                d_sr = self.sr_state[(u, rel)]
                prev = d_sr.get(v)
                if prev is None:
                    d_sr[v] = (t, 1.0, 1)
                else:
                    lt, m, c = prev
                    d_sr[v] = (t, m * exp(-(t - lt) / tau_sr) + 1.0, c + 1)

                d_s = self.s_state[u]
                prev_s = d_s.get(v)
                if prev_s is None:
                    d_s[v] = (t, 1.0, 1)
                else:
                    lt, m, c = prev_s
                    d_s[v] = (t, m * exp(-(t - lt) / tau_s) + 1.0, c + 1)

    def count_sr_edges(self) -> int:
        return sum(len(d) for d in self.sr_state.values())

    def prune_twotier(
        self,
        max_edges: int,
        current_t: int,
        min_per_subj: int = 1,
        hot_window: int = 1,
        hot_cap_ratio: float = 0.90,
        evict_mode: str = "decay",  # "decay" (recommended for WIKI/YAGO) or "count"
    ):
        if self.count_sr_edges() <= max_edges:
            return
        exp = math.exp
        hot_cap = int(max_edges * hot_cap_ratio)
        use_count = evict_mode == "count"

        hot_items, cold_by_s = [], defaultdict(list)
        for (s, r), d in self.sr_state.items():
            for o, val in d.items():
                lt, m, c = val
                eff = m * exp(-(current_t - lt) / self.tau_sr)
                if current_t - lt <= hot_window:
                    hot_items.append((eff, lt, s, r, o, val))
                else:
                    cold_by_s[s].append((eff, c, lt, r, o, val))

        if len(hot_items) > hot_cap:
            hot_items.sort(key=lambda x: (-x[0], -x[1]))
            for eff, lt, s, r, o, val in hot_items[hot_cap:]:
                cold_by_s[s].append((eff, val[2], lt, r, o, val))
            hot_items = hot_items[:hot_cap]

        rem_B = max_edges - len(hot_items)
        new_sr = defaultdict(dict)
        for _eff, _lt, s, r, o, val in hot_items:
            new_sr[(s, r)][o] = val

        if rem_B > 0 and cold_by_s:
            keep_q, overflow = set(), []
            for s, lst in cold_by_s.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:min_per_subj]:
                    keep_q.add((s, item[3], item[4]))
                for item in lst[min_per_subj:]:
                    overflow.append((item[0], s, item[3], item[4]))
            if len(keep_q) > rem_B:
                ks = sorted(
                    (
                        (self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / self.tau_sr), s, r, o)
                        for s, r, o in keep_q
                    ),
                    reverse=True,
                )
                keep_q = {(s, r, o) for _, s, r, o in ks[:rem_B]}
            else:
                r_slots = rem_B - len(keep_q)
                if r_slots > 0 and overflow:
                    overflow.sort(key=lambda x: -x[0])
                    for _, s, r, o in overflow[:r_slots]:
                        keep_q.add((s, r, o))
            quota = defaultdict(int)
            for s, _r, _o in keep_q:
                quota[s] += 1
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
        self.sr_state = new_sr

        # Bound aux s_state similarly
        cur_s = sum(len(d) for d in self.s_state.values())
        if cur_s > max_edges:
            hot_p, cold_s = [], defaultdict(list)
            for u, d in self.s_state.items():
                for v, val in d.items():
                    lt, m, c = val
                    eff = m * exp(-(current_t - lt) / self.tau_s)
                    if current_t - lt <= hot_window:
                        hot_p.append((eff, lt, u, v, val))
                    else:
                        cold_s[u].append((eff, c, lt, v, val))
            if len(hot_p) > hot_cap:
                hot_p.sort(key=lambda x: (-x[0], -x[1]))
                for eff, lt, u, v, val in hot_p[hot_cap:]:
                    cold_s[u].append((eff, val[2], lt, v, val))
                hot_p = hot_p[:hot_cap]
            rem_Bs = max_edges - len(hot_p)
            new_s = defaultdict(dict)
            for _eff, _lt, u, v, val in hot_p:
                new_s[u][v] = val
            if rem_Bs > 0 and cold_s:
                keep_s, ov_s = set(), []
                for u, lst in cold_s.items():
                    lst.sort(key=lambda x: -x[0])
                    for item in lst[:min_per_subj]:
                        keep_s.add((u, item[3]))
                    for item in lst[min_per_subj:]:
                        ov_s.append((item[0], u, item[3]))
                if len(keep_s) > rem_Bs:
                    ks = sorted(
                        ((self.s_state[u][v][1] * exp(-(current_t - self.s_state[u][v][0]) / self.tau_s), u, v) for u, v in keep_s),
                        reverse=True,
                    )
                    keep_s = {(u, v) for _, u, v in ks[:rem_Bs]}
                else:
                    r_slots = rem_Bs - len(keep_s)
                    if r_slots > 0 and ov_s:
                        ov_s.sort(key=lambda x: -x[0])
                        for _, u, v in ov_s[:r_slots]:
                            keep_s.add((u, v))
                q_s_map = defaultdict(int)
                for u, _v in keep_s:
                    q_s_map[u] += 1
                for u, qu in q_s_map.items():
                    lst = cold_s.get(u)
                    if not lst:
                        continue
                    if use_count:
                        lst.sort(key=lambda x: (-x[1], -x[2]))
                    else:
                        lst.sort(key=lambda x: (-x[0], -x[2]))
                    for _eff, _c, _lt, v, val in lst[:qu]:
                        new_s[u][v] = val
            self.s_state = new_s

    def score_batch(self, triples_np, t: int, device):
        N = len(triples_np)
        out = torch.zeros((N, self.num_nodes), dtype=torch.float32)
        exp = math.exp
        w_sr, w_s, tau_sr, tau_s = self.w_sr, self.w_s, self.tau_sr, self.tau_s
        cache = {}
        for i, (s, r, _o) in enumerate(triples_np):
            key = (int(s), int(r))
            vec = cache.get(key)
            if vec is None:
                sc = defaultdict(float)
                d_sr = self.sr_state.get(key)
                if d_sr:
                    for o, (lt, m, _c) in d_sr.items():
                        dt = t - lt
                        if dt > 0:
                            sc[o] += w_sr * m * exp(-dt / tau_sr)
                d_s = self.s_state.get(key[0])
                if d_s:
                    for o, (lt, m, _c) in d_s.items():
                        dt = t - lt
                        if dt > 0:
                            sc[o] += w_s * m * exp(-dt / tau_s)
                if sc:
                    tot = sum(sc.values())
                    vec = [(o, v / tot) for o, v in sc.items()]
                else:
                    vec = []
                cache[key] = vec
            for o, p in vec:
                out[i, o] = p
        return out.to(device)


class BiDirOnlineSWMemory:
    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        max_unique_edges: int,
        tau_sr: float = 1.0,
        tau_s: float = 0.667,
        w_sr: float = 1.0,
        w_s: float = 0.25,
    ):
        self.num_nodes = num_nodes
        self.num_rels = num_rels
        self.max_unique_edges = max_unique_edges
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.w_sr = w_sr
        self.w_s = w_s
        self.window = deque()
        self.sr_hist = defaultdict(deque)
        self.s_hist = defaultdict(deque)
        self.sr_edge_counts = defaultdict(int)

    def count_sr_edges(self) -> int:
        return len(self.sr_edge_counts)

    def _evict_one(self):
        _t, s, r, o = self.window.popleft()
        n_rel = self.num_rels
        for (u, rel, v) in ((s, r, o), (o, r + n_rel, s)):
            dq = self.sr_hist.get((u, rel))
            if dq:
                dq.popleft()
                if not dq:
                    del self.sr_hist[(u, rel)]
            sdq = self.s_hist.get(u)
            if sdq:
                sdq.popleft()
                if not sdq:
                    del self.s_hist[u]
            k = (u, rel, v)
            c = self.sr_edge_counts[k] - 1
            if c <= 0:
                del self.sr_edge_counts[k]
            else:
                self.sr_edge_counts[k] = c

    def ingest_snap(self, snap_triples, t: int):
        n_rel = self.num_rels
        for s, r, o in snap_triples:
            s, r, o = int(s), int(r), int(o)
            self.window.append((t, s, r, o))
            for (u, rel, v) in ((s, r, o), (o, r + n_rel, s)):
                self.sr_hist[(u, rel)].append((t, v))
                self.s_hist[u].append((t, v))
                self.sr_edge_counts[(u, rel, v)] += 1
            while len(self.sr_edge_counts) > self.max_unique_edges:
                self._evict_one()

    def score_batch(self, triples_np, t: int, device):
        N = len(triples_np)
        out = torch.zeros((N, self.num_nodes), dtype=torch.float32)
        exp = math.exp
        w_sr, w_s, tau_sr, tau_s = self.w_sr, self.w_s, self.tau_sr, self.tau_s
        cache = {}
        for i, (s, r, _o) in enumerate(triples_np):
            key = (int(s), int(r))
            vec = cache.get(key)
            if vec is None:
                sc = defaultdict(float)
                dq = self.sr_hist.get(key)
                if dq:
                    for tau, o in dq:
                        dt = t - tau
                        if dt > 0:
                            sc[o] += w_sr * exp(-dt / tau_sr)
                sdq = self.s_hist.get(key[0])
                if sdq:
                    for tau, o in sdq:
                        dt = t - tau
                        if dt > 0:
                            sc[o] += w_s * exp(-dt / tau_s)
                if sc:
                    tot = sum(sc.values())
                    vec = [(o, v / tot) for o, v in sc.items()]
                else:
                    vec = []
                cache[key] = vec
            for o, p in vec:
                out[i, o] = p
        return out.to(device)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["WIKI", "YAGO"])
    p.add_argument("--regcn-dir", default="/data/syjdata/RE-GCN")
    p.add_argument("--ckpt", required=True, help="Path to trained official RE-GCN checkpoint")
    p.add_argument("--history-len", type=int, default=2, help="RE-GCN sequence_len (2 for WIKI, 1 for YAGO)")
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--tau-sr", type=float, default=None, help="Defaults to 1.0 for WIKI, 0.5 for YAGO")
    p.add_argument("--hot-window", type=int, default=1)
    p.add_argument("--hot-cap-ratio", type=float, default=0.90)
    p.add_argument("--min-per-subj", type=int, default=3)
    p.add_argument("--evict-mode", default="decay", choices=["decay", "count"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()

    regcn_dir = Path(args.regcn_dir)
    sys.path.insert(0, str(regcn_dir))
    sys.path.insert(0, str(regcn_dir / "src"))
    from rgcn import utils
    from rgcn.utils import build_sub_graph
    from rrgcn import RecurrentRGCN

    tau_sr = args.tau_sr if args.tau_sr is not None else (1.0 if args.dataset == "WIKI" else 0.5)
    tau_s = tau_sr * (20.0 / 30.0)

    # RE-GCN utils.load_data expects cwd = <regcn_dir>/src or relative ../data
    data = utils.load_data(args.dataset)
    num_nodes, num_rels = data.num_nodes, data.num_rels
    train_list = utils.split_by_time(data.train)
    valid_list = utils.split_by_time(data.valid)
    test_list = utils.split_by_time(data.test)
    all_ans_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, False)
    all_ans_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, False)

    device = torch.device(f"cuda:{args.gpu}")
    model = RecurrentRGCN(
        "convtranse", "uvrgcn", num_nodes, num_rels, 0, 0,
        200, "sub", sequence_len=args.history_len, num_bases=100, num_basis=100,
        num_hidden_layers=args.n_layers, dropout=0.2, self_loop=True, skip_connect=False,
        layer_norm=True, input_dropout=0.2, hidden_dropout=0.2, feat_dropout=0.2,
        aggregation="none", weight=0.5, discount=1.0, angle=10, use_static=False,
        entity_prediction=True, relation_prediction=True, use_cuda=True, gpu=args.gpu, analysis=False,
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def collect_gnn_scores(hist_snaps, eval_snaps):
        inp = [s for s in hist_snaps[-args.history_len:]]
        out = []
        with torch.no_grad():
            for snap in eval_snaps:
                glist = [build_sub_graph(num_nodes, num_rels, g, True, args.gpu) for g in inp]
                ti = torch.LongTensor(snap).to(device)
                triples, score, _ = model.predict(glist, num_rels, None, ti, True)
                out.append((triples.cpu(), score.detach().cpu()))
                inp.pop(0)
                inp.append(snap)
        return out

    # 1. Strict zero-leakage lambda tuning on VALID
    print(f"[{args.dataset}] Collecting VALID GNN scores & tuning lambda...", flush=True)
    valid_gnn = collect_gnn_scores(train_list, valid_list)
    mem_val = BiDirLSMMemory(num_nodes, num_rels, tau_sr=tau_sr, tau_s=tau_s)
    for t, sn in enumerate(train_list):
        mem_val.ingest_snap(sn, t)
    val_lsm_probs = []
    t_val_off = len(train_list)
    for idx, (triples_cpu, _g) in enumerate(valid_gnn):
        t_cur = t_val_off + idx
        val_lsm_probs.append(mem_val.score_batch(triples_cpu.numpy(), t_cur, device).cpu())
        mem_val.ingest_snap(valid_list[idx], t_cur)

    best_lam, best_val_mrr = 0.0, -1.0
    val_grid = {}
    for lam in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        rf_all = []
        for idx, (triples_cpu, gnn_sc_cpu) in enumerate(valid_gnn):
            g_sc = gnn_sc_cpu.to(device)
            g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
            p_lsm = val_lsm_probs[idx].to(device)
            fused = (1.0 - lam) * g_prob + lam * p_lsm
            _, _, _, rf = utils.get_total_rank(triples_cpu.to(device), fused, all_ans_valid[idx], eval_bz=1000, rel_predict=0)
            rf_all.append(rf.cpu())
        tr = torch.cat(rf_all).numpy()
        mrr = float(np.mean(1.0 / tr))
        val_grid[str(lam)] = round(mrr, 4)
        print(f"  [VALID lam={lam:.1f}] Filtered MRR={mrr:.4f}", flush=True)
        if mrr > best_val_mrr:
            best_val_mrr = mrr
            best_lam = lam
    print(f"  => Frozen lambda from VALID: {best_lam:.1f} (valid MRR={best_val_mrr:.4f})", flush=True)

    # 2. Full TEST evaluation with frozen lambda
    pretest_snaps = train_list + valid_list
    t_off = len(pretest_snaps)
    test_gnn = collect_gnn_scores(pretest_snaps, test_list)

    def eval_mem(mem, lam, online_cap=None):
        ranks_f = []
        for idx, (triples_cpu, gnn_sc_cpu) in enumerate(test_gnn):
            t_cur = t_off + idx
            g_sc = gnn_sc_cpu.to(device)
            g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
            if mem is None or lam == 0.0:
                fused = g_prob
            else:
                p_lsm = mem.score_batch(triples_cpu.numpy(), t_cur, device)
                fused = (1.0 - lam) * g_prob + lam * p_lsm
            _, _, _, rf = utils.get_total_rank(triples_cpu.to(device), fused, all_ans_test[idx], eval_bz=1000, rel_predict=0)
            ranks_f.append(rf.cpu())
            if mem is not None:
                mem.ingest_snap(test_list[idx], t_cur)
                if online_cap is not None:
                    mem.prune_twotier(
                        online_cap, t_cur,
                        min_per_subj=args.min_per_subj,
                        hot_window=args.hot_window,
                        hot_cap_ratio=args.hot_cap_ratio,
                        evict_mode=args.evict_mode,
                    )
        tr = torch.cat(ranks_f).numpy()
        return {
            "mrr": round(float(np.mean(1.0 / tr)), 4),
            "hits@1": round(float(np.mean(tr <= 1)), 4),
            "hits@3": round(float(np.mean(tr <= 3)), 4),
            "hits@10": round(float(np.mean(tr <= 10)), 4),
            "end_dir_edges": 0 if mem is None else mem.count_sr_edges(),
            "_ranks": tr,
        }

    # Baseline: RE-GCN Only
    r_gnn = eval_mem(None, 0.0)
    ranks_gnn = r_gnn.pop("_ranks")
    print(f"[RE-GCN Only ] MRR={r_gnn['mrr']:.4f} | H@1={r_gnn['hits@1']:.4f} | H@10={r_gnn['hits@10']:.4f}", flush=True)

    # Lossless Natural LSM
    m_nat = BiDirLSMMemory(num_nodes, num_rels, tau_sr=tau_sr, tau_s=tau_s)
    for t, sn in enumerate(pretest_snaps):
        m_nat.ingest_snap(sn, t)
    nat_start = m_nat.count_sr_edges()
    r_nat = eval_mem(m_nat, best_lam, online_cap=None)
    ranks_nat = r_nat.pop("_ranks")
    r_nat["start_dir_edges"] = nat_start
    ci_nat_vs_gnn = paired_bootstrap_ci(ranks_nat, ranks_gnn)
    print(
        f"[+LSM-Natural] MRR={r_nat['mrr']:.4f} | H@1={r_nat['hits@1']:.4f} | H@10={r_nat['hits@10']:.4f} | "
        f"edges={nat_start}->{r_nat['end_dir_edges']} | vs GNN: {ci_nat_vs_gnn['mrr_diff']:+.4f} "
        f"CI=[{ci_nat_vs_gnn['mrr_ci_lo']:+.4f}, {ci_nat_vs_gnn['mrr_ci_hi']:+.4f}]",
        flush=True,
    )

    # Lossy budgets (expressed as % of natural unique directed edges: 50% and 20%)
    budget_results = {}
    for pct in (0.50, 0.20):
        cap = max(1, int(nat_start * pct))
        bkey = f"{int(pct * 100)}pct_unique_{cap}_edges"

        m_lsm = BiDirLSMMemory(num_nodes, num_rels, tau_sr=tau_sr, tau_s=tau_s)
        for t, sn in enumerate(pretest_snaps):
            m_lsm.ingest_snap(sn, t)
        m_lsm.prune_twotier(
            cap, t_off,
            min_per_subj=args.min_per_subj,
            hot_window=args.hot_window,
            hot_cap_ratio=args.hot_cap_ratio,
            evict_mode=args.evict_mode,
        )
        lsm_start = m_lsm.count_sr_edges()
        r_lsm = eval_mem(m_lsm, best_lam, online_cap=cap)
        ranks_lsm = r_lsm.pop("_ranks")
        r_lsm["start_dir_edges"] = lsm_start

        m_sw = BiDirOnlineSWMemory(num_nodes, num_rels, max_unique_edges=cap, tau_sr=tau_sr, tau_s=tau_s)
        for t, sn in enumerate(pretest_snaps):
            m_sw.ingest_snap(sn, t)
        sw_start = m_sw.count_sr_edges()
        r_sw = eval_mem(m_sw, best_lam, online_cap=None)
        ranks_sw = r_sw.pop("_ranks")
        r_sw["start_dir_edges"] = sw_start

        ci_vs_gnn = paired_bootstrap_ci(ranks_lsm, ranks_gnn)
        ci_vs_sw = paired_bootstrap_ci(ranks_lsm, ranks_sw)
        budget_results[bkey] = {
            "lsm_online": r_lsm,
            "sw_matched_unique": r_sw,
            "paired_lsm_minus_gnn": ci_vs_gnn,
            "paired_lsm_minus_sw": ci_vs_sw,
        }
        print(
            f"[{bkey}] +LSM: MRR={r_lsm['mrr']:.4f} (vs GNN {ci_vs_gnn['mrr_diff']:+.4f}) | "
            f"+SW: MRR={r_sw['mrr']:.4f} | LSM-SW={ci_vs_sw['mrr_diff']:+.4f} "
            f"CI=[{ci_vs_sw['mrr_ci_lo']:+.4f}, {ci_vs_sw['mrr_ci_hi']:+.4f}]",
            flush=True,
        )

    out_path = Path(args.out) if args.out else Path(f"regcn_sidecar_{args.dataset.lower()}_report.json")
    report = {
        "dataset": args.dataset,
        "history_len": args.history_len,
        "tau_sr": tau_sr,
        "hot_window": args.hot_window,
        "hot_cap_ratio": args.hot_cap_ratio,
        "min_per_subj": args.min_per_subj,
        "evict_mode": args.evict_mode,
        "valid_lambda_grid": val_grid,
        "frozen_lambda": best_lam,
        "regcn_only": r_gnn,
        "regcn_plus_lsm_natural": r_nat,
        "paired_lsm_natural_minus_gnn": ci_nat_vs_gnn,
        "matched_budgets": budget_results,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
