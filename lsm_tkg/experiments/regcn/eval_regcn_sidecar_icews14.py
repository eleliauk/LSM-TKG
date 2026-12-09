"""
Matched-Unique-Edge & Strict Online RE-GCN Sidecar Evaluation with Paired Bootstrap 95% CI.
Directly verifies LSM-TKG vs Sliding Window sidecar at EXACTLY matched unique directed edge counts
(both 31,003 and 21,052 edges, plus 5% budget 7,750 edges) on 100% full ICEWS14 bidirectional test (26,444 queries).
"""
import json, math, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/data/syjdata/RE-GCN")
sys.path.insert(0, "/data/syjdata/RE-GCN/src")
from rgcn import utils
from rgcn.utils import build_sub_graph
from rrgcn import RecurrentRGCN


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
    def __init__(self, num_nodes, num_rels, tau_sr=30.0, tau_s=20.0, w_sr=1.0, w_s=0.25):
        self.num_nodes = num_nodes
        self.num_rels = num_rels
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.w_sr = w_sr
        self.w_s = w_s
        self.sr_state = defaultdict(dict)   # (s, r) -> {o: (lt, mass, count)}
        self.s_state = defaultdict(dict)    # s -> {o: (lt, mass, count)}

    def ingest_snap(self, snap_triples, t):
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

    def count_sr_edges(self):
        return sum(len(d) for d in self.sr_state.values())

    def prune_count_hybrid(self, max_edges, current_t, min_per_subj=3, hot_window=14):
        if self.count_sr_edges() <= max_edges:
            return
        exp = math.exp
        hot_cap = int(max_edges * 0.35)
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

        # Phase 1: decay-allocated per-subject quota on cold budget
        keep_q, overflow = set(), []
        for s, lst in cold_by_s.items():
            lst.sort(key=lambda x: -x[0])
            for item in lst[:min_per_subj]:
                keep_q.add((s, item[3], item[4]))
            for item in lst[min_per_subj:]:
                overflow.append((item[0], s, item[3], item[4]))
        if len(keep_q) > rem_B:
            ks = sorted(((self.sr_state[(s, r)][o][1] * exp(-(current_t - self.sr_state[(s, r)][o][0]) / self.tau_sr), s, r, o) for s, r, o in keep_q), reverse=True)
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

        # Phase 2: retain pinned L0 + cold quota by C_total (tie-break t_last)
        new_sr = defaultdict(dict)
        for _eff, _lt, s, r, o, val in hot_items:
            new_sr[(s, r)][o] = val
        for s, q_s in quota.items():
            lst = cold_by_s.get(s)
            if not lst:
                continue
            lst.sort(key=lambda x: (-x[1], -x[2]))
            for _eff, _c, _lt, r, o, val in lst[:q_s]:
                new_sr[(s, r)][o] = val
        self.sr_state = new_sr

        # Aux s_state bounded to max_edges with identical L0 pinning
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
            keep_s, ov_s = set(), []
            for u, lst in cold_s.items():
                lst.sort(key=lambda x: -x[0])
                for item in lst[:min_per_subj]:
                    keep_s.add((u, item[3]))
                for item in lst[min_per_subj:]:
                    ov_s.append((item[0], u, item[3]))
            if len(keep_s) > rem_Bs:
                ks = sorted(((self.s_state[u][v][1] * exp(-(current_t - self.s_state[u][v][0]) / self.tau_s), u, v) for u, v in keep_s), reverse=True)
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
            new_s = defaultdict(dict)
            for _eff, _lt, u, v, val in hot_p:
                new_s[u][v] = val
            for u, qu in q_s_map.items():
                lst = cold_s.get(u)
                if not lst:
                    continue
                lst.sort(key=lambda x: (-x[1], -x[2]))
                for _eff, _c, _lt, v, val in lst[:qu]:
                    new_s[u][v] = val
            self.s_state = new_s

    def score_batch(self, triples_np, t, device):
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
    """Strictly bounded bidirectional online rolling sliding window matching exact unique directed edge cap."""
    def __init__(self, num_nodes, num_rels, max_unique_edges, tau_sr=30.0, tau_s=20.0, w_sr=1.0, w_s=0.25):
        from collections import deque
        self.num_nodes = num_nodes
        self.num_rels = num_rels
        self.max_unique_edges = max_unique_edges
        self.tau_sr = tau_sr
        self.tau_s = tau_s
        self.w_sr = w_sr
        self.w_s = w_s
        self.window = deque()  # (t, s, r, o)
        self.sr_hist = defaultdict(deque)  # (u, rel) -> deque[(t, v)]
        self.s_hist = defaultdict(deque)   # u -> deque[(t, v)]
        self.sr_edge_counts = defaultdict(int)  # (u, rel, v) -> count in window

    def count_sr_edges(self):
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

    def ingest_snap(self, snap_triples, t):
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

    def score_batch(self, triples_np, t, device):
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


def make_sw_matching_unique_edges(snaps, num_nodes, num_rels, target_unique_edges):
    """Strictly bounded online rolling sliding window whose unique directed edges <= target_unique_edges every day."""
    mem = BiDirOnlineSWMemory(num_nodes, num_rels, max_unique_edges=target_unique_edges)
    for t, sn in enumerate(snaps):
        mem.ingest_snap(sn, t)
    return mem


def main():
    t0 = time.perf_counter()
    dataset = "icews14_raw_100pct"
    data = utils.load_data(dataset)
    num_nodes, num_rels = data.num_nodes, data.num_rels
    train_list = utils.split_by_time(data.train)
    valid_list = utils.split_by_time(data.valid)
    test_list = utils.split_by_time(data.test)
    all_ans_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, False)

    device = torch.device("cuda:0")
    model = RecurrentRGCN(
        "convtranse", "uvrgcn", num_nodes, num_rels, 0, 0,
        200, "sub", sequence_len=3, num_bases=100, num_basis=100,
        num_hidden_layers=2, dropout=0.2, self_loop=True, skip_connect=False,
        layer_norm=True, input_dropout=0.2, hidden_dropout=0.2, feat_dropout=0.2,
        aggregation="none", weight=0.5, discount=1.0, angle=10, use_static=False,
        entity_prediction=True, relation_prediction=True, use_cuda=True, gpu=0, analysis=False,
    ).to(device)
    ckpt_path = "../models/icews14_raw_100pct-uvrgcn-convtranse-ly2-dilate1-his3-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0"
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    pretest_snaps = train_list + valid_list
    inp = [s for s in pretest_snaps[-3:]]
    test_gnn = []
    with torch.no_grad():
        for snap in test_list:
            glist = [build_sub_graph(num_nodes, num_rels, g, True, 0) for g in inp]
            ti = torch.LongTensor(snap).to(device)
            test_triples, final_score, _ = model.predict(glist, num_rels, None, ti, True)
            test_gnn.append((test_triples.cpu(), final_score.detach().cpu()))
            inp.pop(0)
            inp.append(snap)

    lam = 0.4  # Frozen from VALID in prior report
    t_off = len(pretest_snaps)

    def eval_mem(mem, online_cap=None):
        ranks_f = []
        for idx, (triples_cpu, gnn_sc_cpu) in enumerate(test_gnn):
            t_cur = t_off + idx
            p_lsm = mem.score_batch(triples_cpu.numpy(), t_cur, device)
            g_sc = gnn_sc_cpu.to(device)
            g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
            fused = (1.0 - lam) * g_prob + lam * p_lsm
            _, _, _, rf = utils.get_total_rank(triples_cpu.to(device), fused, all_ans_test[idx], eval_bz=1000, rel_predict=0)
            ranks_f.append(rf.cpu())
            mem.ingest_snap(test_list[idx], t_cur)
            if online_cap is not None:
                mem.prune_count_hybrid(online_cap, t_cur, min_per_subj=3)
        tr = torch.cat(ranks_f).numpy()
        return {
            "mrr": round(float(np.mean(1.0 / tr)), 4),
            "hits@1": round(float(np.mean(tr <= 1)), 4),
            "hits@3": round(float(np.mean(tr <= 3)), 4),
            "hits@10": round(float(np.mean(tr <= 10)), 4),
            "end_dir_edges": mem.count_sr_edges(),
            "_ranks": tr,
        }

    def make_lsm(cap):
        m = BiDirLSMMemory(num_nodes, num_rels)
        for t, sn in enumerate(pretest_snaps):
            m.ingest_snap(sn, t)
        m.prune_count_hybrid(cap, t_off, min_per_subj=3)
        return m

    results = {}
    ranks_map = {}
    # Strictly matched unique directed edge budgets: 31,003 (20% raw), 21,052 (SW-20% unique), 7,750 (5% raw)
    for cap_label, cap in [("31003_edges_20pct_raw", 31003), ("21052_edges_sw20_unique", 21052), ("7750_edges_5pct_raw", 7750)]:
        m_lsm = make_lsm(cap)
        lsm_start = m_lsm.count_sr_edges()
        r_lsm = eval_mem(m_lsm, online_cap=cap)
        ranks_map[f"lsm_{cap_label}"] = r_lsm.pop("_ranks")
        r_lsm["start_dir_edges"] = lsm_start

        m_sw = make_sw_matching_unique_edges(pretest_snaps, num_nodes, num_rels, cap)
        sw_start = m_sw.count_sr_edges()
        r_sw = eval_mem(m_sw, online_cap=None)
        ranks_map[f"sw_{cap_label}"] = r_sw.pop("_ranks")
        r_sw["start_dir_edges"] = sw_start

        ci = paired_bootstrap_ci(ranks_map[f"lsm_{cap_label}"], ranks_map[f"sw_{cap_label}"])
        results[cap_label] = {"lsm_online": r_lsm, "sw_matched_unique": r_sw, "paired_lsm_minus_sw": ci}
        print(f"[{cap_label}] LSM({lsm_start}->{r_lsm['end_dir_edges']}): MRR={r_lsm['mrr']:.4f} | "
              f"SW({sw_start}->{r_sw['end_dir_edges']}): MRR={r_sw['mrr']:.4f} | "
              f"diff={ci['mrr_diff']:+.4f} CI=[{ci['mrr_ci_lo']:+.4f}, {ci['mrr_ci_hi']:+.4f}]", flush=True)

    out_p = Path("/data/syjdata/RE-GCN/regcn_matched_sidecar_report.json")
    out_p.write_text(json.dumps({"frozen_lambda": lam, "matched_comparisons": results, "wall_sec": round(time.perf_counter() - t0, 2)}, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
