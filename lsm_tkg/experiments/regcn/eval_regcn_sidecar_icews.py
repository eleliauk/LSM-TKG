"""
Memory-Safe Streaming Official RE-GCN + LSM-TKG Sidecar Fusion Evaluation for ICEWS18 & ICEWS05-15.

Streams day-by-day (NEVER caches all days' dense (N, num_nodes) float32 matrices in RAM),
reducing peak CPU RAM from ~20GB to <0.5GB while keeping 100% identical official RE-GCN
inference, `utils.get_total_rank` evaluation, strict valid-only lambda tuning, and
1,000-resample Paired Bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from eval_regcn_sidecar_wiki_yago import BiDirLSMMemory, BiDirOnlineSWMemory, paired_bootstrap_ci


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--regcn-dir", default="/data/syjdata/RE-GCN")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--history-len", type=int, default=3)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--tau-sr", type=float, default=30.0)
    p.add_argument("--tau-s", type=float, default=20.0)
    p.add_argument("--hot-window", type=int, default=14)
    p.add_argument("--hot-cap-ratio", type=float, default=0.35)
    p.add_argument("--min-per-subj", type=int, default=3)
    p.add_argument("--evict-mode", default="count", choices=["count", "decay"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", required=True)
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

    # 1. Streaming zero-leakage lambda tuning on VALID (1 single pass, <0.5GB RAM)
    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    lam_ranks = {lam: [] for lam in lams}
    print(f"[{args.dataset}] Streaming VALID lambda tuning ({len(valid_list)} steps)...", flush=True)

    mem_val = BiDirLSMMemory(num_nodes, num_rels, tau_sr=args.tau_sr, tau_s=args.tau_s)
    for t, sn in enumerate(train_list):
        mem_val.ingest_snap(sn, t)

    inp_val = [s for s in train_list[-args.history_len:]]
    t_val_off = len(train_list)
    with torch.no_grad():
        for idx, snap in enumerate(valid_list):
            t_cur = t_val_off + idx
            glist = [build_sub_graph(num_nodes, num_rels, g, True, args.gpu) for g in inp_val]
            ti = torch.LongTensor(snap).to(device)
            triples, g_sc, _ = model.predict(glist, num_rels, None, ti, True)
            g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
            p_lsm = mem_val.score_batch(triples.cpu().numpy(), t_cur, device)
            for lam in lams:
                fused = g_prob if lam == 0.0 else (1.0 - lam) * g_prob + lam * p_lsm
                _, _, _, rf = utils.get_total_rank(triples, fused, all_ans_valid[idx], eval_bz=1000, rel_predict=0)
                lam_ranks[lam].append(rf.cpu())
            mem_val.ingest_snap(snap, t_cur)
            inp_val.pop(0)
            inp_val.append(snap)

    del mem_val
    torch.cuda.empty_cache()

    best_lam, best_val_mrr = 0.0, -1.0
    val_grid = {}
    for lam in lams:
        tr = torch.cat(lam_ranks[lam]).numpy()
        mrr = float(np.mean(1.0 / tr))
        val_grid[str(lam)] = round(mrr, 4)
        print(f"  [VALID lam={lam:.1f}] Filtered MRR={mrr:.4f}", flush=True)
        if mrr > best_val_mrr:
            best_val_mrr = mrr
            best_lam = lam
    print(f"  => Frozen lambda from VALID: {best_lam:.1f} (valid MRR={best_val_mrr:.4f})", flush=True)

    # 2. Streaming TEST evaluation (1 pass per arm, <0.5GB RAM)
    pretest_snaps = train_list + valid_list
    raw_dir_edges = sum(len(s) for s in pretest_snaps) * 2
    t_off = len(pretest_snaps)
    print(f"[{args.dataset}] Streaming TEST eval ({len(test_list)} steps, raw_dir_edges={raw_dir_edges:,})...", flush=True)

    def eval_mem_streaming(mem, lam, online_cap=None):
        inp = [s for s in pretest_snaps[-args.history_len:]]
        ranks_f = []
        with torch.no_grad():
            for idx, snap in enumerate(test_list):
                t_cur = t_off + idx
                glist = [build_sub_graph(num_nodes, num_rels, g, True, args.gpu) for g in inp]
                ti = torch.LongTensor(snap).to(device)
                triples, g_sc, _ = model.predict(glist, num_rels, None, ti, True)
                g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
                if mem is None or lam == 0.0:
                    fused = g_prob
                else:
                    p_lsm = mem.score_batch(triples.cpu().numpy(), t_cur, device)
                    fused = (1.0 - lam) * g_prob + lam * p_lsm
                _, _, _, rf = utils.get_total_rank(triples, fused, all_ans_test[idx], eval_bz=1000, rel_predict=0)
                ranks_f.append(rf.cpu())
                if mem is not None:
                    mem.ingest_snap(snap, t_cur)
                    if online_cap is not None:
                        mem.prune_twotier(
                            online_cap, t_cur,
                            min_per_subj=args.min_per_subj,
                            hot_window=args.hot_window,
                            hot_cap_ratio=args.hot_cap_ratio,
                            evict_mode=args.evict_mode,
                        )
                inp.pop(0)
                inp.append(snap)
        tr = torch.cat(ranks_f).numpy()
        return {
            "mrr": round(float(np.mean(1.0 / tr)), 4),
            "hits@1": round(float(np.mean(tr <= 1)), 4),
            "hits@3": round(float(np.mean(tr <= 3)), 4),
            "hits@10": round(float(np.mean(tr <= 10)), 4),
            "end_dir_edges": 0 if mem is None else mem.count_sr_edges(),
            "_ranks": tr,
        }

    r_gnn = eval_mem_streaming(None, 0.0)
    ranks_gnn = r_gnn.pop("_ranks")
    print(f"[RE-GCN Only ] MRR={r_gnn['mrr']:.4f} | H@1={r_gnn['hits@1']:.4f} | H@10={r_gnn['hits@10']:.4f}", flush=True)

    m_nat = BiDirLSMMemory(num_nodes, num_rels, tau_sr=args.tau_sr, tau_s=args.tau_s)
    for t, sn in enumerate(pretest_snaps):
        m_nat.ingest_snap(sn, t)
    nat_start = m_nat.count_sr_edges()
    r_nat = eval_mem_streaming(m_nat, best_lam, online_cap=None)
    ranks_nat = r_nat.pop("_ranks")
    r_nat["start_dir_edges"] = nat_start
    ci_nat_vs_gnn = paired_bootstrap_ci(ranks_nat, ranks_gnn)
    print(
        f"[+LSM-Natural] MRR={r_nat['mrr']:.4f} | H@1={r_nat['hits@1']:.4f} | H@10={r_nat['hits@10']:.4f} | "
        f"edges={nat_start:,}->{r_nat['end_dir_edges']:,} | vs GNN: {ci_nat_vs_gnn['mrr_diff']:+.4f} "
        f"CI=[{ci_nat_vs_gnn['mrr_ci_lo']:+.4f}, {ci_nat_vs_gnn['mrr_ci_hi']:+.4f}]",
        flush=True,
    )
    del m_nat

    budget_results = {}
    for pct in (0.20, 0.05):
        cap = max(1, int(raw_dir_edges * pct))
        bkey = f"{int(pct * 100)}pct_raw_{cap}_edges"

        m_lsm = BiDirLSMMemory(num_nodes, num_rels, tau_sr=args.tau_sr, tau_s=args.tau_s)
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
        r_lsm = eval_mem_streaming(m_lsm, best_lam, online_cap=cap)
        ranks_lsm = r_lsm.pop("_ranks")
        r_lsm["start_dir_edges"] = lsm_start
        del m_lsm

        m_sw = BiDirOnlineSWMemory(num_nodes, num_rels, max_unique_edges=cap, tau_sr=args.tau_sr, tau_s=args.tau_s)
        for t, sn in enumerate(pretest_snaps):
            m_sw.ingest_snap(sn, t)
        sw_start = m_sw.count_sr_edges()
        r_sw = eval_mem_streaming(m_sw, best_lam, online_cap=None)
        ranks_sw = r_sw.pop("_ranks")
        r_sw["start_dir_edges"] = sw_start
        del m_sw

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

    out_path = Path(args.out)
    report = {
        "dataset": args.dataset,
        "history_len": args.history_len,
        "raw_dir_edges": raw_dir_edges,
        "tau_sr": args.tau_sr,
        "tau_s": args.tau_s,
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
