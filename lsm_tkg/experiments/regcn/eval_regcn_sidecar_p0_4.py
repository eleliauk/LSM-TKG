"""
P0-4 Revision Experiment on RTX 4090:
  Re-evaluates the 5 already-trained official Lee-zix/RE-GCN checkpoints (zero retraining)
  with frozen validation lambdas to report:
    1. Missing 95% Paired Bootstrap CIs for ICEWS14 (Table 5 consistency).
    2. Long-Tail Subject MRR (pre-test out-degree <= 10) for RE-GCN Only, +LSM, and +SW
       with exact 1,000-resample Paired Bootstrap 95% CIs.
    3. Sidecar query latency (ms/step) and tight-budget separation (5% ICEWS, 2% YAGO, 1% WIKI).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch

from eval_regcn_sidecar_wiki_yago import BiDirLSMMemory, BiDirOnlineSWMemory, paired_bootstrap_ci


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--regcn-dir", default="/data/syjdata/RE-GCN")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="/data/syjdata/lsm_tkg/runs/regcn_p0_4_tail_and_ci_report.json")
    return p.parse_args()


BENCHMARKS = [
    {
        "name": "ICEWS14",
        "dataset": "icews14_raw_100pct",
        "ckpt": "icews14_raw_100pct-uvrgcn-convtranse-ly2-dilate1-his3-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0",
        "history_len": 3,
        "lam": 0.4,
        "tau_sr": 30.0,
        "tau_s": 20.0,
        "hot_window": 14,
        "hot_cap_ratio": 0.35,
        "evict_mode": "count",
        "budgets_pct": [0.20, 0.05],
    },
    {
        "name": "ICEWS18",
        "dataset": "icews18_raw_100pct",
        "ckpt": "icews18_raw_100pct-uvrgcn-convtranse-ly2-dilate1-his3-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0",
        "history_len": 3,
        "lam": 0.3,
        "tau_sr": 30.0,
        "tau_s": 20.0,
        "hot_window": 14,
        "hot_cap_ratio": 0.35,
        "evict_mode": "count",
        "budgets_pct": [0.20, 0.05],
    },
    {
        "name": "ICEWS05-15",
        "dataset": "icews0515_raw_100pct",
        "ckpt": "icews0515_raw_100pct-uvrgcn-convtranse-ly2-dilate1-his3-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0",
        "history_len": 3,
        "lam": 0.3,
        "tau_sr": 30.0,
        "tau_s": 20.0,
        "hot_window": 14,
        "hot_cap_ratio": 0.35,
        "evict_mode": "count",
        "budgets_pct": [0.20, 0.05],
    },
    {
        "name": "YAGO",
        "dataset": "YAGO",
        "ckpt": "YAGO-uvrgcn-convtranse-ly2-dilate1-his1-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0",
        "history_len": 1,
        "lam": 0.5,
        "tau_sr": 0.5,
        "tau_s": 0.5 * (20.0 / 30.0),
        "hot_window": 1,
        "hot_cap_ratio": 0.98,
        "evict_mode": "decay",
        "budgets_pct": [0.052, 0.02],
    },
    {
        "name": "WIKI",
        "dataset": "WIKI",
        "ckpt": "WIKI-uvrgcn-convtranse-ly2-dilate1-his2-weight:0.5-discount:1.0-angle:10-dp0.2|0.2|0.2|0.2-gpu0",
        "history_len": 2,
        "lam": 0.5,
        "tau_sr": 1.0,
        "tau_s": 1.0 * (20.0 / 30.0),
        "hot_window": 1,
        "hot_cap_ratio": 0.98,
        "evict_mode": "decay",
        "budgets_pct": [0.021, 0.01],
    },
]


def eval_benchmark(cfg: dict, regcn_dir: Path, gpu: int) -> dict:
    from rgcn import utils
    from rgcn.utils import build_sub_graph
    from rrgcn import RecurrentRGCN

    t0 = time.perf_counter()
    print(f"\n{'='*72}\n[P0-4] {cfg['name']} (dataset={cfg['dataset']}, lam={cfg['lam']})\n{'='*72}", flush=True)
    data = utils.load_data(cfg["dataset"])
    num_nodes, num_rels = data.num_nodes, data.num_rels
    train_list = utils.split_by_time(data.train)
    valid_list = utils.split_by_time(data.valid)
    test_list = utils.split_by_time(data.test)
    all_ans_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, False)

    pretest_snaps = train_list + valid_list
    raw_dir_edges = sum(len(s) for s in pretest_snaps) * 2
    t_off = len(pretest_snaps)

    # Pre-test subject degree (counting directed queries: forward s and inverse o)
    deg = Counter()
    for sn in pretest_snaps:
        for row in sn:
            deg[int(row[0])] += 1
            deg[int(row[2])] += 1
    tail_nodes: Set[int] = {n for n, d in deg.items() if d <= 20}  # <=10 undirected = <=20 directed

    device = torch.device(f"cuda:{gpu}")
    model = RecurrentRGCN(
        "convtranse", "uvrgcn", num_nodes, num_rels, 0, 0,
        200, "sub", sequence_len=cfg["history_len"], num_bases=100, num_basis=100,
        num_hidden_layers=2, dropout=0.2, self_loop=True, skip_connect=False,
        layer_norm=True, input_dropout=0.2, hidden_dropout=0.2, feat_dropout=0.2,
        aggregation="none", weight=0.5, discount=1.0, angle=10, use_static=False,
        entity_prediction=True, relation_prediction=True, use_cuda=True, gpu=gpu, analysis=False,
    ).to(device)
    ckpt_path = regcn_dir / "models" / cfg["ckpt"]
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def eval_mem(mem, lam: float, online_cap: int | None = None):
        inp = [s for s in pretest_snaps[-cfg["history_len"]:]]
        ranks_all: List[torch.Tensor] = []
        tail_mask_list: List[np.ndarray] = []
        sidecar_ms = 0.0
        with torch.no_grad():
            for idx, snap in enumerate(test_list):
                t_cur = t_off + idx
                glist = [build_sub_graph(num_nodes, num_rels, g, True, gpu) for g in inp]
                ti = torch.LongTensor(snap).to(device)
                triples, g_sc, _ = model.predict(glist, num_rels, None, ti, True)
                g_prob = torch.softmax(g_sc, dim=-1) if abs(float(g_sc[0].sum()) - 1.0) > 0.05 else g_sc
                triples_np = triples.cpu().numpy()
                tail_mask_list.append(np.array([int(s) in tail_nodes for s in triples_np[:, 0]], dtype=bool))
                if mem is None or lam == 0.0:
                    fused = g_prob
                else:
                    ts0 = time.perf_counter()
                    p_lsm = mem.score_batch(triples_np, t_cur, device)
                    sidecar_ms += (time.perf_counter() - ts0) * 1000.0
                    fused = (1.0 - lam) * g_prob + lam * p_lsm
                _, _, _, rf = utils.get_total_rank(triples, fused, all_ans_test[idx], eval_bz=1000, rel_predict=0)
                ranks_all.append(rf.cpu())
                if mem is not None:
                    mem.ingest_snap(snap, t_cur)
                    if online_cap is not None:
                        mem.prune_twotier(
                            online_cap, t_cur,
                            min_per_subj=3,
                            hot_window=cfg["hot_window"],
                            hot_cap_ratio=cfg["hot_cap_ratio"],
                            evict_mode=cfg["evict_mode"],
                        )
                inp.pop(0)
                inp.append(snap)
        tr = torch.cat(ranks_all).numpy()
        tmask = np.concatenate(tail_mask_list)
        tr_tail = tr[tmask]
        return {
            "mrr": round(float(np.mean(1.0 / tr)), 4),
            "hits@1": round(float(np.mean(tr <= 1)), 4),
            "hits@10": round(float(np.mean(tr <= 10)), 4),
            "tail_count": int(tmask.sum()),
            "tail_mrr": round(float(np.mean(1.0 / tr_tail)), 4) if len(tr_tail) else 0.0,
            "sidecar_total_ms": round(sidecar_ms, 1),
            "end_dir_edges": 0 if mem is None else mem.count_sr_edges(),
            "_ranks": tr,
            "_tail_ranks": tr_tail,
        }

    r_gnn = eval_mem(None, 0.0)
    ranks_gnn = r_gnn.pop("_ranks")
    tail_gnn = r_gnn.pop("_tail_ranks")
    print(f"  [RE-GCN Only] MRR={r_gnn['mrr']:.4f} | Tail={r_gnn['tail_mrr']:.4f} (n_tail={r_gnn['tail_count']:,})", flush=True)

    budgets_out = {}
    for pct in cfg["budgets_pct"]:
        cap = max(1, int(raw_dir_edges * pct))
        bkey = f"{pct*100:.1f}pct_{cap}"

        m_lsm = BiDirLSMMemory(num_nodes, num_rels, tau_sr=cfg["tau_sr"], tau_s=cfg["tau_s"])
        for t, sn in enumerate(pretest_snaps):
            m_lsm.ingest_snap(sn, t)
        m_lsm.prune_twotier(
            cap, t_off,
            min_per_subj=3,
            hot_window=cfg["hot_window"],
            hot_cap_ratio=cfg["hot_cap_ratio"],
            evict_mode=cfg["evict_mode"],
        )
        r_lsm = eval_mem(m_lsm, cfg["lam"], online_cap=cap)
        ranks_lsm = r_lsm.pop("_ranks")
        tail_lsm = r_lsm.pop("_tail_ranks")
        del m_lsm

        m_sw = BiDirOnlineSWMemory(num_nodes, num_rels, max_unique_edges=cap, tau_sr=cfg["tau_sr"], tau_s=cfg["tau_s"])
        for t, sn in enumerate(pretest_snaps):
            m_sw.ingest_snap(sn, t)
        r_sw = eval_mem(m_sw, cfg["lam"], online_cap=None)
        ranks_sw = r_sw.pop("_ranks")
        tail_sw = r_sw.pop("_tail_ranks")
        del m_sw

        ci_lsm_gnn = paired_bootstrap_ci(ranks_lsm, ranks_gnn)
        ci_lsm_sw = paired_bootstrap_ci(ranks_lsm, ranks_sw)
        ci_tail_lsm_gnn = paired_bootstrap_ci(tail_lsm, tail_gnn)
        ci_tail_lsm_sw = paired_bootstrap_ci(tail_lsm, tail_sw)
        budgets_out[bkey] = {
            "lsm": r_lsm,
            "sw": r_sw,
            "ci_all_lsm_minus_gnn": ci_lsm_gnn,
            "ci_all_lsm_minus_sw": ci_lsm_sw,
            "ci_tail_lsm_minus_gnn": ci_tail_lsm_gnn,
            "ci_tail_lsm_minus_sw": ci_tail_lsm_sw,
        }
        print(
            f"  [{bkey:14s}] +LSM All={r_lsm['mrr']:.4f} Tail={r_lsm['tail_mrr']:.4f} ({r_lsm['sidecar_total_ms']}ms) | "
            f"+SW All={r_sw['mrr']:.4f} Tail={r_sw['tail_mrr']:.4f} ({r_sw['sidecar_total_ms']}ms) | "
            f"Tail(LSM-SW)={ci_tail_lsm_sw['mrr_diff']:+.4f} [{ci_tail_lsm_sw['mrr_ci_lo']:+.4f}, {ci_tail_lsm_sw['mrr_ci_hi']:+.4f}]",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {
        "name": cfg["name"],
        "frozen_lambda": cfg["lam"],
        "raw_dir_edges": raw_dir_edges,
        "regcn_only": r_gnn,
        "budgets": budgets_out,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


def main():
    args = parse_args()
    regcn_dir = Path(args.regcn_dir)
    sys.path.insert(0, str(regcn_dir))
    sys.path.insert(0, str(regcn_dir / "src"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {}
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    for cfg in BENCHMARKS:
        if cfg["name"] in report:
            print(f"Skipping {cfg['name']} (already in checkpoint)", flush=True)
            continue
        report[cfg["name"]] = eval_benchmark(cfg, regcn_dir, args.gpu)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  -> Checkpoint saved to {out_path}", flush=True)
    print("\nALL P0-4 RE-GCN BENCHMARKS DONE!", flush=True)


if __name__ == "__main__":
    main()
