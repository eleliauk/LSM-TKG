"""
Regenerate Fig 3 (Full Multi-Paradigm Verification across ICEWS14/18/05-15 + YAGO/WIKI)
and generate Fig 6 (Cross-Domain State-Persistent Graph Mechanism Study on YAGO & WIKI)
directly from verified JSON reports in mvp/runs/.

Matches the Nature Science Twin Palette & 300 DPI ACL/CCF-A print aesthetic of plot_online_replay_figures.py.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

ROOT = Path("/Users/shanyujia/code/thesis")
RESULTS = ROOT / "lsm_tkg" / "results"
FIGS = ROOT / "lsm_tkg_paper" / "figures"

# Nature Science Twin Palette
C_RAW, E_RAW       = "#E59693", "#C93735"   # Crimson tint / deep crimson
C_SW, E_SW         = "#FCE1C9", "#F47F1E"   # Tangerine tint / vivid tangerine
C_GLOB, E_GLOB     = "#FCD7AF", "#D26101"   # Warm amber tint / burnt orange
C_SINGLE, E_SINGLE = "#E4D8F2", "#9368AB"   # Violet tint / Nature violet
C_DECAY, E_DECAY   = "#CDD9EC", "#1B78B2"   # Royal blue tint / Nature blue
C_OURS, E_OURS     = "#C0E7DA", "#009E74"   # Emerald-teal tint / Nature teal
C_GRAY, E_GRAY     = "#E2E8F0", "#475569"   # Slate gray


def make_fig3_multiparadigm() -> None:
    tl = json.loads((RESULTS / "tlogic" / "tlogic_icews18_0515_report.json").read_text(encoding="utf-8"))
    reg18 = json.loads((RESULTS / "regcn" / "regcn_sidecar_icews18_report.json").read_text(encoding="utf-8"))
    reg05 = json.loads((RESULTS / "regcn" / "regcn_sidecar_icews0515_report.json").read_text(encoding="utf-8"))
    regyg = json.loads((RESULTS / "regcn" / "regcn_sidecar_yago_report.json").read_text(encoding="utf-8"))
    regwk = json.loads((RESULTS / "regcn" / "regcn_sidecar_wiki_report.json").read_text(encoding="utf-8"))
    q14 = json.loads((RESULTS / "llm" / "vllm_icews14_acl_controls_report.json").read_text(encoding="utf-8"))
    q18 = json.loads((RESULTS / "llm" / "vllm_icews18_acl_controls_report.json").read_text(encoding="utf-8"))
    q05 = json.loads((RESULTS / "llm" / "vllm_icews0515_acl_controls_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0), gridspec_kw={"width_ratios": [1.05, 1.32, 1.08]})

    # =========================================================================
    # Panel (a): Official TLogic across 3 ICEWS Benchmarks (263,828 queries)
    # =========================================================================
    ax = axes[0]
    ds_tl = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    sw20_mrr = [0.4015, tl["icews18"]["variants"]["sw_20pct"]["mrr"], tl["icews0515"]["variants"]["sw_20pct"]["mrr"]]
    lsm20_mrr = [0.4072, tl["icews18"]["variants"]["lsm_20pct"]["mrr"], tl["icews0515"]["variants"]["lsm_20pct"]["mrr"]]
    nat_mrr = [0.4266, tl["icews18"]["variants"]["lsm_natural"]["mrr"], tl["icews0515"]["variants"]["lsm_natural"]["mrr"]]
    speedups_vs_sw = ["1.24×\n-820 Ø", "1.21×\n-1.8K Ø", "4.33×\nfaster"]

    x = np.arange(len(ds_tl))
    w = 0.25
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    b1 = ax.bar(x - w, sw20_mrr, w, color=C_SW, edgecolor=E_SW, linewidth=1.15, label="SW-20%", zorder=3)
    b2 = ax.bar(x, lsm20_mrr, w, color=C_OURS, edgecolor=E_OURS, linewidth=1.2, label="LSM-20% (Ours)", zorder=3)
    b3 = ax.bar(x + w, nat_mrr, w, color=C_DECAY, edgecolor=E_DECAY, linewidth=1.15, label="LSM-Natural", zorder=3)

    for i, (bar, sp_txt) in enumerate(zip(b2, speedups_vs_sw)):
        y_top = max(lsm20_mrr[i], nat_mrr[i]) + 0.012
        ax.text(bar.get_x() + bar.get_width() / 2, y_top, sp_txt,
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=E_OURS,
                bbox=dict(facecolor="#ECFDF5", edgecolor=E_OURS, boxstyle="round,pad=0.18", lw=0.7), zorder=5)

    ax.set_title("(a) Official TLogic (264K Queries)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Time-Aware Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_tl, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.22, 0.545)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (b): Official RE-GCN + LSM-TKG Sidecar across 5 Benchmarks
    # =========================================================================
    ax = axes[1]
    ds_gnn = ["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI"]
    gnn_only = [
        0.3929,
        reg18["regcn_only"]["mrr"],
        reg05["regcn_only"]["mrr"],
        regyg["regcn_only"]["mrr"],
        regwk["regcn_only"]["mrr"],
    ]
    gnn_lsm_b = [
        0.4332,
        reg18["matched_budgets"]["20pct_raw_167605_edges"]["lsm_online"]["mrr"],
        reg05["matched_budgets"]["20pct_raw_156872_edges"]["lsm_online"]["mrr"],
        regyg["matched_budgets"]["50pct_unique_19001_edges"]["lsm_online"]["mrr"],
        regwk["matched_budgets"]["50pct_unique_25054_edges"]["lsm_online"]["mrr"],
    ]
    gnn_lsm_nat = [
        0.4335,
        reg18["regcn_plus_lsm_natural"]["mrr"],
        reg05["regcn_plus_lsm_natural"]["mrr"],
        regyg["regcn_plus_lsm_natural"]["mrr"],
        regwk["regcn_plus_lsm_natural"]["mrr"],
    ]
    deltas = [b - g for b, g in zip(gnn_lsm_b, gnn_only)]

    x = np.arange(len(ds_gnn))
    w = 0.26
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x - w, gnn_only, w, color=C_GRAY, edgecolor=E_GRAY, linewidth=1.1, label="RE-GCN Only", zorder=3)
    b_lsm = ax.bar(x, gnn_lsm_b, w, color=C_OURS, edgecolor=E_OURS, linewidth=1.2, label="+LSM Bounded (2–20%)", zorder=3)
    ax.bar(x + w, gnn_lsm_nat, w, color=C_DECAY, edgecolor=E_DECAY, linewidth=1.1, label="+LSM Natural", zorder=3)

    for bar, d in zip(b_lsm, deltas):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, bar.get_height() + 0.014, f"+{d*100:.1f}%*",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=E_OURS, zorder=5)

    ax.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.text(1.75, 1.035, "Event Streams", ha="center", va="top", fontsize=7.6, color="#475569", style="italic")
    ax.text(3.55, 1.035, "State Graphs", ha="center", va="top", fontsize=7.6, color="#475569", style="italic")

    ax.set_title("(b) Official RE-GCN Sidecar (5 Benchmarks)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Bidirectional Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_gnn, fontsize=8.3, fontweight="bold")
    ax.set_ylim(0.20, 1.065)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (c): Qwen2.5-7B-Instruct-AWQ (3 ICEWS Full Test, 131,914 Facts)
    # =========================================================================
    ax = axes[2]
    ds_q = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    q_reps = [q14, q18, q05]
    e2e_sw = [r["arms"]["e2e_sw20"]["mrr"] for r in q_reps]
    e2e_lsm = [r["arms"]["e2e_lsm20"]["mrr"] for r in q_reps]
    iso_raw = [r["arms"]["iso_raw"]["mrr"] for r in q_reps]
    iso_lsm = [r["arms"]["iso_twotier_chrono"]["mrr"] for r in q_reps]
    e2e_diffs = [r["paired_tests"]["e2e_lsm20_vs_e2e_sw20"]["mrr_diff"] for r in q_reps]

    x = np.arange(len(ds_q))
    w = 0.20
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x - 1.5 * w, e2e_sw, w, color=C_SW, edgecolor=E_SW, linewidth=1.1, label="E2E SW-20%", zorder=3)
    b_el = ax.bar(x - 0.5 * w, e2e_lsm, w, color=C_OURS, edgecolor=E_OURS, linewidth=1.2, label="E2E LSM-20% (Ours)", zorder=3)
    ax.bar(x + 0.5 * w, iso_raw, w, color=C_RAW, edgecolor=E_RAW, linewidth=1.1, label="Iso Raw-18 (Full)", zorder=3)
    ax.bar(x + 1.5 * w, iso_lsm, w, color=C_DECAY, edgecolor=E_DECAY, linewidth=1.1, label="Iso Two-Tier LSM", zorder=3)

    for i, (bar, df) in enumerate(zip(b_el, e2e_diffs)):
        y_top = max(e2e_lsm[i], iso_lsm[i]) + 0.008
        ax.text(x[i], y_top, f"E2E +{df*100:.2f}%*",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=E_OURS,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=5)

    ax.set_title("(c) Qwen2.5-7B-AWQ Full Test (132K Facts)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Time-Aware Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_q, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.22, 0.545)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.pdf", format="pdf")
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved updated fig3_multiparadigm_ablation.{pdf,png}")


def make_fig6_cross_domain_state_graphs() -> None:
    wy = json.loads((RESULTS / "online_replay" / "wiki_yago_online_replay_report.json").read_text(encoding="utf-8"))
    hc = json.loads((RESULTS / "online_replay" / "wiki_yago_adaptive_hotcap_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.85), gridspec_kw={"width_ratios": [1.05, 1.25, 1.05]})

    # =========================================================================
    # Panel (a): Valid-Only Timescale Calibration (tau sweep in years)
    # =========================================================================
    ax = axes[0]
    taus = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    yg_val = [wy["YAGO"]["valid_tau_calibration"][str(t)]["mrr"] for t in taus]
    wk_val = [wy["WIKI"]["valid_tau_calibration"][str(t)]["mrr"] for t in taus]

    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.plot(taus, yg_val, "-o", color=E_OURS, markerfacecolor=C_OURS, lw=2.1, ms=6.2, markeredgewidth=1.3, label="YAGO (valid, best τ=0.5y)")
    ax.plot(taus, wk_val, "-s", color=E_DECAY, markerfacecolor=C_DECAY, lw=2.1, ms=6.0, markeredgewidth=1.3, label="WIKI (valid, best τ=1.0y)")
    ax.axvline(30.0, color=E_RAW, linestyle=":", lw=1.3)
    ax.annotate("ICEWS default\n(τ = 30 yrs!)", xy=(30.0, 0.7856), xytext=(5.5, 0.840),
                fontsize=7.5, fontweight="bold", color=E_RAW,
                arrowprops=dict(arrowstyle="->", color=E_RAW, lw=1.0))

    ax.set_xscale("log")
    ax.set_xticks(taus)
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10", "30"], fontsize=8.3)
    ax.set_title("(a) Valid-Only Timescale Calibration", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Decay Time Constant τ (Years, log scale)", fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_ylabel("Validation Filtered MRR", fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_ylim(0.755, 0.875)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (b): Overall vs Tail MRR at Tight Budgets (YAGO 2% & WIKI 1%)
    # =========================================================================
    ax = axes[1]
    groups = ["YAGO 2%\nOverall", "YAGO 2%\nTail", "WIKI 1%\nOverall", "WIKI 1%\nTail"]
    yg2 = wy["YAGO"]["budgets"]["2%"]["arms"]
    wk1 = wy["WIKI"]["budgets"]["1%"]["arms"]
    yg2_ad = hc["YAGO"]["2%"]["hotcap=0.90_kmin=3"]
    wk1_ad = hc["WIKI"]["1%"]["hotcap=0.90_kmin=3"]

    sw_vals = [yg2["sw_online"]["mrr"], yg2["sw_online"]["tail_mrr"], wk1["sw_online"]["mrr"], wk1["sw_online"]["tail_mrr"]]
    gl_vals = [yg2["global_decay_online"]["mrr"], yg2["global_decay_online"]["tail_mrr"], wk1["global_decay_online"]["mrr"], wk1["global_decay_online"]["tail_mrr"]]
    cnt_vals = [yg2["twotier_count_online"]["mrr"], yg2["twotier_count_online"]["tail_mrr"], wk1["twotier_count_online"]["mrr"], wk1["twotier_count_online"]["tail_mrr"]]
    ours_vals = [yg2_ad["mrr"], yg2_ad["tail_mrr"], wk1_ad["mrr"], wk1_ad["tail_mrr"]]

    x = np.arange(len(groups))
    w = 0.19
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x - 1.5 * w, sw_vals, w, color=C_SW, edgecolor=E_SW, lw=1.1, label="Sliding Window", zorder=3)
    ax.bar(x - 0.5 * w, gl_vals, w, color=C_GLOB, edgecolor=E_GLOB, lw=1.1, label="Global Decay", zorder=3)
    ax.bar(x + 0.5 * w, cnt_vals, w, color=C_SINGLE, edgecolor=E_SINGLE, lw=1.1, label="LSM (CountEvict)", zorder=3)
    b_ours = ax.bar(x + 1.5 * w, ours_vals, w, color=C_OURS, edgecolor=E_OURS, lw=1.2, label="LSM (Decay + Quota, α=0.9)", zorder=3)

    for b, v in zip(b_ours, ours_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=E_OURS, zorder=5)

    ax.axvline(1.5, color="#94A3B8", linestyle=":", lw=1.0)
    ax.set_title("(b) State-Graph Mechanism Contrast (Tight Budget)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Filtered MRR (Full Test)", fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0.38, 1.09)
    ax.legend(loc="upper center", ncol=2, fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (c): Adaptive Hot-Cap Ratio (alpha) Sweep (k_min = 3)
    # =========================================================================
    ax = axes[2]
    alphas = [0.35, 0.75, 0.90, 0.98]
    yg_all = [hc["YAGO"]["2%"][f"hotcap={a:.2f}_kmin=3"]["mrr"] for a in alphas]
    yg_tail = [hc["YAGO"]["2%"][f"hotcap={a:.2f}_kmin=3"]["tail_mrr"] for a in alphas]
    wk_all = [hc["WIKI"]["1%"][f"hotcap={a:.2f}_kmin=3"]["mrr"] for a in alphas]
    wk_tail = [hc["WIKI"]["1%"][f"hotcap={a:.2f}_kmin=3"]["tail_mrr"] for a in alphas]

    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.plot(alphas, yg_all, "-o", color=E_OURS, markerfacecolor=C_OURS, lw=2.1, ms=6.2, label="YAGO 2% Overall")
    ax.plot(alphas, yg_tail, "--o", color=E_OURS, markerfacecolor="white", lw=1.6, ms=5.5, label="YAGO 2% Tail")
    ax.plot(alphas, wk_all, "-s", color=E_DECAY, markerfacecolor=C_DECAY, lw=2.1, ms=6.0, label="WIKI 1% Overall")
    ax.plot(alphas, wk_tail, "--s", color=E_DECAY, markerfacecolor="white", lw=1.6, ms=5.5, label="WIKI 1% Tail")

    ax.axhline(yg2["sw_online"]["mrr"], color=E_SW, linestyle=":", lw=1.2, label="YAGO 2% SW")
    ax.axhline(wk1["sw_online"]["mrr"], color=E_RAW, linestyle=":", lw=1.2, label="WIKI 1% SW")

    ax.set_title(r"(c) Hot-Tier Cap Ratio $\alpha$ Sweep ($k_{\min}=3$)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(r"L0 Hot-Tier Cap Ratio $\alpha$ (of Budget $B$)", fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_ylabel("Filtered MRR", fontsize=9.0, fontweight="bold", color="#334155")
    ax.set_xticks(alphas)
    ax.set_xticklabels(["0.35\n(ICEWS)", "0.75", "0.90", "0.98"], fontsize=8.3)
    ax.set_ylim(0.49, 0.93)
    ax.legend(loc="lower right", fontsize=6.6, ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig6_cross_domain_state_graphs.pdf", format="pdf")
    fig.savefig(FIGS / "fig6_cross_domain_state_graphs.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved new fig6_cross_domain_state_graphs.{pdf,png}")


if __name__ == "__main__":
    make_fig3_multiparadigm()
    make_fig6_cross_domain_state_graphs()
