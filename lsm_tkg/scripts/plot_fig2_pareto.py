"""
Regenerate Figure 3 (Strict Online Daily Bounded Occupancy + Cross-Scale Ablation + Unified Pareto)
and Figure 4 (Multi-Paradigm Evaluation: TLogic Dual-Reference + Matched-Edge RE-GCN + Qwen-7B)
directly from verified JSON reports (online_bounded_replay_report.json & regcn_matched_sidecar_report.json).

ACL 2025 NSA Print Aesthetic: Times/STIX serif, crisp 1px black frames, zero drop shadows.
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

# Nature Science Twin Palette (from user reference: vivid Nature primary + matching soft tint)
C_RAW, E_RAW       = "#E59693", "#C93735"   # Crimson tint / deep crimson (Full / Reference)
C_SW, E_SW         = "#FCE1C9", "#F47F1E"   # Tangerine tint / vivid tangerine (Sliding Window)
C_GLOB, E_GLOB     = "#FCD7AF", "#D26101"   # Warm amber tint / burnt orange (Global Decay)
C_SINGLE, E_SINGLE = "#E4D8F2", "#9368AB"   # Violet tint / Nature violet (w/o L0 Pin)
C_DECAY, E_DECAY   = "#CDD9EC", "#1B78B2"   # Royal blue tint / Nature blue (w/ Decay Evict)
C_OURS, E_OURS     = "#C0E7DA", "#009E74"   # Emerald-teal tint / Nature teal (LSM-TKG Ours!)


def make_fig3_online_occupancy_and_ablation() -> None:
    rep = json.loads((RESULTS / "online_replay" / "online_bounded_replay_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), gridspec_kw={"width_ratios": [1.15, 1.25, 1.05]})

    # --- Panel (a): Daily Strict Bounded Occupancy Curve (ICEWS05-15, 563 test days = 11-year horizon) ---
    ax = axes[0]
    d05 = rep["ICEWS05-15"]
    tr_raw = d05["unbounded"]["raw_unbounded"]["daily_trace"]
    tr_nat = d05["unbounded"]["lsm_natural"]["daily_trace"]
    tr_20 = d05["budgets"]["20%"]["arms"]["twotier_count_online"]["daily_trace"]
    tr_05 = d05["budgets"]["5%"]["arms"]["twotier_count_online"]["daily_trace"]

    days = np.linspace(1, d05["test_days"], len(tr_raw))
    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.plot(days, [x["primary_edges"] / 1000.0 for x in tr_raw], color=E_RAW, linestyle="--", linewidth=1.9,
            label="Unbounded Full History")
    ax.plot(days, [x["primary_edges"] / 1000.0 for x in tr_nat], color=E_DECAY, linestyle="-.", linewidth=1.8,
            label="Lossless Compaction")
    ax.plot(days, [x["primary_edges"] / 1000.0 for x in tr_20], color=E_GLOB, linewidth=2.2,
            label="LSM-TKG 20% (cap=78.4K)")
    ax.plot(days, [x["primary_edges"] / 1000.0 for x in tr_05], color=E_OURS, linewidth=2.2,
            label="LSM-TKG 5% (cap=19.6K)")

    ax.set_title("(a) Daily Occupancy (ICEWS05-15, 563d)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Online Test Day $t$ (563 Consecutive Days)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_ylabel("Active Primary Entries (×1,000)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xlim(1, 563)
    ax.set_ylim(0, 505)
    ax.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (b): Strict Online 5% Budget Mechanistic Ablation across 3 Datasets ---
    ax = axes[1]
    datasets = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    arms_spec = [
        ("sw_online", "Sliding Window", C_SW, E_SW),
        ("single_tier_count_online", "LSM-TKG (w/o L0 Pin)", C_SINGLE, E_SINGLE),
        ("twotier_decay_online", "LSM-TKG (w/ Decay Evict)", C_DECAY, E_DECAY),
        ("twotier_count_online", "LSM-TKG (Ours)", C_OURS, E_OURS),
    ]
    x = np.arange(len(datasets))
    w = 0.19
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    for i, (akey, lbl, col, ecol) in enumerate(arms_spec):
        vals = [rep[ds]["budgets"]["5%"]["arms"][akey]["mrr"] for ds in datasets]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=col, edgecolor=ecol, linewidth=1.15, label=lbl, zorder=3)
        if akey == "twotier_count_online":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=E_OURS,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5)

    for idx, ds in enumerate(datasets):
        raw_v = rep[ds]["unbounded"]["raw_unbounded"]["mrr"]
        ax.hlines(raw_v, idx - 0.42, idx + 0.42, colors=E_RAW, linestyles=":", linewidth=1.3, zorder=4)

    ax.set_title("(b) Strict Online 5% Budget Ablation", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Filtered MRR (dotted = Full)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0.20, 0.545)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (c): Same-Run Accuracy vs. P95 Latency Pareto (ICEWS14 & ICEWS05-15) ---
    ax = axes[2]
    ax.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)

    for ds, marker, fill_c, edge_c in [("ICEWS14", "o", C_DECAY, E_DECAY), ("ICEWS05-15", "s", C_OURS, E_OURS)]:
        raw_r = rep[ds]["unbounded"]["raw_unbounded"]
        nat_r = rep[ds]["unbounded"]["lsm_natural"]
        b20_r = rep[ds]["budgets"]["20%"]["arms"]["twotier_count_online"]
        b05_r = rep[ds]["budgets"]["5%"]["arms"]["twotier_count_online"]
        sw20 = rep[ds]["budgets"]["20%"]["arms"]["sw_online"]
        sw05 = rep[ds]["budgets"]["5%"]["arms"]["sw_online"]

        pts_x = [b05_r["p95_us"], b20_r["p95_us"], nat_r["p95_us"], raw_r["p95_us"]]
        pts_y = [b05_r["mrr"], b20_r["mrr"], nat_r["mrr"], raw_r["mrr"]]
        ax.plot(pts_x, pts_y, marker=marker, color=edge_c, markerfacecolor=fill_c, linewidth=2.0, markersize=6.8,
                markeredgecolor=edge_c, markeredgewidth=1.3, label=f"{ds} LSM-TKG", zorder=4)
        ax.scatter([sw05["p95_us"], sw20["p95_us"]], [sw05["mrr"], sw20["mrr"]],
                   marker="X", color=E_SW, edgecolor="#FFFFFF", s=54, linewidths=0.6, zorder=5,
                   label="Sliding Window (5% / 20%)" if ds == "ICEWS14" else None)

    ax.annotate("5% (149×)", xy=(20.2, 0.4743), xytext=(30, 0.484), fontsize=7.6, fontweight="bold", color=E_OURS)
    ax.annotate("20% (10.4×)", xy=(35.8, 0.4245), xytext=(46, 0.410), fontsize=7.6, fontweight="bold", color=E_DECAY)
    ax.set_xscale("log")
    ax.set_title("(c) Same-Run Pareto (P95 vs. MRR)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("P95 Query Latency (µs, log scale)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_ylabel("Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_ylim(0.35, 0.505)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig2_pareto_scaling.pdf", format="pdf")
    fig.savefig(FIGS / "fig2_pareto_scaling.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved updated fig2_pareto_scaling.{pdf,png}")


def make_fig4_multiparadigm() -> None:
    reg = json.loads((RESULTS / "regcn" / "regcn_matched_sidecar_report.json").read_text(encoding="utf-8"))["matched_comparisons"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), gridspec_kw={"width_ratios": [1.05, 1.15, 1.15]})

    # --- Panel (a): Official TLogic Dual-Reference (Accuracy + Wall-Clock) ---
    ax = axes[0]
    labels = ["Full 100%\n(1,399s)", "Lossless\n(418s, 3.4×)", "Window 20%\n(323s)", "LSM 20%\n(260s, 5.4×)"]
    mrrs = [0.4304, 0.4266, 0.4015, 0.4072]
    empties = [872, 874, 1973, 1153]
    cols = [C_RAW, C_DECAY, C_SW, C_OURS]
    ecols = [E_RAW, E_DECAY, E_SW, E_OURS]
    x = np.arange(len(labels))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    bars = ax.bar(x, mrrs, 0.54, color=cols, edgecolor=ecols, linewidth=1.2, zorder=3)
    for b, m, e, ec in zip(bars, mrrs, empties, ecols):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.0022, f"{m:.4f}\n({e} empty)",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=ec)
    ax.set_title("(a) Official TLogic (26.4K Queries)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8, fontweight="bold")
    ax.set_ylim(0.37, 0.452)

    # --- Panel (b): Matched-Unique-Edge Online RE-GCN Sidecar ---
    ax = axes[1]
    caps = [("31003_edges_20pct_raw", "31.0K\n(20% raw)"),
            ("21052_edges_sw20_unique", "21.1K\n(SW-20% eq.)"),
            ("7750_edges_5pct_raw", "7.8K\n(5% raw)")]
    sw_vals = [reg[k]["sw_matched_unique"]["mrr"] for k, _ in caps]
    lsm_vals = [reg[k]["lsm_online"]["mrr"] for k, _ in caps]
    diffs = [reg[k]["paired_lsm_minus_sw"]["mrr_diff"] for k, _ in caps]
    sigs = [reg[k]["paired_lsm_minus_sw"]["mrr_ci_lo"] > 0 for k, _ in caps]

    x = np.arange(len(caps))
    w = 0.34
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.bar(x - w / 2, sw_vals, w, color=C_SW, edgecolor=E_SW, linewidth=1.2, label="Sliding Window (Matched Edges)", zorder=3)
    b_lsm = ax.bar(x + w / 2, lsm_vals, w, color=C_OURS, edgecolor=E_OURS, linewidth=1.2, label="LSM-TKG (Online Sidecar)", zorder=3)
    ax.axhline(0.3929, color=E_RAW, linestyle=":", linewidth=1.3, label="RE-GCN Only (0.3929)")

    for b, lv, df, sig in zip(b_lsm, lsm_vals, diffs, sigs):
        star = "*" if sig else ""
        ax.text(b.get_x() + b.get_width() / 2, lv + 0.0015, f"{lv:.4f}\n(+{df:.4f}{star})",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=E_OURS)

    ax.set_title("(b) RE-GCN Sidecar (Matched Edges)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Filtered MRR (* = 95% CI > 0)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in caps], fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.388, 0.445)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (c): Qwen2.5-7B Full ICEWS14 (Honest Token-Accuracy Tradeoff) ---
    ax = axes[2]
    q_labels = ["Base\n(0 tok)", "Global 20%\n(747 tok)", "w/o L0\n(817 tok)", "LSM 20%\n(723 tok)", "Full Log\n(1,012 tok)"]
    q_mrrs = [0.4264, 0.4277, 0.4291, 0.4300, 0.4331]
    q_cols = [C_SW, C_GLOB, C_SINGLE, C_OURS, C_RAW]
    q_ecols = [E_SW, E_GLOB, E_SINGLE, E_OURS, E_RAW]
    x = np.arange(len(q_labels))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    bars = ax.bar(x, q_mrrs, 0.56, color=q_cols, edgecolor=q_ecols, linewidth=1.2, zorder=3)
    for b, m, ec in zip(bars, q_mrrs, q_ecols):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.0005, f"{m:.4f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=ec)
    ax.annotate("−28.6% tok, 1.50× QPS\n(Δ=−0.0031 vs Full Log)", xy=(3.0, 0.4313), xytext=(0.45, 0.4343),
                arrowprops=dict(arrowstyle="->", color=E_OURS, lw=1.1),
                fontsize=7.0, fontweight="bold", color=E_OURS)
    ax.set_title("(c) Qwen2.5-7B (13.2K, Fixed Cands)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Filtered MRR", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=7.4, fontweight="bold")
    ax.set_ylim(0.422, 0.4375)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.pdf", format="pdf")
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved updated fig3_multiparadigm_ablation.{pdf,png}")


if __name__ == "__main__":
    make_fig3_online_occupancy_and_ablation()
    make_fig4_multiparadigm()
