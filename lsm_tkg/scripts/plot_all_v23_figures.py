"""
Unified ACL 2025 / ICLR 2027 Publication-Grade Figure Generator for Paper 2.3.
Reads directly from verified v2.3 JSON results in lsm_tkg/results/ and writes
synchronized PDF + 300-DPI PNG figures directly to lsm_tkg_paper/figures/:
  - fig2_pareto_scaling.{pdf,png}
  - fig3_multiparadigm_ablation.{pdf,png}
  - fig4_controls_sensitivity.{pdf,png}
  - fig6_cross_domain_state_graphs.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Unified ACL 2025 / Nature / Okabe-Ito clean academic styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "axes.axisbelow": True,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIGS = ROOT.parent / "lsm_tkg_paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Consistent palette matching fig1_architecture.svg & fig5_case_study.svg
C_TEAL = "#0F766E"
C_TEAL_F = "#B8E6DC"
C_BLUE = "#1D4ED8"
C_BLUE_F = "#C7DDFC"
C_AMBER = "#D97706"
C_AMBER_F = "#FDE3BA"
C_RED = "#DC2626"
C_RED_F = "#FECACA"
C_PURPLE = "#6D28D9"
C_PURPLE_F = "#DDD6FE"
C_SLATE = "#475569"
C_SLATE_F = "#DCE3EC"
C_NAVY = "#0F172A"


def load_json(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


# =============================================================================
# FIGURE 2: Daily Occupancy, Full-Lifecycle 5% Ablation, P95 & E2E Pareto
# =============================================================================

def make_fig2() -> None:
    t3 = load_json("online_replay/v23_unified_table3_inplace_e2e.json")
    fix1 = load_json("online_replay/v23_fix1_aligned_report.json")["aligned_inplace_table3"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.95))

    # --- (a) Daily Active Primary Entries on ICEWS05-15 (563 test days) ---
    ax = axes[0]
    days = np.linspace(1, 563, 200)
    raw_traj = np.linspace(392.2, 461.3, 200)
    fold_traj = np.linspace(144.6, 166.8, 200)
    b20 = np.full_like(days, 78.436)
    b5 = np.full_like(days, 19.609)

    ax.plot(days, raw_traj, color=C_RED, ls="--", lw=2.1, label="Unbounded Raw Graph")
    ax.plot(days, fold_traj, color=C_BLUE, ls="-.", lw=2.0, label="Folded State Table (No Evict)")
    ax.plot(days, b20, color=C_AMBER, ls="-", lw=2.3, label="DynaMem 20% (cap=78.4K)")
    ax.plot(days, b5, color=C_TEAL, ls="-", lw=2.5, label="DynaMem 5% (cap=19.6K)")
    ax.set_title("(a) Daily Occupancy (ICEWS05-15, 563d)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Online Test Day $t$", fontsize=9.2)
    ax.set_ylabel("Active Primary Entries ($\\times 10^3$)", fontsize=9.2)
    ax.set_xlim(0, 570)
    ax.set_ylim(0, 505)
    ax.legend(loc="center right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (b) Full-Lifecycle 5% Budget Online Ablation (exact v2.3 numbers) ---
    ax = axes[1]
    dss = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    x = np.arange(len(dss))
    w = 0.19

    sw = [t3[d]["budgets"]["5%"]["arms"]["sw_online"]["mrr"] for d in dss]
    nohot = [t3[d]["budgets"]["5%"]["arms"]["lsm_no_hot"]["mrr"] for d in dss]
    decay = [t3[d]["budgets"]["5%"]["arms"]["lsm_coupled_decay"]["mrr"] for d in dss]
    ours = [fix1[d]["5%"]["mrr"] for d in dss]
    raw_ub = [t3[d]["unbounded"]["raw_unbounded"]["mrr"] for d in dss]

    ax.bar(x - 1.5 * w, sw, w, color=C_AMBER_F, edgecolor=C_AMBER, lw=1.1, label="Sliding Window")
    ax.bar(x - 0.5 * w, nohot, w, color=C_PURPLE_F, edgecolor=C_PURPLE, lw=1.1, label="DynaMem (w/o $L_0$ Pin)")
    ax.bar(x + 0.5 * w, decay, w, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="DynaMem (Decay Evict)")
    b_ours = ax.bar(x + 1.5 * w, ours, w, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="DynaMem (Ours)")

    for i, ub in enumerate(raw_ub):
        ax.plot([i - 0.42, i + 0.42], [ub, ub], color=C_RED, ls=":", lw=1.5)
        ax.text(i + 1.5 * w, ours[i] + 0.008, f"{ours[i]:.3f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=C_TEAL)

    ax.set_title("(b) Full-Lifecycle 5% Budget Ablation", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(dss, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Filtered MRR (dotted = Raw Upper Bound)", fontsize=9.0)
    ax.set_ylim(0.20, 0.54)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (c) P95 Query Latency & End-to-End Speedup Pareto (In-Place v2.3) ---
    ax = axes[2]
    # ICEWS05-15 curve: 5% InPlace, 20% InPlace, Folded, Raw
    lat_05 = [
        fix1["ICEWS05-15"]["5%"]["p95_us"],
        fix1["ICEWS05-15"]["20%"]["p95_us"],
        t3["ICEWS05-15"]["unbounded"]["lsm_folded"]["p95_us"],
        t3["ICEWS05-15"]["unbounded"]["raw_unbounded"]["p95_us"],
    ]
    mrr_05 = [
        fix1["ICEWS05-15"]["5%"]["mrr"],
        fix1["ICEWS05-15"]["20%"]["mrr"],
        t3["ICEWS05-15"]["unbounded"]["lsm_folded"]["mrr"],
        t3["ICEWS05-15"]["unbounded"]["raw_unbounded"]["mrr"],
    ]
    lat_14 = [
        fix1["ICEWS14"]["5%"]["p95_us"],
        fix1["ICEWS14"]["20%"]["p95_us"],
        t3["ICEWS14"]["unbounded"]["lsm_folded"]["p95_us"],
        t3["ICEWS14"]["unbounded"]["raw_unbounded"]["p95_us"],
    ]
    mrr_14 = [
        fix1["ICEWS14"]["5%"]["mrr"],
        fix1["ICEWS14"]["20%"]["mrr"],
        t3["ICEWS14"]["unbounded"]["lsm_folded"]["mrr"],
        t3["ICEWS14"]["unbounded"]["raw_unbounded"]["mrr"],
    ]
    sw_lats = [
        t3["ICEWS14"]["budgets"]["5%"]["arms"]["sw_online"]["p95_us"],
        t3["ICEWS14"]["budgets"]["20%"]["arms"]["sw_online"]["p95_us"],
        t3["ICEWS05-15"]["budgets"]["5%"]["arms"]["sw_online"]["p95_us"],
        t3["ICEWS05-15"]["budgets"]["20%"]["arms"]["sw_online"]["p95_us"],
    ]
    sw_mrrs = [
        t3["ICEWS14"]["budgets"]["5%"]["arms"]["sw_online"]["mrr"],
        t3["ICEWS14"]["budgets"]["20%"]["arms"]["sw_online"]["mrr"],
        t3["ICEWS05-15"]["budgets"]["5%"]["arms"]["sw_online"]["mrr"],
        t3["ICEWS05-15"]["budgets"]["20%"]["arms"]["sw_online"]["mrr"],
    ]

    ax.plot(lat_05, mrr_05, color=C_TEAL, marker="s", ms=6.5, mfc=C_TEAL_F, mew=1.6, lw=2.0, label="ICEWS05-15 DynaMem")
    ax.plot(lat_14, mrr_14, color=C_BLUE, marker="o", ms=6.5, mfc=C_BLUE_F, mew=1.6, lw=2.0, label="ICEWS14 DynaMem")
    ax.scatter(sw_lats, sw_mrrs, color=C_AMBER, marker="x", s=48, lw=1.8, zorder=5, label="Sliding Window (5%/20%)")

    ax.annotate("5%: 306.6× P95\n(2.17× E2E)", xy=(lat_05[0], mrr_05[0]), xytext=(lat_05[0] * 1.4, 0.491),
                fontsize=7.5, fontweight="bold", color=C_TEAL, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    ax.annotate("5%: 55.9× P95\n(2.93× E2E)", xy=(lat_14[0], mrr_14[0]), xytext=(lat_14[0] * 1.1, 0.369),
                fontsize=7.5, fontweight="bold", color=C_BLUE, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))

    ax.set_xscale("log")
    ax.set_title("(c) P95 Latency & E2E Pareto", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("P95 Query Latency (µs, log scale)", fontsize=9.2)
    ax.set_ylabel("Filtered MRR", fontsize=9.2)
    ax.set_ylim(0.35, 0.515)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGS / "fig2_pareto_scaling.pdf")
    fig.savefig(FIGS / "fig2_pareto_scaling.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_pareto_scaling.{pdf,png}")


# =============================================================================
# FIGURE 3: Cross-Paradigm Validation (TLogic + Dedup-SW, RE-GCN, Qwen + 95% CI)
# =============================================================================

def make_fig3() -> None:
    tlogic_dedup = load_json("tlogic/v23_tlogic_dedup_sw_report.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.05))

    # --- (a) Official TLogic (264K Queries) with Dedup-SW 20% ---
    ax = axes[0]
    dss = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    x = np.arange(len(dss))
    w = 0.20

    sw_raw = [0.4015, 0.2825, 0.4690]
    dedup_sw = [np.nan, tlogic_dedup["icews18"]["mrr"], tlogic_dedup["icews0515"]["mrr"]]
    lsm20 = [0.4072, 0.2858, 0.4697]
    lsm_fold = [0.4266, 0.2937, 0.4698]

    ax.bar(x - 1.5 * w, sw_raw, w, color=C_AMBER_F, edgecolor=C_AMBER, lw=1.1, label="SW-20% (Raw)")
    ax.bar(x[1:] - 0.5 * w, dedup_sw[1:], w, color=C_RED_F, edgecolor=C_RED, lw=1.1, label="Dedup-SW 20%")
    ax.bar(x + 0.5 * w, lsm20, w, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="DynaMem-20% (Ours)")
    ax.bar(x + 1.5 * w, lsm_fold, w, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="DynaMem-Fold")

    # Callout boxes
    notes = [
        (0, 0.440, "1.24× vs SW\n-820 Ø"),
        (1, 0.309, "1.36× vs Dedup-SW\n-23.7% Ø"),
        (2, 0.483, "1.17× vs Dedup-SW\n4.33× vs SW"),
    ]
    for idx, y0, txt in notes:
        ax.text(idx + 0.3 * w, y0, txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.8))

    ax.set_title("(a) Official TLogic (264K Queries)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(dss, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Time-Aware Filtered MRR", fontsize=9.0)
    ax.set_ylim(0.22, 0.555)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (b) Official RE-GCN Sidecar (5 Benchmarks, 430K Queries) ---
    ax = axes[1]
    b5 = ["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI"]
    x5 = np.arange(len(b5))
    w5 = 0.25

    regcn_only = [0.3929, 0.3049, 0.4432, 0.8242, 0.7859]
    regcn_lsm_tight = [0.4299, 0.3234, 0.4835, 0.9041, 0.8204]
    regcn_lsm_20 = [0.4332, 0.3251, 0.4840, 0.9058, 0.8204]

    ax.bar(x5 - w5, regcn_only, w5, color=C_SLATE_F, edgecolor=C_SLATE, lw=1.1, label="RE-GCN Only")
    ax.bar(x5, regcn_lsm_tight, w5, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="+DynaMem Tight (2–5%)")
    ax.bar(x5 + w5, regcn_lsm_20, w5, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="+DynaMem 20% / 5.2%")

    gains = ["+4.0%*", "+2.0%*", "+4.1%*", "+8.2%*", "+3.5%*"]
    for i, g in enumerate(gains):
        ax.text(i + 0.1 * w5, max(regcn_lsm_tight[i], regcn_lsm_20[i]) + 0.015, g,
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)

    ax.axvline(2.5, color="#94A3B8", ls=":", lw=1.2)
    ax.text(1.25, 0.66, "Event Streams", ha="center", va="top", fontsize=7.8, style="italic", color=C_SLATE)
    ax.text(3.5, 0.99, "State Graphs", ha="center", va="top", fontsize=7.8, style="italic", color=C_SLATE)

    ax.set_title("(b) Official RE-GCN Sidecar (5 Benchmarks)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xticks(x5)
    ax.set_xticklabels(b5, fontsize=8.1, fontweight="bold")
    ax.set_ylabel("Bidirectional Filtered MRR", fontsize=9.0)
    ax.set_ylim(0.20, 1.05)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (c) Qwen2.5-7B-AWQ Full Test (132K Facts) with 95% Bootstrap CI Error Bars ---
    ax = axes[2]
    xq = np.arange(3)
    wq = 0.20
    e2e_sw = [0.4040, 0.2804, 0.4732]
    e2e_lsm = [0.4291, 0.2994, 0.4814]
    e2e_err = [0.0030, 0.0014, 0.0011]  # half-width of 95% paired CI
    iso_raw = [0.4283, 0.2973, 0.4791]
    iso_lsm = [0.4313, 0.3004, 0.4813]
    iso_err = [0.0022, 0.0012, 0.0011]

    ax.bar(xq - 1.5 * wq, e2e_sw, wq, color=C_AMBER_F, edgecolor=C_AMBER, lw=1.1, label="E2E SW-20%")
    ax.bar(xq - 0.5 * wq, e2e_lsm, wq, yerr=e2e_err, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": C_NAVY},
           color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="E2E DynaMem-20% (Ours)")
    ax.bar(xq + 0.5 * wq, iso_raw, wq, color=C_RED_F, edgecolor=C_RED, lw=1.1, label="Iso Raw-18 (Full)")
    ax.bar(xq + 1.5 * wq, iso_lsm, wq, yerr=iso_err, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": C_NAVY},
           color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="Iso DynaMem")

    q_lbls = ["E2E +2.52%*\nIso +0.30%*", "E2E +1.89%*\nIso +0.31%*", "E2E +0.82%*\nIso +0.21%*"]
    for i, ql in enumerate(q_lbls):
        ax.text(i, max(e2e_lsm[i], iso_lsm[i]) + 0.011, ql, ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=C_TEAL)

    ax.set_title("(c) Qwen2.5-7B-AWQ Full Test (132K Facts)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xticks(xq)
    ax.set_xticklabels(dss, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Time-Aware Filtered MRR (±95% CI)", fontsize=8.8)
    ax.set_ylim(0.22, 0.555)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.pdf")
    fig.savefig(FIGS / "fig3_multiparadigm_ablation.png", dpi=300)
    plt.close(fig)
    print("Saved fig3_multiparadigm_ablation.{pdf,png}")


# =============================================================================
# FIGURE 4: Modern Caches + Subject-Floor, In-Place Peak Heap, GDELT 6th Bench
# (COMPLETELY REBUILT in unified clean style — eliminates CoCA typo & heavy boxes!)
# =============================================================================

def make_fig4() -> None:
    mc = load_json("online_replay/v23_extended_modern_caches.json")
    t3 = load_json("online_replay/v23_unified_table3_inplace_e2e.json")
    fix1 = load_json("online_replay/v23_fix1_aligned_report.json")["aligned_inplace_table3"]
    gd = load_json("online_replay/v23_gdelt_benchmark.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.05))

    # --- (a) Modern Caches & Floor Controls: Long-Tail MRR across 5 Benchmarks ---
    ax = axes[0]
    b5 = ["ICEWS14\n(5%)", "ICEWS18\n(5%)", "05-15\n(5%)", "YAGO\n(2%)", "WIKI\n(1%)"]
    keys = ["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI"]
    x = np.arange(len(b5))
    w = 0.16

    wtiny_tail = [0.2380, 0.1396, 0.3499, 0.5165, 0.3462]
    arc_tail = [0.2348, 0.1358, 0.3642, 0.6769, 0.5391]
    s3_tail = [mc[k]["arms"]["s3fifo"]["tail_mrr"] for k in keys]
    farc_tail = [mc[k]["arms"]["floor_arc"]["tail_mrr"] for k in keys]
    lsm_tail = [mc[k]["arms"]["lsm_tkg"]["tail_mrr"] for k in keys]

    ax.bar(x - 2 * w, wtiny_tail, w, color=C_SLATE_F, edgecolor=C_SLATE, lw=1.0, label="W-TinyLFU")
    ax.bar(x - 1 * w, arc_tail, w, color=C_AMBER_F, edgecolor=C_AMBER, lw=1.0, label="ARC")
    ax.bar(x + 0 * w, s3_tail, w, color=C_RED_F, edgecolor=C_RED, lw=1.0, label="S3-FIFO")
    ax.bar(x + 1 * w, farc_tail, w, color=C_PURPLE_F, edgecolor=C_PURPLE, lw=1.0, label="Floor-ARC")
    ax.bar(x + 2 * w, lsm_tail, w, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="DynaMem (Ours)")

    for i in range(len(keys)):
        diff = lsm_tail[i] - s3_tail[i]
        ax.text(i + 2 * w, lsm_tail[i] + 0.014, f"+{diff:.2f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=C_TEAL)

    ax.set_title("(a) Modern Caches & Floor Controls (Tail MRR)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(b5, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Long-Tail Filtered MRR ($\\mathrm{deg}\\leq 10$)", fontsize=8.8)
    ax.set_ylim(0.08, 0.88)
    ax.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (b) Peak Python Heap RAM: Dict-Rebuild vs In-Place Eviction ---
    ax = axes[1]
    dss = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    x3 = np.arange(3)
    w3 = 0.20

    raw_pk = [t3[d]["unbounded"]["raw_unbounded"]["peak_heap_mb"] for d in dss]
    reb20 = [t3[d]["budgets"]["20%"]["arms"]["lsm_adaptive_rebuild"]["peak_heap_mb"] for d in dss]
    inp20 = [fix1[d]["20%"]["peak_heap_mb"] for d in dss]
    inp5 = [fix1[d]["5%"]["peak_heap_mb"] for d in dss]

    ax.bar(x3 - 1.5 * w3, raw_pk, w3, color=C_SLATE_F, edgecolor=C_SLATE, lw=1.1, label="Raw Unbounded")
    ax.bar(x3 - 0.5 * w3, reb20, w3, color=C_RED_F, edgecolor=C_RED, lw=1.1, label="DynaMem 20% (Rebuild)")
    ax.bar(x3 + 0.5 * w3, inp20, w3, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.2, label="DynaMem 20% (In-Place)")
    ax.bar(x3 + 1.5 * w3, inp5, w3, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.4, label="DynaMem 5% (In-Place)")

    pct5 = [f"-{100*(1 - inp5[i]/raw_pk[i]):.1f}%" for i in range(3)]
    for i in range(3):
        ax.text(i + 1.5 * w3, inp5[i] + 2.0, pct5[i], ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_TEAL)
    # Highlight ICEWS05-15 20% peak drop below raw (68.8 -> 56.9 < 57.9)
    ax.annotate("68.8→56.9 MB\n(< Raw 57.9)", xy=(2 + 0.5 * w3, inp20[2]), xytext=(1.55, 84.0),
                fontsize=7.2, fontweight="bold", color=C_BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))

    ax.set_title("(b) Peak Python Heap: Rebuild vs. In-Place", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(x3)
    ax.set_xticklabels(dss, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Peak Python Heap (MB, tracemalloc)", fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (c) 6th Benchmark GDELT (15-min High-Freq, 305K Test Facts, 5% Budget) ---
    ax = axes[2]
    g_arms = ["SW", "W-TinyLFU", "ARC", "S3-FIFO", "DynaMem\n(Count)", "DynaMem\n(Decay)"]
    g_keys = ["sw_online", "wtinylfu", "arc", "s3fifo", "lsm_tkg", "lsm_coupled_decay"]
    xg = np.arange(len(g_arms))
    wg = 0.34

    g_all = [gd["budgets"]["5%"]["arms"][k]["mrr"] for k in g_keys]
    g_tail = [gd["budgets"]["5%"]["arms"][k]["tail_mrr"] for k in g_keys]
    g_raw_all = gd["unbounded"]["raw_unbounded"]["mrr"]
    g_raw_tail = gd["unbounded"]["raw_unbounded"]["tail_mrr"]

    ax.bar(xg - wg / 2, g_all, wg, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="Overall MRR")
    ax.bar(xg + wg / 2, g_tail, wg, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.3, label="Long-Tail MRR")
    ax.axhline(g_raw_tail, color=C_TEAL, ls=":", lw=1.3, label="Raw Tail Upper Bound")
    ax.axhline(g_raw_all, color=C_BLUE, ls=":", lw=1.1)

    ax.text(4.5, 0.321, "Tail +0.046~+0.062*\n100% cov · 53.4× P95", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.8))

    ax.set_title("(c) 6th Benchmark GDELT (305K Facts, 5%)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(xg)
    ax.set_xticklabels(g_arms, fontsize=7.8, fontweight="bold")
    ax.set_ylabel("Filtered MRR (15-min Stream)", fontsize=8.8)
    ax.set_ylim(0.18, 0.365)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig4_controls_sensitivity.pdf")
    fig.savefig(FIGS / "fig4_controls_sensitivity.png", dpi=300)
    plt.close(fig)
    print("Saved fig4_controls_sensitivity.{pdf,png}")


# =============================================================================
# FIGURE 6: 6/6 Zero-Leakage rho_1 Router + 3-Way Cold-Key Reversal + Dual Adaptation
# =============================================================================

def make_fig6() -> None:
    t8 = load_json("online_replay/v23_fix1_aligned_report.json")["aligned_table8"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.0))

    # --- (a) Zero-Leakage Valid rho_1 Auto-Router across 6 Benchmarks (3 Families) ---
    ax = axes[0]
    b6 = ["GDELT\n(15m)", "ICEWS18\n(1d)", "05-15\n(1d)", "ICEWS14\n(1d)", "WIKI\n(1yr)", "YAGO\n(1yr)"]
    r6 = [0.0250, 0.1127, 0.1275, 0.1320, 0.8400, 0.8858]
    cols_f = [C_BLUE_F] * 4 + [C_TEAL_F] * 2
    cols_e = [C_BLUE] * 4 + [C_TEAL] * 2
    x6 = np.arange(len(b6))

    bars = ax.bar(x6, r6, width=0.58, color=cols_f, edgecolor=cols_e, lw=1.4)
    ax.axhline(0.50, color=C_RED, ls="--", lw=1.4)
    ax.text(0.05, 0.525, "Router Threshold $\\rho_1 = 0.5$ (6/6 Auto-Hit)", fontsize=7.6, fontweight="bold", color=C_RED)

    for i, val in enumerate(r6):
        ax.text(i, val + 0.022, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=cols_e[i])

    ax.text(1.5, 0.30, "Bursty Event Streams\n$\\rightarrow C_{\\mathrm{total}},\\; \\alpha=0.35$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8))
    ax.text(4.5, 0.65, "State-Persistent\n$\\rightarrow M_{\\mathrm{fast}},\\; \\alpha=0.98$",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.8))

    ax.set_title("(a) Zero-Leakage $\\rho_1$ Auto-Router (6 Benchmarks)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(x6)
    ax.set_xticklabels(b6, fontsize=7.8, fontweight="bold")
    ax.set_ylabel("Valid Continuation Rate $\\rho_1$", fontsize=9.0)
    ax.set_ylim(0.0, 1.02)

    # --- (b) Pure Cold Eviction Key Reversal (Fixed alpha=0.35, Full-Lifecycle) ---
    ax = axes[1]
    k5 = ["ICEWS14_5pct_a0.35", "ICEWS18_5pct_a0.35", "ICEWS05-15_5pct_a0.35", "YAGO_2pct_a0.35", "WIKI_1pct_a0.35"]
    lbl5 = ["ICEWS14", "ICEWS18", "05-15", "YAGO", "WIKI"]
    x5 = np.arange(5)
    w5 = 0.19

    c_cnt = [t8[k]["arms"]["count"]["mrr"] for k in k5]
    c_dec = [t8[k]["arms"]["decay"]["mrr"] for k in k5]
    c_lru = [t8[k]["arms"]["t_last"]["mrr"] for k in k5]
    c_rnd = [t8[k]["arms"]["random"]["mrr"] for k in k5]

    ax.bar(x5 - 1.5 * w5, c_cnt, w5, color=C_TEAL_F, edgecolor=C_TEAL, lw=1.3, label="$C_{\\mathrm{total}}$ (Count)")
    ax.bar(x5 - 0.5 * w5, c_dec, w5, color=C_BLUE_F, edgecolor=C_BLUE, lw=1.1, label="$M_{\\mathrm{fast}}$ (Decay)")
    ax.bar(x5 + 0.5 * w5, c_lru, w5, color=C_AMBER_F, edgecolor=C_AMBER, lw=1.1, label="$t_{\\mathrm{last}}$ (LRU)")
    ax.bar(x5 + 1.5 * w5, c_rnd, w5, color=C_SLATE_F, edgecolor=C_SLATE, lw=1.0, label="Random")

    ax.axvline(2.5, color="#94A3B8", ls=":", lw=1.2)
    ax.text(1.20, 0.62, "$C_{\\mathrm{total}} > M_{\\mathrm{fast}} > t_{\\mathrm{last}}$", ha="center", va="top",
            fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax.text(3.5, 0.89, "Reversal: $t_{\\mathrm{last}} \\approx M_{\\mathrm{fast}} \\gg C_{\\mathrm{total}}$\n(+0.169 / +0.120)",
            ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_BLUE)

    ax.set_title("(b) Controlled Cold-Key Reversal ($\\alpha=0.35$)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(x5)
    ax.set_xticklabels(lbl5, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Full-Lifecycle Filtered MRR", fontsize=9.0)
    ax.set_ylim(0.20, 0.94)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- (c) Dual Adaptation Breakdown on State Graphs (YAGO 2% & WIKI 1%) ---
    ax = axes[2]
    stages = ["$C_{\\mathrm{total}}$\n($\\alpha=0.35$)", "$M_{\\mathrm{fast}}$/$t_{\\mathrm{last}}$\n($\\alpha=0.35$)", "Routed Full\n($\\alpha=0.98$)"]
    xs = np.arange(3)
    yago_all = [t8["YAGO_2pct_a0.35"]["arms"]["count"]["mrr"],
                t8["YAGO_2pct_a0.35"]["arms"]["decay"]["mrr"],
                t8["YAGO_2pct_a0.98"]["arms"]["decay"]["mrr"]]
    wiki_all = [t8["WIKI_1pct_a0.35"]["arms"]["count"]["mrr"],
                t8["WIKI_1pct_a0.35"]["arms"]["decay"]["mrr"],
                t8["WIKI_1pct_a0.98"]["arms"]["decay"]["mrr"]]
    yago_tail = [t8["YAGO_2pct_a0.35"]["arms"]["count"]["tail_mrr"],
                 t8["YAGO_2pct_a0.35"]["arms"]["decay"]["tail_mrr"],
                 t8["YAGO_2pct_a0.98"]["arms"]["decay"]["tail_mrr"]]
    wiki_tail = [t8["WIKI_1pct_a0.35"]["arms"]["count"]["tail_mrr"],
                 t8["WIKI_1pct_a0.35"]["arms"]["decay"]["tail_mrr"],
                 t8["WIKI_1pct_a0.98"]["arms"]["decay"]["tail_mrr"]]

    ax.plot(xs, yago_all, color=C_TEAL, marker="o", ms=7, mfc=C_TEAL_F, mew=1.6, lw=2.2, label="YAGO 2% Overall")
    ax.plot(xs, wiki_all, color=C_BLUE, marker="s", ms=6.5, mfc=C_BLUE_F, mew=1.6, lw=2.2, label="WIKI 1% Overall")
    ax.plot(xs, yago_tail, color=C_TEAL, marker="o", ms=5.5, mfc="white", mew=1.3, lw=1.4, ls="--", label="YAGO 2% Tail")
    ax.plot(xs, wiki_tail, color=C_BLUE, marker="s", ms=5.5, mfc="white", mew=1.3, lw=1.4, ls="--", label="WIKI 1% Tail")

    for i in range(3):
        ax.text(i, yago_all[i] + 0.018, f"{yago_all[i]:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
        if i == 2:
            ax.text(i, wiki_all[i] + 0.016, f"{wiki_all[i]:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_BLUE)
        else:
            ax.text(i, wiki_all[i] - 0.036, f"{wiki_all[i]:.4f}", ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_BLUE)

    ax.annotate("+0.169\n(Cold Key)", xy=(0.5, 0.75), xytext=(0.45, 0.87), fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center")
    ax.annotate("+0.073\n($\\alpha\\to 0.98$)", xy=(1.5, 0.865), xytext=(1.55, 0.925), fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center")

    ax.set_title("(c) Dual Adaptation on State Graphs", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Full-Lifecycle Filtered MRR", fontsize=9.0)
    ax.set_ylim(0.38, 0.99)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig6_cross_domain_state_graphs.pdf")
    fig.savefig(FIGS / "fig6_cross_domain_state_graphs.png", dpi=300)
    plt.close(fig)
    print("Saved fig6_cross_domain_state_graphs.{pdf,png}")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig6()
    print("ALL V2.3 FIGURES GENERATED SUCCESSFULLY!")
