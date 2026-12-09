"""
Generate 4 publication-grade vector figures (PDF + 300-DPI PNG) for the LSM-TKG paper
directly from verified JSON experiment reports in mvp/runs/.

Outputs in /Users/shanyujia/code/thesis/figures/:
  - fig1_architecture.{pdf,png}
  - fig2_pareto_scaling.{pdf,png}
  - fig3_multiparadigm_ablation.{pdf,png}
  - fig4_controls_sensitivity.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Global ACL 2025 Best Paper (NSA) pure-academic serif typography & crisp black framing
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.95,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelcolor": "#000000",
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#888888",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
})

ROOT = Path("/Users/shanyujia/code/thesis")
RUNS = ROOT / "mvp" / "runs"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Colorblind-safe academic palette
C_BLUE = "#1D4ED8"      # LSM-TKG primary
C_TEAL = "#0F766E"      # LSM-CountEvict / Decoupled
C_AMBER = "#D97706"     # Sliding Window
C_SLATE = "#64748B"     # Random / Base
C_RED = "#DC2626"       # Negative / Global / Warning
C_PURPLE = "#6D28D9"    # RE-GCN / Neural
C_DARK = "#0F172A"      # Text dark


def clean_ax(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.pdf", format="pdf")
    fig.savefig(FIGS / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


# ==============================================================================
# FIGURE 1: Two-Tier LSM-TKG Architecture Diagram (Clean Vector Schematic)
# ==============================================================================
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, body="", title_color=C_DARK, lw=1.3, ts=9.0, bs=7.6, t_pad=0.16, b_shift=-0.16):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h - t_pad, title, ha="center", va="top",
                    fontsize=ts, fontweight="bold", color=title_color, linespacing=1.18, zorder=3)
            ax.text(x + w / 2, y + h / 2 + b_shift, body, ha="center", va="center",
                    fontsize=bs, color="#334155", linespacing=1.32, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color=title_color, zorder=3)

    def arrow(x1, y1, x2, y2, color="#475569", lw=1.5, style="-|>", rad=0.0):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=13,
            color=color, linewidth=lw,
            connectionstyle=f"arc3,rad={rad}", zorder=4
        )
        ax.add_patch(a)

    # Top banner title
    ax.text(6.3, 5.02, "Two-Tier LSM-TKG: Write-Time Bounded Working-Memory Compaction for Streaming TKGF",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color=C_DARK)

    # --- Top strip: Legacy Unbounded Paradigm ---
    legacy = FancyBboxPatch(
        (0.15, 3.92), 12.3, 0.82,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.1, linestyle="--", zorder=1
    )
    ax.add_patch(legacy)
    ax.text(0.32, 4.62, "Legacy Paradigm (Unbounded Event Log + Read-Time Pruning)",
            ha="left", va="top", fontsize=9.0, fontweight="bold", color="#991B1B")
    ax.text(6.3, 4.20,
            "Unbounded Stream  -->  Full Raw Graph O(|E_t|)  -->  Per-Query Read Amplification (TLogic 1,399s  |  LLM 1,012 tokens)\n"
            "Naive Fixes Fail:  Sliding Window drops tail (45% cov)  |  Flat Compaction breaks LLM order (-1.9%)  |  Global Top-K starves tail (-3.5%)",
            ha="center", va="center", fontsize=8.0, color="#7F1D1D", linespacing=1.38)

    # --- Main container: Two-Tier LSM-TKG ---
    main_bg = FancyBboxPatch(
        (0.15, 0.12), 12.3, 3.58,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1, zorder=0
    )
    ax.add_patch(main_bg)
    ax.text(0.32, 3.56, "Ours: Two-Tier LSM-TKG (Write-Time O(1) Compaction + Decoupled Scoring vs. Eviction)",
            ha="left", va="top", fontsize=9.3, fontweight="bold", color=C_BLUE)

    # Col 1: Streaming Input
    box(0.35, 0.82, 1.95, 2.25, "#FFFFFF", "#64748B",
        "Streaming TKG\nEvents (s, r, o, t)",
        "Strict causal order\ntau < t\n\nO(1) write-time\ningestion:\n112K-159K e/s",
        title_color=C_DARK, ts=8.8, bs=7.6, t_pad=0.18, b_shift=-0.26)

    # Col 2: Two-Tier Memory Core (L0 top + L1 bottom)
    box(2.85, 2.18, 4.15, 1.05, "#FFFBEB", C_AMBER,
        "L0: Hot Trajectory Log  (W_hot = 14 days)",
        "Exact chronological order for recent bursts & LLM causality\nTiny footprint: only 0.5% - 5.0% of raw edges",
        title_color="#92400E", ts=8.8, bs=7.6, t_pad=0.14, b_shift=-0.16)

    box(2.85, 0.34, 4.15, 1.48, "#EFF6FF", C_BLUE,
        "L1: Cold Compacted SSTable (O(1) / Triple)",
        "Lossless Decay Sufficient Stat:  M <- M * exp(-dt / tau) + 1\n"
        "Per-Subject Quota (k_min >= 2): 100% subject coverage\n"
        "Decoupled CountEvict: Score by M_fast, Evict by C_total",
        title_color="#1E3A8A", ts=8.7, bs=7.5, t_pad=0.14, b_shift=-0.16)

    # Arrows from stream to L0 and L1
    arrow(2.36, 2.28, 2.79, 2.65, color=C_AMBER, lw=1.5)
    arrow(2.36, 1.55, 2.79, 1.15, color=C_BLUE, lw=1.5)
    # Flush arrow L0 -> L1
    arrow(4.92, 2.12, 4.92, 1.88, color=C_TEAL, lw=1.7)
    ax.text(5.05, 2.00, "O(1) flush", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_TEAL)

    # Col 3: Unified Read Interface
    box(7.55, 0.72, 1.45, 2.40, "#ECFDF5", C_TEAL,
        "Unified\nRead API",
        "Zero model\nrewrites\n\nRAM saved:\n-49% to -82%\n\nAdaptive\nL0+L1 slots",
        title_color="#115E59", ts=8.8, bs=7.4, t_pad=0.16, b_shift=-0.26)

    arrow(7.06, 2.65, 7.49, 2.25, color=C_AMBER, lw=1.5)
    arrow(7.06, 1.10, 7.49, 1.55, color=C_BLUE, lw=1.5)

    # Col 4: Four Downstream Paradigms
    paradigms = [
        (2.68, "#FFFFFF", C_BLUE, "1. Statistical Backbones", "99.3% MRR @ 5% edges, 20.6x speedup"),
        (1.90, "#FFFFFF", C_TEAL, "2. Symbolic Rules (TLogic)", "Zero-edit 5.38x speedup, -820 empty"),
        (1.12, "#FFFFFF", C_PURPLE, "3. Evolving GNN (RE-GCN)", "Sidecar +4.01% MRR (0.393 -> 0.433)"),
        (0.34, "#FFFFFF", C_AMBER, "4. LLMs (Qwen2.5-7B / DS)", "-28.6% tokens, 1.50x QPS (13.2K full)"),
    ]
    for y_pos, fc, ec, t_txt, b_txt in paradigms:
        box(9.50, y_pos, 2.75, 0.64, fc, ec, t_txt, b_txt,
            title_color=ec, lw=1.2, ts=8.2, bs=7.2, t_pad=0.10, b_shift=-0.12)
        arrow(9.06, 1.92, 9.44, y_pos + 0.32, color=ec, lw=1.3)

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIGURE 2: 3-Panel Pareto Frontier (ICEWS14, ICEWS18, ICEWS05-15)
# ==============================================================================
def make_fig2_pareto_scaling() -> None:
    ds_files = [
        ("ICEWS14 (1 yr, 13.2K test)", RUNS / "probe_idea2_compaction_report.json", "icews14"),
        ("ICEWS18 (10 mo, 49.5K test)", RUNS / "probe_idea2_icews18_compaction_report.json", "icews18"),
        ("ICEWS05-15 (11 yr, 69.1K test)", RUNS / "probe_idea2_icews0515_compaction_report.json", "icews0515"),
    ]
    p1 = json.loads((RUNS / "p1_system_controls_report.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), sharex=True)
    budgets = ["5%", "10%", "20%", "30%", "50%"]
    x_vals = [5, 10, 20, 30, 50]

    for ax, (title, fpath, dkey) in zip(axes, ds_files):
        clean_ax(ax)
        d = json.loads(fpath.read_text())
        raw_mrr = d["full_raw_100pct"]["mrr"]
        raw_p95 = d["full_raw_100pct"]["p95_us"]

        lsm_mrr = [d["by_budget"][b]["lsm_compaction"]["mrr"] for b in budgets]
        lsm_spd = [raw_p95 / d["by_budget"][b]["lsm_compaction"]["p95_us"] for b in budgets]
        sw_mrr = [d["by_budget"][b]["sliding_window"]["mrr"] for b in budgets]
        rnd_mrr = [d["by_budget"][b]["random_drop"]["mrr"] for b in budgets]

        # CountEvict points at 5% and 20% from P1
        ce_5 = p1["datasets"][dkey]["mismatch_controls"]["5%"]["count_only_same_quota"]["mrr"]
        ce_20 = p1["datasets"][dkey]["mismatch_controls"]["20%"]["count_only_same_quota"]["mrr"]

        ax.axhline(raw_mrr, color=C_DARK, linestyle=":", linewidth=1.2, label="Raw 100% Upper Bound")
        ax.fill_between(x_vals, sw_mrr, lsm_mrr, color="#DBEAFE", alpha=0.35, zorder=1)
        ax.plot(x_vals, lsm_mrr, "-o", color=C_BLUE, lw=2.0, ms=5.5, label="LSM-TKG (Decay Evict)", zorder=4)
        ax.plot([5, 20], [ce_5, ce_20], "-*", color=C_TEAL, lw=2.1, ms=9.5, label="LSM-TKG (CountEvict)", zorder=5)
        ax.plot(x_vals, sw_mrr, "--s", color=C_AMBER, lw=1.6, ms=5.0, label="Sliding Window", zorder=3)
        ax.plot(x_vals, rnd_mrr, ":^", color=C_SLATE, lw=1.5, ms=4.8, label="Random Drop", zorder=2)

        # Annotate 5% speedup & CountEvict retention
        ret_5 = 100.0 * ce_5 / raw_mrr
        ax.annotate(
            f"{lsm_spd[0]:.1f}x faster\n({ret_5:.1f}% MRR)",
            xy=(5, ce_5), xytext=(11.5, ce_5 - (raw_mrr - min(rnd_mrr)) * 0.22),
            fontsize=7.6, fontweight="bold", color=C_TEAL,
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.8)
        )

        ax.set_title(title)
        ax.set_xlabel("Active Edge Budget (% of Raw Graph)")
        ax.set_xticks(x_vals)
        ax.set_xticklabels([f"{x}%" for x in x_vals])

    axes[0].set_ylabel("Filtered MRR (Full Test Set)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig2_pareto_scaling")


# ==============================================================================
# FIGURE 3: 3-Panel Multi-Paradigm Verification (TLogic, RE-GCN, Qwen2.5-7B)
# ==============================================================================
def make_fig3_multiparadigm_ablation() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.85))

    # --- Panel (a): Official TLogic (26,444 bidirectional queries) ---
    ax = axes[0]
    clean_ax(ax)
    labels_t = ["Raw\n100%", "LSM\nNat (57%)", "SW\n20%", "LSM\n20%"]
    times_t = [1399.3, 417.6, 322.8, 260.0]
    mrr_t = [0.4304, 0.4266, 0.4015, 0.4072]
    colors_t = [C_SLATE, C_BLUE, C_AMBER, C_TEAL]
    x = np.arange(len(labels_t))

    bars = ax.bar(x, times_t, width=0.52, color=colors_t, alpha=0.88, edgecolor="#1E293B", linewidth=0.7, zorder=2)
    ax.set_ylabel("Wall-Clock Time (s, 8-core)", color=C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_t)
    ax.set_ylim(0, 1650)
    ax.set_title("(a) Official TLogic (26.4K queries)")

    for bar, tval, spd in zip(bars, times_t, ["1.0x", "3.35x", "4.33x", "5.38x"]):
        ax.text(bar.get_x() + bar.get_width() / 2, tval + 35, f"{tval:.0f}s\n({spd})",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, mrr_t, "-o", color=C_RED, lw=1.9, ms=5.5, label="Filtered MRR", zorder=5)
    ax2.set_ylabel("Filtered MRR", color=C_RED)
    ax2.tick_params(axis="y", colors=C_RED)
    ax2.set_ylim(0.370, 0.448)
    for xi, mv in zip(x, mrr_t):
        y_off = 0.0032 if xi != 2 else 0.0042
        ax2.text(xi, mv + y_off, f"{mv:.4f}", ha="center", va="bottom", fontsize=7.5, color=C_RED, fontweight="bold")

    # --- Panel (b): Official RE-GCN Sidecar vs Training-Filter Boundary ---
    ax = axes[1]
    clean_ax(ax)
    regcn_d = json.loads((RUNS / "regcn_lsm_sidecar_icews14_report.json").read_text())["test_results"]
    labels_g = ["RE-GCN\nOnly", "+SW\n20%", "+LSM\n5%", "+LSM\n20%", "+LSM\nNat"]
    mrr_g = [
        regcn_d["regcn_only"]["mrr"],
        regcn_d["regcn_plus_sw_20pct"]["mrr"],
        regcn_d["regcn_plus_lsm_5pct_countevict"]["mrr"],
        regcn_d["regcn_plus_lsm_20pct_countevict"]["mrr"],
        regcn_d["regcn_plus_lsm_natural_56pct"]["mrr"],
    ]
    colors_g = [C_SLATE, C_AMBER, "#0D9488", C_TEAL, C_BLUE]
    xg = np.arange(len(labels_g))
    bars_g = ax.bar(xg, mrr_g, width=0.56, color=colors_g, alpha=0.90, edgecolor="#1E293B", linewidth=0.7)
    ax.set_ylim(0.375, 0.448)
    ax.set_xticks(xg)
    ax.set_xticklabels(labels_g)
    ax.set_ylabel("Filtered Entity MRR (26.4K queries)")
    ax.set_title("(b) Official RE-GCN + LSM Sidecar")
    for bar, mv in zip(bars_g, mrr_g):
        delta = mv - mrr_g[0]
        lbl = f"{mv:.4f}" if delta == 0 else f"{mv:.4f}\n(+{delta*100:.2f}%)"
        ax.text(bar.get_x() + bar.get_width() / 2, mv + 0.0015, lbl,
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_DARK)

    # --- Panel (c): Open-Weight Qwen2.5-7B-Instruct (100% Full ICEWS14, 13,222 facts) ---
    ax = axes[2]
    clean_ax(ax)
    qd = json.loads((RUNS / "vllm_icews14_Qwen2.5-7B_adapt_report.json").read_text())
    base_m = qd["base"]["mrr"]
    arms_order = [
        ("Base\n(0 tok)", base_m, 0.0, 0.0, C_SLATE, "0 tok"),
        ("Global\n20%", qd["arms"]["global20"]["fused_rrf"]["mrr"],
         qd["arms"]["global20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"] - qd["arms"]["global20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_lo"],
         qd["arms"]["global20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_hi"] - qd["arms"]["global20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"],
         C_RED, "-26% tok"),
        ("Flat\n(No L0)", qd["arms"]["flat"]["fused_rrf"]["mrr"],
         qd["arms"]["flat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"] - qd["arms"]["flat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_lo"],
         qd["arms"]["flat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_hi"] - qd["arms"]["flat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"],
         C_AMBER, "-19% tok"),
        ("2-Tier\nNat", qd["arms"]["twotier_adapt_nat"]["fused_rrf"]["mrr"],
         qd["arms"]["twotier_adapt_nat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"] - qd["arms"]["twotier_adapt_nat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_lo"],
         qd["arms"]["twotier_adapt_nat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_hi"] - qd["arms"]["twotier_adapt_nat"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"],
         C_BLUE, "-21% tok"),
        ("2-Tier\n20%", qd["arms"]["twotier_adapt_20"]["fused_rrf"]["mrr"],
         qd["arms"]["twotier_adapt_20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"] - qd["arms"]["twotier_adapt_20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_lo"],
         qd["arms"]["twotier_adapt_20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_hi"] - qd["arms"]["twotier_adapt_20"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"],
         C_TEAL, "-29% tok\n1.50x QPS"),
        ("Raw-40\n(100%)", qd["arms"]["raw40"]["fused_rrf"]["mrr"],
         qd["arms"]["raw40"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"] - qd["arms"]["raw40"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_lo"],
         qd["arms"]["raw40"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_ci_hi"] - qd["arms"]["raw40"]["fused_rrf"]["vs_base_bootstrap95"]["mrr_diff"],
         "#334155", "1,012 tok"),
    ]
    xq = np.arange(len(arms_order))
    vals_q = [a[1] for a in arms_order]
    errs_q = [[a[2] for a in arms_order], [a[3] for a in arms_order]]
    cols_q = [a[4] for a in arms_order]

    bars_q = ax.bar(xq, vals_q, width=0.58, color=cols_q, alpha=0.90, edgecolor="#1E293B", linewidth=0.7)
    ax.errorbar(xq[1:], vals_q[1:], yerr=[errs_q[0][1:], errs_q[1][1:]], fmt="none", ecolor=C_DARK, elinewidth=1.1, capsize=3, zorder=5)
    ax.set_ylim(0.422, 0.4385)
    ax.set_xticks(xq)
    ax.set_xticklabels([a[0] for a in arms_order], fontsize=8.0)
    ax.set_ylabel("Filtered MRR (RRF Fusion, 13.2K facts)")
    ax.set_title("(c) Qwen2.5-7B Full ICEWS14 (95% CI)")
    for xi, (bar, a) in enumerate(zip(bars_q, arms_order)):
        ax.text(bar.get_x() + bar.get_width() / 2, a[1] + a[3] + 0.0005, f"{a[1]:.4f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_DARK)
    ax.annotate(
        "-28.6% tokens\n1.50x QPS",
        xy=(4, vals_q[4]), xytext=(2.2, 0.4352),
        fontsize=7.4, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=C_TEAL, lw=0.8)
    )

    fig.tight_layout()
    save_fig(fig, "fig3_multiparadigm_ablation")


# ==============================================================================
# FIGURE 4: CoCA Mismatch Controls, Real RAM Profiling, and Sensitivity Curves
# ==============================================================================
def make_fig4_controls_sensitivity() -> None:
    p1 = json.loads((RUNS / "p1_system_controls_report.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.75))

    # --- Panel (a): CoCA Distribution-Preserving Mismatch Controls at 5% budget ---
    ax = axes[0]
    clean_ax(ax)
    dnames = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    dkeys = ["icews14", "icews18", "icews0515"]
    x = np.arange(len(dnames))
    w = 0.20

    rnd_5 = [p1["datasets"][k]["mismatch_controls"]["5%"]["random_within_subj_same_quota"]["mrr"] for k in dkeys]
    sw_5 = [p1["datasets"][k]["mismatch_controls"]["5%"]["sliding_window_recency"]["mrr"] for k in dkeys]
    dec_5 = [p1["datasets"][k]["mismatch_controls"]["5%"]["lsm_decay_per_subj"]["mrr"] for k in dkeys]
    cnt_5 = [p1["datasets"][k]["mismatch_controls"]["5%"]["count_only_same_quota"]["mrr"] for k in dkeys]

    ax.bar(x - 1.5 * w, rnd_5, w, label="Random (Same Quota)", color=C_SLATE, edgecolor="#1E293B", lw=0.6)
    ax.bar(x - 0.5 * w, sw_5, w, label="Sliding Window", color=C_AMBER, edgecolor="#1E293B", lw=0.6)
    ax.bar(x + 0.5 * w, dec_5, w, label="LSM (Decay Evict)", color=C_BLUE, edgecolor="#1E293B", lw=0.6)
    b4 = ax.bar(x + 1.5 * w, cnt_5, w, label="LSM (CountEvict)", color=C_TEAL, edgecolor="#1E293B", lw=0.6)

    for bar, mv, rv in zip(b4, cnt_5, rnd_5):
        ax.text(bar.get_x() + bar.get_width() / 2, mv + 0.005, f"+{(mv-rv)*100:.1f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(dnames)
    ax.set_ylim(0.22, 0.53)
    ax.set_ylabel("Filtered MRR @ 5% Edge Budget")
    ax.set_title("(a) CoCA Mismatch Controls (5% Budget)")
    ax.legend(loc="upper left", fontsize=7.4, ncol=1)

    # --- Panel (b): Real RAM Footprint (tracemalloc MB) ---
    ax = axes[1]
    clean_ax(ax)
    ram_raw = [p1["datasets"][k]["system_profile"]["raw_event_log"]["ram_mb"] for k in dkeys]
    ram_nat = [p1["datasets"][k]["system_profile"]["lsm_natural"]["ram_mb"] for k in dkeys]
    ram_20 = [p1["datasets"][k]["system_profile"]["lsm_20pct_per_subj"]["ram_mb"] for k in dkeys]
    ram_05 = [p1["datasets"][k]["system_profile"]["lsm_5pct_per_subj"]["ram_mb"] for k in dkeys]

    ax.bar(x - 1.5 * w, ram_raw, w, label="Raw Event Log", color=C_SLATE, edgecolor="#1E293B", lw=0.6)
    ax.bar(x - 0.5 * w, ram_nat, w, label="LSM Natural", color="#60A5FA", edgecolor="#1E293B", lw=0.6)
    ax.bar(x + 0.5 * w, ram_20, w, label="LSM 20% (-49%)", color=C_BLUE, edgecolor="#1E293B", lw=0.6)
    b_r5 = ax.bar(x + 1.5 * w, ram_05, w, label="LSM 5% (-82%)", color=C_TEAL, edgecolor="#1E293B", lw=0.6)

    for bar, r5, rr in zip(b_r5, ram_05, ram_raw):
        pct = 100.0 * (1.0 - r5 / rr)
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, r5 + 2.8, f"-{pct:.0f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(dnames)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Working-Memory RAM (MB, tracemalloc)")
    ax.set_title("(b) Real RAM Reduction (O(1) Write)")
    ax.legend(loc="upper right", fontsize=7.4)

    # --- Panel (c): Hyperparameter Sensitivity (tau & W_hot normalized retention) ---
    ax = axes[2]
    clean_ax(ax)
    taus = [7, 14, 30, 60, 120, 365]
    tau_x = np.arange(len(taus))
    for dkey, label, col, mk in (
        ("icews14", "ICEWS14", C_BLUE, "o"),
        ("icews18", "ICEWS18", C_TEAL, "s"),
        ("icews0515", "ICEWS05-15", C_PURPLE, "^"),
    ):
        tc = p1["datasets"][dkey]["sensitivity"]["tau_curve"]
        peak = max(tc[str(t)]["lsm_20pct_mrr"] for t in taus)
        rel = [100.0 * tc[str(t)]["lsm_20pct_mrr"] / peak for t in taus]
        ax.plot(tau_x, rel, f"-{mk}", color=col, lw=1.9, ms=5.5, label=label)

    ax.axvspan(2, 4, color="#DBEAFE", alpha=0.45, label="Flat Plateau [30, 120]d")
    ax.set_xticks(tau_x)
    ax.set_xticklabels([f"{t}d" for t in taus])
    ax.set_ylim(96.5, 100.5)
    ax.set_xlabel("Decay Time Constant tau (Days)")
    ax.set_ylabel("Relative MRR (% of Peak @ 20%)")
    ax.set_title("(c) Decay Scale Robustness (4x Plateau)")
    ax.legend(loc="lower center", fontsize=7.4, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig4_controls_sensitivity")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_pareto_scaling()
    make_fig3_multiparadigm_ablation()
    make_fig4_controls_sensitivity()
    print("ALL 4 PUBLICATION FIGURES GENERATED.")
