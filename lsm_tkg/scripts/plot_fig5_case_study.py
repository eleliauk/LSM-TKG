"""
Figure 5: ACL-Signature Real ICEWS14 Case Study Visual (Two Concrete Verified Test Queries).
  - Panel (a): Long-Tail Subject Rescue (Police_(Albania), Make_statement, ?, t=317) -> Criminal_(Albania)
  - Panel (b): High-Redundancy Folding + L0 Causal Order (Aladdin_Boroujerdi, Make_statement, ?, t=314) -> Iran
Outputs: /Users/shanyujia/code/thesis/figures/fig5_case_study.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
})

FIGS = Path("/Users/shanyujia/code/thesis/figures")
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_BLUE = "#1D4ED8"
C_BLUE_LT = "#DBEAFE"
C_TEAL = "#0F766E"
C_TEAL_LT = "#CCFBF1"
C_AMBER = "#D97706"
C_AMBER_LT = "#FEF3C7"
C_RED = "#DC2626"
C_RED_LT = "#FEE2E2"


def arrow(ax, x1, y1, x2, y2, col=C_NAVY, lw=1.4, ms=10):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, zorder=6))


def make_fig5_case_study() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.15))

    # =========================================================================
    # PANEL (a): Long-Tail Subject Rescue at 20% Budget
    # =========================================================================
    ax1.set_xlim(0, 6.4)
    ax1.set_ylim(0, 4.2)
    ax1.axis("off")

    bg1 = FancyBboxPatch((0.05, 0.08), 6.30, 4.02, boxstyle="round,pad=0.04,rounding_size=0.14",
                         facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1, zorder=0)
    ax1.add_patch(bg1)
    ax1.text(3.20, 3.94, "(a) Long-Tail Subject Rescue  (ICEWS14 Test, 20% Edge Budget)",
             ha="center", va="top", fontsize=9.8, fontweight="bold", color=C_NAVY)

    # Query banner
    q1 = FancyBboxPatch((0.24, 3.16), 5.92, 0.56, boxstyle="round,pad=0.03,rounding_size=0.09",
                        facecolor="#FFFFFF", edgecolor=C_BLUE, lw=1.2, zorder=2)
    ax1.add_patch(q1)
    ax1.text(3.20, 3.55, "Query:  (Police_(Albania),  Make_statement,  ?,  t = 317)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY, zorder=3)
    ax1.text(3.20, 3.30, "Ground Truth: Criminal_(Albania)   |   History: 12 edges total, exact triple at t=166 (151d ago, C=2)",
             ha="center", va="center", fontsize=7.2, color=C_SLATE, zorder=3)

    # 3 Method Comparison Rows
    rows = [
        (2.26, C_RED_LT, "#F87171", "#991B1B",
         "Sliding Window 20%",
         "EMPTY (0 edges retained)  --  t = 166 falls outside recent 20% window",
         "FAILED"),
        (1.30, C_RED_LT, "#F87171", "#991B1B",
         "Global Top-20% (No Quota)",
         "STARVED (0 edges retained)  --  exp(-151/30) = 0.0065 loses to hub entities",
         "FAILED"),
        (0.28, C_TEAL_LT, C_TEAL, "#115E59",
         "Ours: Two-Tier LSM 20% (Quota + CountEvict)",
         "RETAINED via k_min floor & C_total=2:  (Police_(Albania), Make_statement, Criminal_(Albania))",
         "RESCUED"),
    ]
    for ry, fc, ec, tc, title, desc, badge in rows:
        rh = 0.80 if badge != "RESCUED" else 0.86
        ax1.add_patch(FancyBboxPatch((0.24, ry), 5.92, rh, boxstyle="round,pad=0.03,rounding_size=0.10",
                                     facecolor=fc, edgecolor=ec, lw=1.2, zorder=2))
        ax1.text(0.40, ry + rh - 0.14, title, ha="left", va="top", fontsize=8.3, fontweight="bold", color=tc, zorder=3)
        ax1.text(0.40, ry + 0.24, desc, ha="left", va="center", fontsize=7.2, color=C_NAVY, zorder=3)
        # Status badge on right
        b_col = C_RED if badge == "FAILED" else C_TEAL
        ax1.add_patch(FancyBboxPatch((5.18, ry + rh - 0.34), 0.84, 0.26, boxstyle="round,pad=0.02,rounding_size=0.06",
                                     facecolor=b_col, edgecolor="none", zorder=4))
        ax1.text(5.60, ry + rh - 0.21, badge, ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)

    # =========================================================================
    # PANEL (b): High-Redundancy Folding + L0 Causal Order
    # =========================================================================
    ax2.set_xlim(0, 6.4)
    ax2.set_ylim(0, 4.2)
    ax2.axis("off")

    bg2 = FancyBboxPatch((0.05, 0.08), 6.30, 4.02, boxstyle="round,pad=0.04,rounding_size=0.14",
                         facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1, zorder=0)
    ax2.add_patch(bg2)
    ax2.text(3.20, 3.94, "(b) Redundancy Folding & L0 Causal Order  (ICEWS14 Test)",
             ha="center", va="top", fontsize=9.8, fontweight="bold", color=C_NAVY)

    # Query banner
    q2 = FancyBboxPatch((0.24, 3.16), 5.92, 0.56, boxstyle="round,pad=0.03,rounding_size=0.09",
                        facecolor="#FFFFFF", edgecolor=C_AMBER, lw=1.2, zorder=2)
    ax2.add_patch(q2)
    ax2.text(3.20, 3.55, "Query:  (Aladdin_Boroujerdi,  Make_statement,  ?,  t = 314)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY, zorder=3)
    ax2.text(3.20, 3.30, "Ground Truth: Iran   |   Raw History: 88 events (39x duplicate repeats of the exact triple!)",
             ha="center", va="center", fontsize=7.2, color=C_SLATE, zorder=3)

    # Top strip: Raw-40 Spam Bar
    ax2.add_patch(FancyBboxPatch((0.24, 2.38), 5.92, 0.62, boxstyle="round,pad=0.03,rounding_size=0.09",
                                 facecolor="#FFFFFF", edgecolor="#94A3B8", lw=1.0, zorder=2))
    ax2.text(0.40, 2.90, "Raw Event Log (88 raw edges, massive read amplification):", ha="left", va="top",
             fontsize=7.6, fontweight="bold", color=C_SLATE, zorder=3)
    # Draw repeated red spam ticks + other gray ticks
    for k in range(38):
        col = "#FCA5A5" if k % 2 == 0 else "#CBD5E1"
        ax2.add_patch(Rectangle((0.40 + k * 0.148, 2.48), 0.11, 0.20, facecolor=col, edgecolor="none", zorder=3))
    ax2.text(3.20, 2.58, "39 duplicate (Aladdin_Boroujerdi, Make_statement, Iran) edges flood context",
             ha="center", va="center", fontsize=7.0, fontweight="bold", color="#7F1D1D", zorder=4)

    # Downward arrow from Raw -> Two-Tier LSM
    arrow(ax2, 3.20, 2.34, 3.20, 2.04, col=C_TEAL, lw=1.8, ms=12)
    ax2.text(3.32, 2.19, "Two-Tier LSM Compaction", ha="left", va="center", fontsize=7.2, fontweight="bold", color=C_TEAL)

    # Bottom-Left: L0 Hot Exact Trajectory
    ax2.add_patch(FancyBboxPatch((0.24, 0.28), 3.35, 1.70, boxstyle="round,pad=0.03,rounding_size=0.10",
                                 facecolor=C_AMBER_LT, edgecolor=C_AMBER, lw=1.2, zorder=2))
    ax2.text(0.38, 1.88, "L0 Hot Trajectory (7 recent events)", ha="left", va="top",
             fontsize=7.9, fontweight="bold", color="#92400E", zorder=3)
    ax2.text(0.38, 1.56,
             "[t-3d]  ->  France\n"
             "[t-2d]  ->  Iran\n"
             "[t-1d]  ->  China  |  France  |  Iran",
             ha="left", va="top", fontsize=7.5, color=C_NAVY, linespacing=1.45, zorder=3)
    ax2.text(0.38, 0.42, "Preserves exact recent diplomatic order", ha="left", va="bottom",
             fontsize=6.9, fontweight="bold", color="#B45309", zorder=3)

    # Bottom-Right: L1 Single O(1) Folded Record
    ax2.add_patch(FancyBboxPatch((3.74, 0.28), 2.42, 1.70, boxstyle="round,pad=0.03,rounding_size=0.10",
                                 facecolor=C_BLUE_LT, edgecolor=C_BLUE, lw=1.2, zorder=2))
    ax2.text(3.88, 1.88, "L1 Cold SSTable (O(1))", ha="left", va="top",
             fontsize=7.9, fontweight="bold", color="#1E3A8A", zorder=3)
    ax2.add_patch(FancyBboxPatch((3.88, 0.88), 2.14, 0.68, boxstyle="round,pad=0.02,rounding_size=0.07",
                                 facecolor="#FFFFFF", edgecolor=C_BLUE, lw=0.9, zorder=3))
    ax2.text(4.95, 1.38, "39 raw edges -> 1 record", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=C_TEAL, zorder=4)
    ax2.text(4.95, 1.06, "target: Iran  |  last = 1d\nC_total = 39  (high mass)",
             ha="center", va="center", fontsize=7.0, color=C_NAVY, linespacing=1.3, zorder=4)
    ax2.text(4.95, 0.42, "-38 redundant walks / -29% tok", ha="center", va="bottom",
             fontsize=6.9, fontweight="bold", color=C_BLUE, zorder=3)

    fig.tight_layout()
    fig.savefig(FIGS / "fig5_case_study.pdf", format="pdf")
    fig.savefig(FIGS / "fig5_case_study.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved fig5_case_study.{pdf,png}")


if __name__ == "__main__":
    make_fig5_case_study()
