"""
Handcrafted SIGIR / ACL / KDD-grade Visual Architecture Diagram for Two-Tier LSM-TKG (Figure 1),
inspired by RE-GCN (SIGIR'21) and TLogic (AAAI'22):
  - Visual 3D-stacked streaming TKG snapshot cards with colored entity/relation graphs
  - Visual L0 Hot Trajectory chronological graph sequence (W_hot = 14d)
  - Visual L1 Cold Compacted SSTable (collapsed weighted graph + Per-Subject Quota + Decoupled CountEvict)
  - Visual Downstream Read Interfaces (TLogic rules, RE-GCN sidecar fusion gate, LLM adaptive L0+L1 token strip)
Outputs: /Users/shanyujia/code/thesis/figures/fig1_architecture.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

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
FIGS.mkdir(parents=True, exist_ok=True)

# Refined academic palette
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_LIGHT_BG = "#F1F5F9"
C_PANEL_BG = "#E2E8F0"
C_BLUE = "#1D4ED8"
C_BLUE_LT = "#DBEAFE"
C_TEAL = "#0F766E"
C_TEAL_LT = "#CCFBF1"
C_AMBER = "#D97706"
C_AMBER_LT = "#FEF3C7"
C_RED = "#DC2626"
C_RED_LT = "#FEE2E2"
C_PURPLE = "#6D28D9"
C_PURPLE_LT = "#EDE9FE"


def draw_mini_graph(ax, cx, cy, scale, nodes_rel, edges, node_r=0.14, lw=1.4, alpha=1.0, dashed_edges=()):
    """Draw a clean visual TKG subgraph with colored directed edges and crisp circular nodes."""
    coords = [(cx + dx * scale, cy + dy * scale) for dx, dy in nodes_rel]
    for (u, v, col, rad, width_mul) in edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        # Shorten start/end by node_r
        ang = np.arctan2(y2 - y1, x2 - x1)
        sx, sy = x1 + node_r * np.cos(ang), y1 + node_r * np.sin(ang)
        ex, ey = x2 - node_r * np.cos(ang), y2 - node_r * np.sin(ang)
        arr = FancyArrowPatch(
            (sx, sy), (ex, ey),
            arrowstyle="-|>", mutation_scale=9,
            color=col, linewidth=lw * width_mul, alpha=alpha,
            connectionstyle=f"arc3,rad={rad}", zorder=6
        )
        ax.add_patch(arr)

    for (u, v, col, rad) in dashed_edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ang = np.arctan2(y2 - y1, x2 - x1)
        sx, sy = x1 + node_r * np.cos(ang), y1 + node_r * np.sin(ang)
        ex, ey = x2 - node_r * np.cos(ang), y2 - node_r * np.sin(ang)
        arr = FancyArrowPatch(
            (sx, sy), (ex, ey),
            arrowstyle="-|>", mutation_scale=8,
            color=col, linewidth=1.0, linestyle="--", alpha=0.55,
            connectionstyle=f"arc3,rad={rad}", zorder=5
        )
        ax.add_patch(arr)

    for i, (nx, ny) in enumerate(coords):
        fc = "#FFFFFF" if i < 3 else "#F8FAFC"
        ec = C_NAVY if i < 3 else C_SLATE
        c = Circle((nx, ny), node_r, facecolor=fc, edgecolor=ec, linewidth=1.3, alpha=alpha, zorder=7)
        ax.add_patch(c)
        ax.text(nx, ny, f"$e_{i+1}$", ha="center", va="center", fontsize=7.0, color=ec, fontweight="bold", zorder=8)


def draw_skewed_snapshot(ax, x0, y0, w, h, skew_y=0.35, fc="#FFFFFF", ec=C_NAVY, lw=1.2, zorder=2):
    """Draw a 3D-perspective parallelogram snapshot card like RE-GCN Figure 1."""
    pts = [
        (x0, y0),
        (x0 + w, y0 + skew_y),
        (x0 + w, y0 + h + skew_y),
        (x0, y0 + h),
    ]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    return pts


def draw_arrow(ax, x1, y1, x2, y2, col=C_NAVY, lw=1.6, rad=0.0, style="-|>", ms=12, ls="-", zorder=9):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=ms,
        color=col, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(a)


def make_fig1_pro() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 5.8))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # =========================================================================
    # SECTION 1 (LEFT): Unbounded Streaming TKG Snapshots (3D stacked cards)
    # =========================================================================
    ax.text(1.35, 5.45, "Streaming TKG", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_NAVY)
    ax.text(1.35, 5.16, r"Unbounded Event Stream $\mathcal{G}_1, \dots, \mathcal{G}_t$",
            ha="center", va="center", fontsize=8.3, color=C_SLATE)

    # Stacked 3D snapshot cards (oldest in back, newest in front)
    card_specs = [
        (0.22, 2.30, "#F8FAFC", "#94A3B8", r"$\mathcal{G}_1$"),
        (0.54, 2.18, "#F8FAFC", "#64748B", r"$\mathcal{G}_{t-k}$"),
        (0.86, 2.06, "#FFFFFF", "#334155", r"$\mathcal{G}_{t-2}$"),
        (1.18, 1.94, "#FFFFFF", C_NAVY,    r"$\mathcal{G}_{t-1}$"),
    ]
    for idx, (cx0, cy0, fc, ec, lbl) in enumerate(card_specs):
        draw_skewed_snapshot(ax, cx0, cy0, 1.38, 2.25, skew_y=0.38, fc=fc, ec=ec, lw=1.25, zorder=2 + idx)
        ax.text(cx0 + 0.16, cy0 + 0.14, lbl, ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=ec, zorder=10)

    # Draw concrete graph on the front card G_{t-1}
    front_nodes = [(-0.42, 0.55), (0.38, 0.72), (0.42, -0.35), (-0.36, -0.45)]
    front_edges = [
        (0, 1, C_RED, 0.15, 1.1),
        (1, 2, C_TEAL, 0.12, 1.1),
        (0, 2, C_BLUE, -0.15, 1.1),
        (2, 3, C_AMBER, 0.12, 1.0),
        (3, 0, C_RED, 0.15, 0.9),
    ]
    draw_mini_graph(ax, 1.88, 3.22, 0.88, front_nodes, front_edges, node_r=0.145, lw=1.4)

    # Redundancy callout under streaming TKG
    warn_box = FancyBboxPatch(
        (0.18, 0.35), 2.40, 1.25,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=C_RED_LT, edgecolor="#F87171", linewidth=1.1, linestyle="--", zorder=2
    )
    ax.add_patch(warn_box)
    ax.text(1.38, 1.44, "Read Amplification Bottleneck", ha="center", va="top",
            fontsize=8.3, fontweight="bold", color="#991B1B", zorder=3)
    ax.text(1.38, 0.84,
            r"• Graph grows $O(|E_t|)$ unboundedly" + "\n"
            r"• Repeated $(s,r,o)$ scanned per query" + "\n"
            r"• TLogic: 1,399s  |  LLM: 1,012 tok",
            ha="center", va="center", fontsize=7.4, color="#7F1D1D", linespacing=1.35, zorder=3)

    # =========================================================================
    # SECTION 2 (CENTER): Two-Tier LSM-TKG Engine (Large shaded rounded container)
    # =========================================================================
    engine_bg = FancyBboxPatch(
        (2.92, 0.22), 6.95, 5.38,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.3, zorder=1
    )
    ax.add_patch(engine_bg)
    ax.text(6.40, 5.42, "Two-Tier LSM-TKG  (Write-Time Bounded Working Memory)",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_NAVY, zorder=3)

    # Wide hollow block-style arrow from Streaming TKG into Engine
    draw_arrow(ax, 2.58, 3.45, 3.05, 4.25, col=C_AMBER, lw=2.2, ms=14)
    draw_arrow(ax, 2.58, 2.85, 3.05, 1.85, col=C_BLUE, lw=2.2, ms=14)
    ax.text(2.74, 4.02, r"$O(1)$", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_AMBER)
    ax.text(2.74, 2.22, r"$O(1)$", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_BLUE)

    # --- TOP TIER: L0 Hot Trajectory Log ---
    l0_bg = FancyBboxPatch(
        (3.14, 3.48), 6.50, 1.66,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#FFFBEB", edgecolor=C_AMBER, linewidth=1.4, zorder=2
    )
    ax.add_patch(l0_bg)
    ax.text(3.32, 4.98, r"Tier L0: Hot Trajectory Log  ($W_{\mathrm{hot}} = 14\mathrm{d}$, 0.5%–5.0% raw edges)",
            ha="left", va="top", fontsize=9.0, fontweight="bold", color="#92400E", zorder=4)

    # Timeline arrow across L0
    draw_arrow(ax, 3.35, 3.74, 9.42, 3.74, col=C_AMBER, lw=1.4, ms=11, zorder=4)
    ax.text(9.40, 3.57, "Exact Causal Order", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E", zorder=4)

    # 3 concrete mini-event cards along the L0 timeline (with real visual nodes & arrows!)
    l0_events = [
        (3.40, r"$t - 9\mathrm{d}$", "e1", "Consult", "e2", C_BLUE),
        (5.45, r"$t - 3\mathrm{d}$", "e1", "Accuse", "e3", C_RED),
        (7.50, r"$t - 1\mathrm{d}$", "e3", "Sanction", "e1", C_TEAL),
    ]
    for ex, t_lbl, u_lbl, rel_lbl, v_lbl, ecol in l0_events:
        eb = FancyBboxPatch(
            (ex, 3.92), 1.80, 0.72,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#FFFFFF", edgecolor=ecol, linewidth=1.2, zorder=5
        )
        ax.add_patch(eb)
        ax.text(ex + 0.90, 4.58, t_lbl, ha="center", va="top", fontsize=7.4, fontweight="bold", color=ecol, zorder=6)
        # Mini circular nodes + directed labeled arrow
        ax.add_patch(Circle((ex + 0.28, 4.16), 0.13, facecolor="#F8FAFC", edgecolor=C_NAVY, lw=1.1, zorder=6))
        ax.text(ex + 0.28, 4.16, f"${u_lbl[0]}_{u_lbl[1]}$", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_NAVY, zorder=7)
        ax.add_patch(Circle((ex + 1.52, 4.16), 0.13, facecolor="#F8FAFC", edgecolor=C_NAVY, lw=1.1, zorder=6))
        ax.text(ex + 1.52, 4.16, f"${v_lbl[0]}_{v_lbl[1]}$", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_NAVY, zorder=7)
        draw_arrow(ax, ex + 0.43, 4.16, ex + 1.37, 4.16, col=ecol, lw=1.3, ms=9, zorder=6)
        ax.text(ex + 0.90, 4.23, rel_lbl, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=ecol, zorder=7)
        # Timeline tick dot
        ax.add_patch(Circle((ex + 0.90, 3.74), 0.055, facecolor=ecol, edgecolor="#FFFFFF", lw=0.8, zorder=7))

    # --- FLUSH ARROW L0 -> L1 ---
    draw_arrow(ax, 5.20, 3.44, 5.20, 3.04, col=C_TEAL, lw=2.2, ms=14)
    flush_pill = FancyBboxPatch(
        (5.36, 3.10), 3.15, 0.28,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=C_TEAL_LT, edgecolor=C_TEAL, linewidth=0.9, zorder=5
    )
    ax.add_patch(flush_pill)
    ax.text(6.93, 3.24, r"Write-Time $O(1)$ Flush  (112K–159K e/s)",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_TEAL, zorder=6)

    # --- BOTTOM TIER: L1 Cold Compacted SSTable ---
    l1_bg = FancyBboxPatch(
        (3.14, 0.40), 6.50, 2.58,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#EFF6FF", edgecolor=C_BLUE, linewidth=1.4, zorder=2
    )
    ax.add_patch(l1_bg)
    ax.text(3.32, 2.86, r"Tier L1: Cold Compacted SSTable  (Lossless Stats + Bounded Pruning)",
            ha="left", va="top", fontsize=8.8, fontweight="bold", color="#1E3A8A", zorder=4)

    # Sub-block L1-Left: Compacted Weighted Graph (visual!)
    l1_left = FancyBboxPatch(
        (3.30, 0.56), 3.05, 2.02,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FFFFFF", edgecolor="#93C5FD", linewidth=1.1, zorder=3
    )
    ax.add_patch(l1_left)
    ax.text(4.82, 2.48, "1. Lossless Exponential-Decay Folding", ha="center", va="top",
            fontsize=7.9, fontweight="bold", color=C_BLUE, zorder=4)

    # Draw compacted graph inside L1-Left (thick weighted edges + pruned dashed noise edge)
    l1_nodes = [(-0.78, 0.25), (0.68, 0.35), (0.62, -0.45), (-0.75, -0.45)]
    l1_edges = [
        (0, 1, C_BLUE, 0.14, 2.2),   # High mass structural edge
        (0, 2, C_TEAL, -0.10, 1.8),  # Medium mass edge
        (2, 3, C_AMBER, 0.12, 1.3),  # Tail subject floor edge
    ]
    l1_pruned = [(1, 3, C_RED, 0.16)]  # One-off noise edge evicted
    draw_mini_graph(ax, 4.82, 1.56, 0.85, l1_nodes, l1_edges, node_r=0.14, lw=1.3, dashed_edges=l1_pruned)
    ax.text(4.82, 1.98, r"$(t_{\mathrm{last}}, M, C)$", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=C_BLUE, zorder=9)
    ax.text(4.72, 1.48, r"$\times$ pruned", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_RED, zorder=9)

    # Formula pill at bottom of L1-Left
    f_pill = FancyBboxPatch(
        (3.40, 0.64), 2.85, 0.36,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor=C_BLUE_LT, edgecolor=C_BLUE, linewidth=0.8, zorder=5
    )
    ax.add_patch(f_pill)
    ax.text(4.82, 0.82, r"$M \leftarrow M \cdot e^{-\Delta t / \tau} + 1,\;\; C \leftarrow C + 1$",
            ha="center", va="center", fontsize=8.0, color="#1E3A8A", zorder=6)

    # Sub-block L1-Right: Visual Per-Subject Quota + Decoupled CountEvict
    l1_right = FancyBboxPatch(
        (6.50, 0.56), 2.98, 2.02,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FFFFFF", edgecolor="#5EEAD4", linewidth=1.1, zorder=3
    )
    ax.add_patch(l1_right)
    ax.text(7.99, 2.48, "2. Per-Subject Quota & CountEvict", ha="center", va="top",
            fontsize=7.9, fontweight="bold", color=C_TEAL, zorder=4)

    # Visual mini bar chart showing Hub vs Mid vs Long-Tail subjects with k_min floor line!
    bar_x0 = 6.72
    bar_y0 = 1.24
    subj_bars = [
        ("Hub", 0.78, 0.48, C_BLUE),
        ("Mid", 0.56, 0.40, C_BLUE),
        ("Tail 1", 0.26, 0.26, C_TEAL),
        ("Tail 2", 0.21, 0.21, C_TEAL),
    ]
    for bi, (slbl, raw_h, kept_h, bcol) in enumerate(subj_bars):
        bx = bar_x0 + bi * 0.64
        # Faded evicted top
        ax.add_patch(Rectangle((bx, bar_y0), 0.42, raw_h, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.7, ls="--", zorder=4))
        # Kept solid bottom
        ax.add_patch(Rectangle((bx, bar_y0), 0.42, kept_h, facecolor=bcol, edgecolor=C_NAVY, lw=0.7, alpha=0.88, zorder=5))
        ax.text(bx + 0.21, bar_y0 - 0.05, slbl, ha="center", va="top", fontsize=6.7, color=C_SLATE, zorder=6)

    # Horizontal floor line k_min
    ax.plot([bar_x0 - 0.06, bar_x0 + 2.52], [bar_y0 + 0.24, bar_y0 + 0.24], color=C_RED, ls="--", lw=1.1, zorder=7)
    ax.text(bar_x0 + 2.50, bar_y0 + 0.28, r"$k_{\min}$ floor", ha="right", va="bottom",
            fontsize=6.9, fontweight="bold", color=C_RED, zorder=8)
    ax.text(7.99, 2.24, "100% subject coverage (vs. 45% SW)", ha="center", va="top",
            fontsize=6.9, color=C_SLATE, zorder=6)

    # Decoupled badge at bottom of L1-Right
    d_pill = FancyBboxPatch(
        (6.60, 0.64), 2.78, 0.36,
        boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor=C_TEAL_LT, edgecolor=C_TEAL, linewidth=0.8, zorder=5
    )
    ax.add_patch(d_pill)
    ax.text(7.99, 0.82, r"Score: $M_{\mathrm{fast}}$ (recency)  |  Evict: $C_{\mathrm{total}}$",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#115E59", zorder=6)

    # =========================================================================
    # SECTION 3 (RIGHT): Unified Downstream Read Interfaces (Visual Blocks!)
    # =========================================================================
    ax.text(12.05, 5.45, "Model-Agnostic Downstream", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=C_NAVY)
    ax.text(12.05, 5.16, "Zero Architecture Rewrites  |  RAM -49% to -82%",
            ha="center", va="center", fontsize=8.0, color=C_TEAL, fontweight="bold")

    # 1. Statistical + TLogic Block (with mini proportional wall-clock bar!)
    b1 = FancyBboxPatch((10.35, 3.82), 3.45, 1.12, boxstyle="round,pad=0.05,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor=C_BLUE, linewidth=1.3, zorder=3)
    ax.add_patch(b1)
    ax.text(10.50, 4.86, "1. Rules (TLogic) & Statistical", ha="left", va="top",
            fontsize=8.2, fontweight="bold", color=C_BLUE, zorder=4)
    # Mini horizontal speedup comparison bar (1399s vs 260s)
    ax.add_patch(Rectangle((10.52, 4.42), 2.15, 0.16, facecolor="#CBD5E1", edgecolor=C_SLATE, lw=0.6, zorder=5))
    ax.text(12.74, 4.50, "Raw 1,399s", ha="left", va="center", fontsize=6.6, color=C_SLATE, zorder=6)
    ax.add_patch(Rectangle((10.52, 4.20), 0.40, 0.16, facecolor=C_TEAL, edgecolor=C_NAVY, lw=0.6, zorder=5))
    ax.text(10.98, 4.28, "LSM 260s (5.38x!)", ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_TEAL, zorder=6)
    ax.add_patch(FancyBboxPatch((10.52, 3.88), 3.12, 0.24, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=C_BLUE_LT, edgecolor=C_BLUE, lw=0.7, zorder=5))
    ax.text(12.08, 4.00, "Statistical: 20.6x P95 (05-15), 99.9% MRR", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#1E3A8A", zorder=6)

    # 2. RE-GCN Sidecar Fusion Block (visual fusion gate!)
    b2 = FancyBboxPatch((10.35, 2.22), 3.45, 1.34, boxstyle="round,pad=0.05,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor=C_PURPLE, linewidth=1.3, zorder=3)
    ax.add_patch(b2)
    ax.text(10.50, 3.46, "2. Evolving GNN Sidecar (RE-GCN)", ha="left", va="top",
            fontsize=8.2, fontweight="bold", color=C_PURPLE, zorder=4)
    # Mini visual gate: [RE-GCN H=3] + (x) + [L1 20%] -> 0.4330
    ax.add_patch(FancyBboxPatch((10.52, 2.74), 1.05, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=C_PURPLE_LT, edgecolor=C_PURPLE, lw=0.9, zorder=5))
    ax.text(11.04, 2.94, "RE-GCN\n(H=3d)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_PURPLE, zorder=6)
    ax.add_patch(Circle((11.92, 2.94), 0.14, facecolor="#FFFFFF", edgecolor=C_NAVY, lw=1.1, zorder=5))
    ax.text(11.92, 2.94, r"$\oplus$", ha="center", va="center", fontsize=9.5, color=C_NAVY, zorder=6)
    ax.add_patch(FancyBboxPatch((12.24, 2.74), 1.40, 0.40, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=C_TEAL_LT, edgecolor=C_TEAL, lw=0.9, zorder=5))
    ax.text(12.94, 2.94, "0.3929 -> 0.4330\n(+4.01% MRR!)", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_TEAL, zorder=6)
    draw_arrow(ax, 11.59, 2.94, 11.77, 2.94, col=C_NAVY, lw=1.1, ms=8)
    draw_arrow(ax, 12.07, 2.94, 12.22, 2.94, col=C_TEAL, lw=1.1, ms=8)
    ax.text(12.08, 2.40, r"Zero-retraining fusion: $(1-\lambda)\mathbf{p}_{\mathrm{GNN}} + \lambda\mathbf{p}_{\mathrm{LSM}}$",
            ha="center", va="center", fontsize=7.1, color=C_SLATE, zorder=5)

    # 3. LLM Adaptive L0+L1 Slot Block (proportional Raw vs LSM token bars!)
    b3 = FancyBboxPatch((10.35, 0.34), 3.45, 1.62, boxstyle="round,pad=0.05,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor=C_AMBER, linewidth=1.3, zorder=3)
    ax.add_patch(b3)
    ax.text(10.50, 1.88, "3. LLM Reranking (Qwen2.5-7B / DS)", ha="left", va="top",
            fontsize=8.2, fontweight="bold", color="#B45309", zorder=4)
    # Proportional Raw-40 bar (1,012 tok -> width 3.12)
    ax.add_patch(Rectangle((10.52, 1.42), 3.12, 0.22, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.7, zorder=5))
    ax.text(12.08, 1.53, "Raw-40 Context: 1,012 tok (23.0 q/s)", ha="center", va="center",
            fontsize=6.6, color=C_SLATE, zorder=6)
    # Proportional Two-Tier bar (722 tok -> width 2.22 = 71.4% of 3.12!)
    ax.add_patch(Rectangle((10.52, 1.06), 0.78, 0.28, facecolor=C_AMBER_LT, edgecolor=C_AMBER, lw=0.9, zorder=5))
    ax.text(10.91, 1.20, "L0 (<=8)", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#92400E", zorder=6)
    ax.add_patch(Rectangle((11.32, 1.06), 1.42, 0.28, facecolor=C_BLUE_LT, edgecolor=C_BLUE, lw=0.9, zorder=5))
    ax.text(12.03, 1.20, "L1 (18-|L0|)", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1E3A8A", zorder=6)
    ax.text(12.82, 1.20, "-28.6%", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_TEAL, zorder=6)

    # Metric pills at bottom of LLM block
    for px, ptxt, pfc, pec in [
        (10.52, "13.2K Full Test", C_AMBER_LT, "#B45309"),
        (12.16, "1.50x vLLM QPS", C_TEAL_LT, C_TEAL),
    ]:
        ax.add_patch(FancyBboxPatch((px, 0.46), 1.48, 0.34, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor=pfc, edgecolor=pec, lw=0.8, zorder=5))
        ax.text(px + 0.74, 0.63, ptxt, ha="center", va="center", fontsize=7.0, fontweight="bold", color=pec, zorder=6)

    # Connecting arrows from L0 / L1 out to the 3 downstream paradigms
    draw_arrow(ax, 9.66, 2.35, 10.30, 4.30, col=C_BLUE, lw=1.6, rad=-0.08)
    draw_arrow(ax, 9.66, 1.85, 10.30, 2.90, col=C_PURPLE, lw=1.6, rad=0.0)
    draw_arrow(ax, 9.66, 4.20, 10.30, 1.45, col=C_AMBER, lw=1.5, rad=0.14)
    draw_arrow(ax, 9.66, 1.25, 10.30, 1.05, col=C_BLUE, lw=1.5, rad=0.0)

    fig.savefig(FIGS / "fig1_architecture.pdf", format="pdf")
    fig.savefig(FIGS / "fig1_architecture.png", format="png", dpi=300)
    plt.close(fig)
    print("Saved upgraded RE-GCN-style fig1_architecture.{pdf,png}")


if __name__ == "__main__":
    make_fig1_pro()
