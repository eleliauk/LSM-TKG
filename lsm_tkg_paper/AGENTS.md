# AGENTS.md — Paper Writing & Collaboration Guide (`lsm_tkg_paper`)

> **Audience**: AI coding/writing assistants (Claude Code, Codex, Antigravity, Cursor) and co-authors collaborating on the **Two-Tier LSM-TKG** paper.
> **Companion Code Repo**: `../lsm_tkg/` (contains all runnable code, datasets, baselines, and verified raw JSON results).

---

## 1. Project Overview & Core Thesis

- **Title (Working)**: *Two-Tier LSM-TKG: Bounded Write-Time Working-Memory Compaction for Streaming Temporal Knowledge Graph Forecasting*
- **Target Venue**: ACL / EMNLP / CCF-A (8-page main text + unlimited references & appendix).
- **Core Problem**: Streaming TKG forecasting faces unbounded history growth $O(|E_t|)$. Naive sliding windows starve long-tail entities; global top-K pruning drops tail subjects; flat compaction destroys recent chronological trajectories; and read-time filtering incurs severe latency/token overhead.
- **Core Method (Two-Tier LSM-TKG)**: Model-agnostic **write-time** working-memory compaction with:
  1. **L0 Hot Trajectory Ring Buffer** ($W_{\text{hot}}$): preserves exact recent chronological events (with adaptive cap ratio $\alpha$: `0.35` for bursty event streams, `0.90–0.98` for state-persistent graphs).
  2. **L1 Cold Compacted SSTable**: folds duplicate `(s, r, o)` quads losslessly into $O(1)$ exponential-decay sufficient statistics `(t_last, M_fast, C_total)`.
  3. **Two-Stage Per-Subject Quota ($k_{\min}=3$) + Decoupled Eviction**: guarantees long-tail subject coverage while decoupling read-time scoring (`M_fast`) from cold-tier eviction (`C_total` on bursty event streams vs. short-decay `M_fast` on state-persistent graphs).

---

## 2. Repository Map

| Path | Purpose |
| :--- | :--- |
| `manuscript/核心Idea一页纸解读-LSM-TKG.md` | **5-Minute Co-Author & AI Onboarding Brief** (plain-language intuition, 2 core scientific insights, 5 headline results, editing red lines). |
| `manuscript/论文2.0-LSM-TKG-顶会重构版-中文.md` | **Primary Source of Truth (Paper 2.0)** — ACL 2025 / ICLR high-score restructured full Chinese manuscript (5 benchmarks, 4 paradigms, Tables 1–8, Figures 1–6). |
| `manuscript/论文初稿-LSM-TKG-中文版.md` | Draft 1.0 (preserved for diffing/reference). |
| `manuscript/CCF-A论文主架构定稿-LSM-TKG流式时序图谱分层工作记忆压缩.md` | High-level narrative & structural blueprint. |
| `manuscript/acl-core-references.bib` | Verified BibTeX entries (do NOT invent citations!). |
| `figures/fig1_architecture.{pdf,png,svg}` | Fig 1: Architecture & problem contrast. |
| `figures/fig2_pareto_scaling.{pdf,png}` | Fig 2: 563-day occupancy, 5% online ablation, P95 vs. MRR Pareto. |
| `figures/fig3_multiparadigm_ablation.{pdf,png}` | Fig 3: Cross-paradigm full test (TLogic 3 DS, RE-GCN 5 DS, Qwen2.5-7B 3 DS). |
| `figures/fig4_controls_sensitivity.{pdf,png}` | Fig 4: Static same-quota controls, RAM, $\tau$ sensitivity. |
| `figures/fig5_case_study.{pdf,png,svg}` | Fig 5: ICEWS14 real test case studies. |
| `figures/fig6_cross_domain_state_graphs.{pdf,png}` | Fig 6: YAGO & WIKI timescale calibration, tight-budget contrast, $\alpha$ sweep. |
| `reports/` | Detailed GPU experiment reports (RE-GCN 5-benchmark sidecar, Qwen2.5-7B full ICEWS14). |
| `writing_guides/` | Top-venue writing & figure checklists (ACL 2025 / ICLR). |
| `slides/` | Advisor meeting PPTs & speaker notes. |
| `references_pdf/` | Local reference PDFs (gitignored). |

---

## 3. Frozen Authoritative Numbers (NEVER Alter Without Re-Running Code)

All numbers below are verified from raw JSON outputs in `../lsm_tkg/results/`. **Never round inconsistently or copy older probe numbers.**

### A. Strict Online Fixed-Budget Replay (Table 3, 100% Full Test, 131,914 Facts)
- **ICEWS14** (13,222 facts): Raw `0.4264` (Tail `0.3543`, 373.7 µs) | 20% LSM `0.4245` vs SW `0.4040` | 5% LSM **`0.4014`** (Tail `0.2755`, 11.4 µs, **32.8×**) vs SW `0.3635`
- **ICEWS18** (49,545 facts): Raw `0.2957` (Tail `0.2311`, 1,219.5 µs) | 20% LSM `0.2950` vs SW `0.2801` | 5% LSM **`0.2842`** (Tail `0.1789`, 32.2 µs, **37.9×**) vs SW `0.2548`
- **ICEWS05-15** (69,147 facts, 563 test days): Raw `0.4756` (Tail `0.3995`, 3,013.3 µs) | 20% LSM **`0.4757`** vs SW `0.4710` | 5% LSM **`0.4743`** (Tail `0.3983`, 20.2 µs, **149.2×**) vs SW `0.4602`

### B. State-Persistent Graphs (Section 5.4 & Fig 6, Valid-Calibrated $\tau$)
- **YAGO** ($\tau=0.5$ yr, lossless `10.5%` edges, 4.4× faster, Raw/Lossless `0.9081 / 0.9080`):
  - **2% budget** ($B=3,621$): SW `0.8370` (Tail `0.7219`) | Global Decay `0.8502` (Tail `0.5445`) | CountEvict `0.7552` | **LSM Decay+Quota ($\alpha=0.98, k_{\min}=3$) `0.8936` (Tail `0.7628`)** (`+5.66%` vs SW, `+21.83%` Tail vs Global).
- **WIKI** ($\tau=1.0$ yr, lossless `4.1%` edges, 7.6× faster, Raw/Lossless `0.8279 / 0.8279`):
  - **1% budget** ($B=6,068$): SW `0.7658` (Tail `0.6006`) | Global Decay `0.7881` (Tail `0.4979`) | CountEvict `0.6704` | **LSM Decay+Quota ($\alpha=0.98, k_{\min}=3$) `0.8109` (Tail `0.5815`)** (`+4.51%` vs SW, `+8.36%` Tail vs Global).

### C. Cross-Paradigm External Validation (Section 4.3 & Fig 3)
1. **Official TLogic (Table 4, 263,828 Bidirectional Queries, 8 CPU Cores)**:
   - **ICEWS14** (`w=0`): Raw `0.4304` (1,399s) | LSM-Nat `0.4266` (418s, **3.35×**) | SW-20% `0.4015` (323s, 1,973 empty) | **LSM-20% `0.4072` (260s, 5.38×, 1,153 empty)**
   - **ICEWS18** (`w=200`): Raw 419k OOM on 62GB (paper `0.2982`) | LSM-Nat `0.2937` (3,767s) | SW-20% `0.2825` (3,412s, 4,955 empty) | **LSM-20% `0.2858` (2,820s, 17.3% faster, 3,122 empty = -37.0%)**
   - **ICEWS05-15** (`w=1000`): LSM-Nat `0.4698` (6,502s) | SW-20% `0.4690` (27,869s) | **LSM-20% `0.4697` (6,430s, 4.33× faster than SW, matches full-graph paper `0.4697`)**
2. **Official RE-GCN + LSM-TKG Sidecar Fusion (Table 5, 5 Benchmarks, 430,100 Bidirectional Queries)**:
   - **ICEWS14** ($\lambda=0.4$): `0.3929 → 0.4332` (`+4.03%` @ 20%), `0.4299` (`+3.70%` @ 5%, vs SW `+0.0037`, 95% CI `[+0.0023, +0.0052]`)
   - **ICEWS18** ($\lambda=0.3$): `0.3049 → 0.3254` (`+2.05%`, CI `[+0.0195, +0.0215]`), `0.3251` (`+2.02%` @ 20%)
   - **ICEWS05-15** ($\lambda=0.3$): `0.4432 → 0.4840` (`+4.08%`, CI `[+0.0398, +0.0418]`), `0.4840` (`+4.08%` @ 20%), `0.4835` (`+4.03%` @ 5%)
   - **YAGO** ($\lambda=0.5$): `0.8242 → 0.9057` (`+8.15%`, CI `[+0.0792, +0.0837]`), **`0.9058` (`+8.16%` @ 5.2% raw edges)**
   - **WIKI** ($\lambda=0.5$): `0.7859 → 0.8207` (`+3.49%`, CI `[+0.0340, +0.0358]`), **`0.8203` (`+3.45%` @ 2.1% raw edges, vs SW `+0.0002`, CI `[+0.0001, +0.0004]`)**
3. **Qwen2.5-7B-Instruct-AWQ (Table 7, 3 ICEWS Full Tests = 131,914 Facts, 99.99%–100% Parse Rate)**:
   - **ICEWS14**: E2E SW `0.4040` vs **LSM `0.4291` (`+0.0252`, CI `[+0.0222, +0.0282]`)** | Iso Raw `0.4283` vs **LSM `0.4313` (`+0.0030`, CI `[+0.0007, +0.0051]`)**
   - **ICEWS18**: E2E SW `0.2804` vs **LSM `0.2994` (`+0.0189`, CI `[+0.0176, +0.0203]`)** | Iso Raw `0.2973` vs **LSM `0.3004` (`+0.0031`, CI `[+0.0020, +0.0043]`)**
   - **ICEWS05-15**: E2E SW `0.4732` vs **LSM `0.4814` (`+0.0082`, CI `[+0.0071, +0.0093]`)** | Iso Raw `0.4791` vs **LSM `0.4813` (`+0.0021`, CI `[+0.0011, +0.0032]`)**

---

## 4. Scientific Integrity & Writing Red Lines

1. **Never overclaim negative results**:
   - Explicitly state that LSM-TKG is **NOT** a supervised GNN training-set filter (`0.3929 → 0.2434` due to popularity label shift); its proper integration with GNNs is inference-time sidecar fusion.
   - Explicitly state the **domain eviction duality**: `C_total` wins on bursty event streams (ICEWS) but hurts state-persistent graphs (YAGO/WIKI, `-7.3%` to `-9.2%`), where short-decay `M_fast` eviction is required.
   - Explicitly report Python dict-rebuild peak RAM alongside steady-state RAM.
2. **Never fabricate citations or numbers**: Only cite papers verified in `manuscript/acl-core-references.bib` or confirmed via web/arXiv lookup.
3. **Keep figure links relative**: Always use `../figures/<name>.png` in Markdown and `figures/<name>.pdf` in LaTeX so both co-authors can build on any OS.

---

## 5. Next Writing Milestones (For Co-Authors & AI Assistants)

- [ ] Translate `manuscript/论文初稿-LSM-TKG-中文版.md` into publication-ready **ACL 2025/2026 LaTeX** (`latex/main.tex`, strictly 8 pages main body + Appendix).
- [ ] Move full YAGO/WIKI tables, sensitivity sweeps, and extended case studies into Appendix.
- [ ] Sync any new edits via feature branches / PRs (`git pull --rebase` before pushing).
