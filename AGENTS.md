# AGENTS.md — Root Guide for DynaMem (`Score by Recency, Evict by Dynamics`) Monorepo

This repository contains both the **reproducible codebase** (`lsm_tkg/`) and the **collaborative manuscript** (`lsm_tkg_paper/`) for **DynaMem — *Score by Recency, Evict by Dynamics: Bounded Working Memory for Streaming Temporal Knowledge Graphs*** (*按近因打分，按动力学淘汰：面向流式时序知识图谱的有界工作记忆*).

## Where to Look First
- **Writing, translating, or editing the paper / figures / tables**: Read `lsm_tkg_paper/AGENTS.md` first (contains the authoritative `论文2.5-审稿免疫版-中文.md` pointer, frozen verified numbers across **6 benchmarks × 4 paradigms**, scientific red lines, and target venue strategy for KDD 2027 / SIGIR 2027).
- **Running experiments, modifying code, or regenerating figures**: Read `lsm_tkg/AGENTS.md` first (contains architecture map, strict $\tau < t$ anti-leakage invariants, `eff_mass(e, t_cur)` cold-key semantics, In-Place & Lazy $\gamma=1.05$ compaction, known engineering pitfalls, and verification commands).

## Cross-Directory Contract
1. `lsm_tkg/results/` is the **single source of truth** for all empirical numbers in `lsm_tkg_paper/manuscript/`.
2. `lsm_tkg/scripts/plot_all_v23_figures.py` reads from `lsm_tkg/results/` and writes directly to `lsm_tkg_paper/figures/`.
3. Never commit secrets (`lsm_tkg/.env`), datasets (`lsm_tkg/data/`), third-party baselines (`lsm_tkg/baselines/`), or large reference PDFs (`lsm_tkg_paper/references_pdf/*.pdf`).
