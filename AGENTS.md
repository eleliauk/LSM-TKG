# AGENTS.md — Root Guide for Two-Tier LSM-TKG Monorepo

This repository contains both the **reproducible codebase** (`lsm_tkg/`) and the **collaborative manuscript** (`lsm_tkg_paper/`) for **Two-Tier LSM-TKG: Bounded Write-Time Working-Memory Compaction for Streaming Temporal Knowledge Graph Forecasting**.

## Where to Look First
- **Writing, translating, or editing the paper / figures / tables**: Read `lsm_tkg_paper/AGENTS.md` first (contains all frozen authoritative numbers across 5 benchmarks × 4 paradigms, scientific red lines, and co-author conventions).
- **Running experiments, modifying code, or regenerating figures**: Read `lsm_tkg/AGENTS.md` first (contains architecture map, strict $\tau < t$ anti-leakage invariants, known engineering pitfalls, and verification commands).

## Cross-Directory Contract
1. `lsm_tkg/results/` is the **single source of truth** for all empirical numbers in `lsm_tkg_paper/manuscript/`.
2. `lsm_tkg/scripts/plot_*.py` reads from `lsm_tkg/results/` and writes directly to `lsm_tkg_paper/figures/`.
3. Never commit secrets (`lsm_tkg/.env`), datasets (`lsm_tkg/data/`), third-party baselines (`lsm_tkg/baselines/`), or large reference PDFs (`lsm_tkg_paper/references_pdf/*.pdf`).
