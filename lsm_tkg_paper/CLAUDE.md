# CLAUDE.md — Paper Writing Repo (`lsm_tkg_paper`)

@AGENTS.md

## Quick Rules for Claude Code / AI Writing Assistants
1. **Source of Truth**: Always read `AGENTS.md` and `manuscript/论文初稿-LSM-TKG-中文版.md` before editing or translating any section.
2. **Zero Number Drift**: Never invent, approximate, or copy legacy probe numbers. Every metric must match `AGENTS.md` Section 3 (sourced from `../lsm_tkg/results/`).
3. **Honest Boundaries**: Keep both negative/boundary findings intact (GNN training-set filter failure `0.2434`; event-stream `C_total` vs. state-graph `M_fast` eviction duality).
4. **Co-Author Hygiene**: Use relative paths (`../figures/...`) and never commit LaTeX build artifacts (`.aux`, `.log`, `.bbl`, `.fls`, `.synctex.gz`) or large reference PDFs.
