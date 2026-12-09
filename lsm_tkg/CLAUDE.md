# CLAUDE.md — Code & Experiments Repo (`lsm_tkg`)

@AGENTS.md

## Quick Rules for Claude Code / AI Coding Assistants
1. Read `AGENTS.md` before modifying any experiment or core module.
2. Preserve strict $\tau < t$ causality, valid-only hyperparameter tuning, and unmodified official `RE-GCN` / `TLogic` evaluation logic.
3. Never commit `.env`, `data/`, `baselines/`, or `.jsonl` caches (all covered by `.gitignore`).
4. After any code change, run `python3 -m py_compile core/*.py experiments/*/*.py scripts/*.py` and verify figure scripts still run cleanly.
