# AGENTS.md — Code & Reproducible Experiments Guide (`lsm_tkg`)

> **Audience**: AI coding agents (Claude Code, Codex, Antigravity, Cursor) and researchers reproducing or extending **Two-Tier LSM-TKG**.
> **Companion Paper Repo**: `../lsm_tkg_paper/` (manuscript, figures, writing guides, BibTeX).

---

## 1. Architecture & Codebase Map

```text
lsm_tkg/
├── core/                           # Core library (zero heavy dependencies)
│   ├── data_loader.py              # Strict causal loader (ICEWS14/18/05-15, YAGO, WIKI)
│   ├── evaluator.py                # Time-aware filtered ranking & summary metrics
│   ├── fast_backbone.py            # O(deg) RecencyBackbone (exponential-decay recurrence)
│   ├── llm_client.py               # OpenAI-compatible / vLLM HTTP client
│   └── llm_utils.py                # Closed-set JSON reranking parser
├── experiments/
│   ├── online_replay/              # CPU strict online bounded replay & ablations
│   ├── tlogic/                     # Unmodified official TLogic (AAAI'22) wrapper
│   ├── regcn/                      # Unmodified official RE-GCN (SIGIR'21) sidecar fusion
│   └── llm/                        # vLLM Qwen2.5-7B-Instruct full-test evaluation
├── scripts/                        # Publication-grade figure scripts -> ../lsm_tkg_paper/figures/
├── results/                        # Authoritative JSON outputs (online_replay, tlogic, regcn, llm)
├── data/                           # Datasets (gitignored)
└── baselines/                      # Official RE-GCN & TLogic repos (gitignored)
```

---

## 2. Non-Negotiable Scientific & Engineering Invariants

1. **Strict Causal Streaming ($\tau < t$)**:
   - Every test step $t$ MUST score all queries using ONLY history strictly prior to $t$, then ingest step $t$'s ground-truth facts, and immediately enforce budget cap $B$ before step $t+1$.
   - Never tune hyperparameters ($\tau$, fusion weight $\lambda$, $\alpha$) on `test` — ALWAYS tune strictly on `valid` and freeze before touching `test`.
2. **Domain-Specific Configuration**:
   - **Bursty Event Streams (`ICEWS14`, `ICEWS18`, `ICEWS05-15`, 1 step = 1 day)**: `tau_sr=30.0`, `tau_s=20.0`, `hot_window=14`, `hot_cap_ratio=0.35`, `min_per_subj=3`, `evict_mode="count"` (`C_total`).
   - **State-Persistent Graphs (`YAGO`, `WIKI`, 1 step = 1 year)**: valid-calibrated `tau_sr=0.5` (YAGO) / `1.0` (WIKI), `hot_window=1`, `hot_cap_ratio=0.90–0.98`, `min_per_subj=3`, `evict_mode="decay"` (`M_fast`).
3. **Zero-Modification Official Baselines**:
   - Never alter official `Lee-zix/RE-GCN` model architecture or `utils.get_total_rank`, and never alter official `TLogic` (`learn.py`, `apply.py`, `evaluate.py`).
4. **Statistical Rigor**:
   - All key comparisons must report 1,000-resample Paired Bootstrap 95% CIs on 100% full test sets (no subsampling).

---

## 3. Known Engineering Pitfalls (Save Yourself Hours!)

- **RE-GCN Sidecar on Large Graphs (`ICEWS18`, 23,033 entities)**: NEVER cache all days' dense `(N, num_nodes)` float32 score matrices in CPU RAM (~20 GB OOM!). Always use the day-by-day streaming loop in `experiments/regcn/eval_regcn_sidecar_icews.py` (< 0.5 GB peak RAM).
- **Official TLogic `Grapher` KeyError**: `icews18/entity2id.json` contains keys with trailing spaces (e.g., `'Găgăuzia '`). When writing compacted `train.txt` / `valid.txt` for TLogic, ALWAYS read raw keys directly from `entity2id.json` / `relation2id.json` WITHOUT `.strip()`.
- **Official TLogic Windows & RAM**: Follow official `TLogic/mycode/run.txt` windows: `ICEWS14` `-w 0`, `ICEWS18` `-w 200`, `ICEWS05-15` `-w 1000`. Note that `ICEWS18` raw 419k edges OOMs on 62 GiB RAM under multi-process `apply.py`; use `--skip-raw` with `--procs 6..8` for compacted variants.
- **Long Remote GPU/CPU Runs**: Always launch with `nohup ... > log 2>&1 < /dev/null &` so SSH disconnects never kill training or vLLM inference. `eval_vllm_acl_controls.py` automatically checkpoints per-query JSONL files for crash-safe resumption.

---

## 4. Verification Commands

```bash
# 1. Syntax check all Python files
python3 -m py_compile core/*.py experiments/*/*.py scripts/*.py

# 2. Core & online replay import smoke test
PYTHONPATH=.:core:experiments/online_replay \
  python3 -c "import core, eval_icews_online_replay, eval_wiki_yago_online_replay; print('OK')"

# 3. Regenerate Figures 3 & 6 directly from verified results/ JSONs -> ../lsm_tkg_paper/figures/
python3 scripts/plot_fig3_and_fig6_cross.py
```
