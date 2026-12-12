# AGENTS.md — Code & Reproducible Experiments Guide (`lsm_tkg`)

> **Audience**: AI coding agents (Claude Code, Codex, Antigravity, Cursor) and researchers reproducing or extending **DynaMem** (*Score by Recency, Evict by Dynamics*).
> **Companion Paper Repo**: `../lsm_tkg_paper/` (authoritative manuscript `论文2.5-审稿免疫版-中文.md`, figures, writing guides, BibTeX).

---

## 1. Architecture & Codebase Map

```text
lsm_tkg/
├── core/                           # Core library (zero heavy dependencies)
│   ├── data_loader.py              # Strict causal loader (ICEWS14/18/05-15, YAGO, WIKI, GDELT)
│   ├── evaluator.py                # Time-aware filtered ranking & summary metrics
│   ├── fast_backbone.py            # O(deg) RecencyBackbone (exponential-decay recurrence)
│   ├── llm_client.py               # OpenAI-compatible / vLLM HTTP client
│   └── llm_utils.py                # Closed-set JSON reranking parser
├── experiments/
│   ├── online_replay/              # Full-lifecycle bounded replay, modern caches, GDELT,
│   │                               # in-place & lazy (gamma=1.05) compaction, Simple-1Slot,
│   │                               # Day-Block Bootstrap (eval_v23_*, eval_v24_*, eval_v25_*)
│   ├── tlogic/                     # Unmodified official TLogic (AAAI'22) + Dedup-SW wrapper
│   ├── regcn/                      # Unmodified official RE-GCN (SIGIR'21) sidecar fusion
│   └── llm/                        # vLLM Qwen2.5-7B-Instruct full-test evaluation
├── scripts/
│   └── plot_all_v23_figures.py     # Unified publication figure generator -> ../lsm_tkg_paper/figures/
├── results/                        # Authoritative JSON outputs (online_replay, tlogic, regcn, llm)
├── data/                           # Datasets (gitignored)
└── baselines/                      # Official RE-GCN & TLogic repos (gitignored)
```

---

## 2. Non-Negotiable Scientific & Engineering Invariants

1. **Strict Causal Streaming ($\tau < t$)**:
   - Every test step $t$ MUST score all queries using ONLY history strictly prior to $t$, then ingest step $t$'s ground-truth facts (`O(1)` sufficient-statistics update), and enforce compaction when $|L_1| > \lfloor \gamma B \rfloor$ ($\gamma=1.0$ strict per-step or $\gamma=1.05$ high-watermark lazy).
   - Never tune hyperparameters ($\tau$, $\lambda$, $\alpha$, `cold_key`) on `test` — ALWAYS calibrate strictly on `train → valid` and freeze before full-lifecycle replay.
2. **Exact Cold-Key Sorting Semantics**:
   - `cold_key="decay"` MUST sort by common current-time effective decayed mass `eff_mass(e, t_cur) = e.M_fast * exp(-(t_cur - e.t_last) / tau)` (NEVER raw stored `e.M_fast`).
   - Auxiliary co-occurrence indices `(s, o)` and `(o, s)` synchronize `cold_key` with the primary index while maintaining fixed `alpha_aux=0.35, k_min_aux=3`.
   - During statistical & cache replay, `L0_buf` is disabled so DynaMem and all cache baselines strictly share $3B$.
3. **Two-Step Zero-Leakage Calibration**:
   - Step 1: Valid $\rho_1 > 0.5$ separates State-Persistent (`YAGO 0.840`, `WIKI 0.886` → $\alpha=0.98$, `eff_mass`) vs. Bursty Event Stream (`ICEWS 0.113–0.132`, `GDELT 0.025` → $\alpha=0.35$).
   - Step 2: Inside event streams ($\rho_1 \le 0.5$), `ValidMRR_B(k)` over `{C_total, eff_mass}` selects `C_total` on ICEWS14/18/05-15 and `eff_mass` on GDELT.
   - Dimensionless hot window: $W_{\text{hot}} = \max(1, \lfloor 0.5\tau_{sr}\rfloor)$.
4. **Zero-Modification Official Baselines & Statistical Rigor**:
   - Never alter official `RE-GCN` or `TLogic` code.
   - Always compute point estimates, 1,000-resample query-level Paired Bootstrap 95% CIs, and Day-Block Bootstrap 95% CIs from the **exact same pair of runs**.

---

## 3. Known Engineering Pitfalls

- **RE-GCN Sidecar on Large Graphs (`ICEWS18`, 23,033 entities)**: NEVER cache all days' dense `(N, num_nodes)` float32 score matrices in CPU RAM (~20 GB OOM!). Always use the day-by-day streaming loop (< 0.5 GB peak RAM).
- **Official TLogic `Grapher` KeyError**: `icews18/entity2id.json` contains keys with trailing spaces (e.g., `'Găgăuzia '`). Always preserve raw keys WITHOUT `.strip()`.
- **Official TLogic Windows & RAM**: `ICEWS14` `-w 0`, `ICEWS18` `-w 200`, `ICEWS05-15` `-w 1000`. Raw 419k-edge `ICEWS18` OOMs on 62 GiB RAM under multi-process `apply.py`.
- **Remote Server Storage**: On RTX 4090 server `10.102.64.211`, store all code/data/venvs strictly under `/data/syjdata/`, NEVER `/home/syj`. Never use `pkill -f <scriptname>` inside SSH commands (matches the SSH subshell).

---

## 4. Verification Commands

```bash
# 1. Syntax check all Python files
python3 -m py_compile core/*.py experiments/*/*.py scripts/*.py

# 2. Regenerate all publication figures (Figs 2, 3, 4, 6) from verified results/ JSONs
python3 scripts/plot_all_v23_figures.py
```
