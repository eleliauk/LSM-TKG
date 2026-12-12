# AGENTS.md — Paper Writing & Collaboration Guide (`lsm_tkg_paper`)

> **Audience**: AI coding/writing assistants (Claude Code, Codex, Antigravity, Cursor) and co-authors collaborating on **DynaMem** (*Score by Recency, Evict by Dynamics*).
> **Companion Code Repo**: `../lsm_tkg/` (contains all runnable code, datasets, baselines, and verified raw JSON results).

---

## 1. Project Overview & Core Thesis

- **Title (Finalized)**:
  - **English**: *Score by Recency, Evict by Dynamics: Bounded Working Memory for Streaming Temporal Knowledge Graphs*
  - **Chinese**: *按近因打分，按动力学淘汰：面向流式时序知识图谱的有界工作记忆*
- **Method Name**: **`DynaMem`** (*Dynamics-Adaptive Working Memory*; avoids misleading disk-database `LSM / SSTable` terminology while acknowledging LSM-Tree write-time compaction as inspiration).
- **Target Venue**: **KDD 2027 Cycle 2** (Abstract Jan 18 / Paper Jan 25, 2027, ACM `sigconf` 9-page main body + appendix) or **SIGIR 2027** (Abstract Jan 14 / Paper Jan 21, 2027, ACM `sigconf`).
- **Core Thesis**: In bounded streaming TKGs ($\tau < t$), read-time scoring and write-time cold-tier eviction serve distinct statistical roles: read-time scoring requires fast recency decay (`eff_mass`), whereas write-time cold-tier retention must adapt to graph dynamics (`C_total` on long-span bursty event streams vs. common-current-time `eff_mass(e, t_cur)` / `t_last` on ultra-bursty streams & state-persistent graphs), protected by a dimensionless hot window $W_{\text{hot}} = \max(1, \lfloor 0.5\tau_{sr}\rfloor)$, decay-aware adaptive per-subject floor quota $k_{\min}^* \in [1, 3]$, two-step valid-only zero-leakage calibration, and in-place `del` eviction (strict $\gamma=1.0$ or high-watermark lazy $\gamma=1.05$).

---

## 2. Repository Map

| Path | Purpose |
| :--- | :--- |
| `manuscript/论文2.5-审稿免疫版-中文.md` | **Primary Source of Truth (v2.5)** — Passed 2 full rounds of blind CCF-A review: 4 main tables + 4 main figures + lossless Appendices A–E (6 benchmarks, 520,291 full test facts, unified `%` units, Day-Block Bootstrap 95% CIs, de-confounded `Simple-1Slot`, 3/3 TLogic Dedup-SW). |
| `manuscript/论文2.4-ACL精炼版-中文.md` | Previous ACL-condensed snapshot (preserved for diffing). |
| `manuscript/论文2.0`–`2.3*.md` | Historical manuscript snapshots (preserved for diffing). |
| `manuscript/acl-core-references.bib` | Verified BibTeX entries (29 refs, 0 uncited; do NOT invent citations!). |
| `figures/fig1_architecture.{pdf,png,svg}` | Main Fig 1: DynaMem architecture & read/write decoupling. |
| `figures/fig2_pareto_scaling.{pdf,png}` | Main Fig 2: 563-day bounded occupancy, 5% online ablation, P95/E2E Pareto. |
| `figures/fig3_multiparadigm_ablation.{pdf,png}` | Main Fig 3: Cross-paradigm validation (TLogic 3 DS w/ Dedup-SW, RE-GCN 5 DS, Qwen2.5-7B 3 DS w/ 95% CI). |
| `figures/fig6_cross_domain_state_graphs.{pdf,png}` | Main Fig 4: 6-benchmark $\rho_1$ separation, cold-key reversal, state-graph dual adaptation. |
| `figures/fig4_controls_sensitivity.{pdf,png}` | Appendix Fig A1: Modern caches & Floor controls, Rebuild vs. In-Place Peak Heap, GDELT 5%. |
| `reports/` | Detailed GPU experiment reports & review logs. |
| `writing_guides/` | Top-venue writing & figure checklists. |
| `references_pdf/` | Local reference PDFs (gitignored). |

---

## 3. Frozen Authoritative Numbers (v2.5, Unified `%` Units, 520,291 Full Test Facts)

All numbers below are verified from raw JSON outputs in `../lsm_tkg/results/`. **Never alter without re-running code.**

### A. 6-Benchmark Full-Lifecycle Online Bounded Replay (Main Table 1, Unified `%`)
- **ICEWS14 (5%, 13,222 facts)**: Raw `42.64 / 35.43` | SW `36.35 / 22.29` | Best Global Cache (S3-FIFO) `40.03 / 23.77` | **DynaMem (In-Place, $\gamma=1.0$) `39.61 / 27.37`** (Cov `42.0%`, **55.9×** P95, **-78.5%** Peak Heap, **2.93×** E2E)
- **ICEWS18 (5%, 49,545 facts)**: Raw `29.57 / 23.11` | SW `25.48 / 14.09` | S3-FIFO `28.03 / 14.08` | **DynaMem (In-Place, $\gamma=1.0$) `27.71 / 18.34`** (Cov `72.4%`, **48.6×** P95, **-76.7%** Peak Heap, **2.50×** E2E)
- **ICEWS05-15 (5%, 69,147 facts)**: Raw `47.56 / 39.95` (`103.64s`, `57.9 MB`) | Exact Folding `47.56 / 39.95` (`14.85s`, `46.1 MB`) | SW `46.02 / 32.31` | ARC `47.33 / 36.42` | **DynaMem (In-Place, $\gamma=1.0$) `47.45 / 39.98`** (Cov `100.0%`, **306.6×** P95, **-64.2%** Peak Heap `20.7 MB`, **2.17×** E2E `47.69s`)
- **ICEWS05-15 (20%, Lazy $\gamma=1.05$)**: **`47.56 / 39.95`**, E2E **`11.21s` (`9.25×` vs. Raw, 8 triggers)**, Peak Heap `58.0 MB` ($\gamma=1.10$: `7.56s` / `13.7×`); ICEWS14/18 20% $\gamma=1.05$: E2E **`0.57s` (`4.68×`)** / **`3.09s` (`4.11×`)**.
- **YAGO (2% raw / 19.1% unique, 20,026 facts)**: Raw `90.81 / 77.84` | SW `83.70 / 72.19` | ARC `84.83 / 67.69` | **DynaMem `90.16 / 76.64`** (**10.8×** P95, **-71.1%** Peak Heap `5.2 MB`, **1.17×** E2E)
- **WIKI (1% raw / 24.2% unique, 63,110 facts)**: Raw `82.79 / 62.31` | SW `76.58 / 60.06` | ARC `79.26 / 53.91` | **DynaMem `80.93 / 57.40`** (**25.0×** P95, **-73.4%** Peak Heap `8.4 MB`, **3.03×** E2E)
- **GDELT (5%, 15-min, 305,241 facts, $\gamma=1.05$ auto-selected `eff_mass`)**: Raw `22.97 / 31.54` (`698.71s`, `236.5 MB`) | SW `22.42 / 26.68` | ARC `22.60 / 26.79` | **DynaMem `22.85 / 31.40`** (Cov `100.0%`, **39.3×** P95 `1,129.6 µs`, **-66.3%** Peak Heap `79.8 MB`, **16.5×** E2E `42.26s`; strict $\gamma=1.0$: `22.84 / 31.39`, **28.1×** P95).

### B. De-Confounded `Simple-1Slot` & Cold-Key Reversal (Main Tables 3 & 4)
- **De-confounded `Simple-1Slot` (same $L_0$ + routed `cold_key`) vs. DynaMem**:
  - ICEWS14: `39.89 / 29.68` vs. `39.61 / 27.37` (Simple-1Slot stronger on 1-yr tight span)
  - ICEWS18: `27.43 / 19.17` vs. `27.71 / 18.33`
  - ICEWS05-15: `47.44 / 37.46` vs. **`47.44 / 39.98`** (`+2.52` Tail)
  - YAGO: `89.26 / 73.00` vs. **`90.16 / 76.64`** (`+0.90` All / `+3.64` Tail)
  - WIKI: `80.98 / 56.92` vs. `80.93 /` **`57.40`** (`+0.48` Tail)
  - GDELT ($\gamma=1.05$): `22.84 / 30.31` vs. **`22.85 / 31.40`** (`+1.08` Tail)
- **Same-Run Cold-Key Reversal + Day-Block Bootstrap 95% CIs (Table 4)**:
  - ICEWS14 (`count - t_last`): `+0.91` query `[+0.70, +1.10]` / day-block `[+0.63, +1.20]`
  - ICEWS18 (`count - t_last`): `+1.16` query `[+1.06, +1.27]` / day-block `[+1.06, +1.27]`
  - ICEWS05-15 (`count - t_last`): `+0.55` query `[+0.48, +0.65]` / day-block `[+0.47, +0.65]`
  - YAGO $\alpha=0.35$ (`eff_mass - count`): `+16.88` query `[+16.36, +17.36]` / day-block `[+16.55, +17.32]`
  - WIKI $\alpha=0.35$ (`eff_mass - count`): `+11.93` query `[+11.66, +12.20]` / day-block `[+10.80, +12.98]`

### C. Cross-Paradigm External Validation (Main Table 2 & Appendix D)
1. **Official TLogic (20% pre-test static snapshot, 3/3 Dedup-SW symmetry, 263,828 bidirectional queries)**:
   - **ICEWS14**: Dedup-SW `40.99` (`615.7s`, 1,636 empty) vs. **DynaMem `40.72` (`260.0s`, 2.37× faster, 1,153 empty = -29.5%)**
   - **ICEWS18**: Dedup-SW `28.60` (`3,843.3s`, 4,094 empty) vs. **DynaMem `28.58` (`2,819.9s`, 26.6% faster, 3,122 empty = -23.7%)** (Raw OOM on 62GB)
   - **ICEWS05-15**: Dedup-SW `46.97` (`7,547.0s`) vs. **DynaMem `46.97` (`6,430.2s`, 14.8% faster; 4.33× vs. raw SW)**
2. **Official RE-GCN Sidecar (5 benchmarks, 430,100 bidirectional queries)**: `+1.85` to `+8.16` All / `+3.38` to `+10.51` Tail vs. pure RE-GCN; vs. equal-edge Dedup-SW, tight-budget Tail gains on ICEWS14 (`+1.30*`), ICEWS05-15 (`+0.57*`), WIKI (`+0.11*`) and 23%–36% sidecar speedup (honestly noting ICEWS18 5% `-0.38` CI `[-0.65, -0.11]`).
3. **Qwen2.5-7B-Instruct-AWQ (3 ICEWS = 131,914 facts)**: E2E `+0.82` to `+2.52` vs. SW; Fixed-Candidate 18-item `+0.21` to `+0.31` (95% CI > 0; gains come from deduplicated unique coverage + explicit counts rather than chronological ordering, since shuffling $L_0$ changes MRR by only `0.03`).

---

## 4. Scientific Integrity & Writing Red Lines

1. **Always write `eff_mass(e, t_cur)`** (common current-time decayed mass) for the cold-layer decay sorting key — NEVER write raw stored `M_fast` as the eviction key.
2. **Never overclaim**:
   - Frame Appendix A as a **mechanistic model** generating testable directional predictions ($0 < q < 1$, strictly decreasing / asymptotically exponential), NOT a strict MRR optimality theorem.
   - Frame valid calibration as achieving within `≤ 0.26` pts of the best predefined DynaMem candidate cold key across all 6 benchmarks (honestly discussing WIKI $\alpha=0.98$ interaction).
   - Keep the explicit negative result: DynaMem is **NOT** for supervised GNN training-set filtering (`39.29 → 24.34`).
3. **Same-run CIs only**: Point estimates, query-level 95% CIs, and day-block 95% CIs must ALWAYS come from the exact same pair of runs.
4. **Never fabricate citations or numbers**: Only cite verified entries in `manuscript/acl-core-references.bib`.

---

## 5. Next Writing Milestones

- [ ] Translate `manuscript/论文2.5-审稿免疫版-中文.md` into **KDD 2027 / SIGIR 2027 ACM `sigconf` English LaTeX** (`latex/main.tex`, 9-page main body + appendix).
- [ ] Align figure filenames with final LaTeX numbering (`fig1`–`fig4` main + `figA1` appendix) and polish anonymous reproducibility repo.
