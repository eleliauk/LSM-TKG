# Two-Tier LSM-TKG: Streaming Temporal Knowledge Graph Working-Memory Compaction

Official codebase and reproducible experiment suite for **Two-Tier LSM-TKG**, a model-agnostic write-time working-memory compaction framework for streaming Temporal Knowledge Graph (TKG) forecasting across five benchmarks (**ICEWS14**, **ICEWS18**, **ICEWS05-15**, **YAGO**, **WIKI**) and four downstream paradigms (**Statistical Backbones**, **TLogic**, **RE-GCN**, **Qwen2.5-7B-Instruct**).

---

## Repository Structure

```text
lsm_tkg/
├── core/                           # Reusable core library
│   ├── data_loader.py              # Strict causal streaming loader (ICEWS / YAGO / WIKI)
│   ├── evaluator.py                # Time-Aware Filtered MRR & Hits@K
│   ├── fast_backbone.py            # O(deg) exponential-decay recurrence backbone
│   ├── llm_client.py               # OpenAI-compatible / vLLM HTTP client
│   └── llm_utils.py                # Closed-set JSON reranking parser
├── experiments/                    # Reproducible scripts grouped by paper section
│   ├── online_replay/              # Sec 4.2 & 5.1–5.4: Strict online fixed-budget replay & ablations
│   │   ├── eval_icews_online_replay.py
│   │   ├── eval_wiki_yago_online_replay.py
│   │   ├── eval_wiki_yago_adaptive_hotcap.py
│   │   ├── eval_write_timescale_sweep.py
│   │   └── eval_acl_controls_polish.py
│   ├── tlogic/                     # Sec 4.3: Unmodified official TLogic evaluation
│   │   ├── prepare_tlogic_data.py
│   │   └── run_tlogic_icews18_0515.py
│   ├── regcn/                      # Sec 4.3: Unmodified official RE-GCN + LSM-TKG sidecar fusion
│   │   ├── prepare_regcn_data.py
│   │   ├── eval_regcn_sidecar_icews14.py
│   │   ├── eval_regcn_sidecar_icews.py
│   │   ├── eval_regcn_sidecar_wiki_yago.py
│   │   └── run_regcn_wiki_yago_4090.sh
│   └── llm/                        # Sec 4.3: Qwen2.5-7B-Instruct (vLLM) full-test controls
│       ├── eval_vllm_gpu.py
│       ├── eval_vllm_acl_controls.py
│       ├── run_acl_controls_4090.sh
│       └── run_qwen_icews18_0515.sh
├── scripts/                        # Publication-grade figure generation (300 DPI PDF + PNG)
│   ├── plot_fig1_architecture.py
│   ├── plot_fig2_pareto.py
│   ├── plot_fig3_and_fig6_cross.py
│   ├── plot_fig4_controls.py
│   └── plot_fig5_case_study.py
├── results/                        # Verified JSON reports organized by module
│   ├── online_replay/
│   ├── tlogic/
│   ├── regcn/
│   ├── llm/
│   └── legacy_probes/
├── data/                           # Datasets (ICEWS14/18/05-15, YAGO, WIKI, regcn_data)
└── baselines/                      # Official baseline repositories (RE-GCN, TLogic)
```

---

## Quick Start

### 0. Download Datasets & Official Baselines (One-Click)
Because `data/`, `baselines/`, and `.env` are gitignored, run this once after cloning:
```bash
pip install -r lsm_tkg/requirements.txt
bash lsm_tkg/scripts/setup_data_and_baselines.sh
```
This automatically clones official `TLogic` & `RE-GCN`, populates all 5 benchmarks (`ICEWS14`, `ICEWS18`, `ICEWS05-15`, `YAGO`, `WIKI`), and builds the RE-GCN formatted folders and symlinks. For local vLLM experiments, also download `Qwen/Qwen2.5-7B-Instruct-AWQ` and set `MODEL=` in `experiments/llm/run_qwen_icews18_0515.sh`.

### 1. Online Fixed-Budget Replay (CPU)
```bash
PYTHONPATH=lsm_tkg:lsm_tkg/core:lsm_tkg/experiments/online_replay \
  python3 lsm_tkg/experiments/online_replay/eval_icews_online_replay.py

PYTHONPATH=lsm_tkg:lsm_tkg/core:lsm_tkg/experiments/online_replay \
  python3 lsm_tkg/experiments/online_replay/eval_wiki_yago_online_replay.py
```

### 2. Official RE-GCN + LSM-TKG Sidecar Fusion (Single RTX 4090)
```bash
# YAGO & WIKI
bash lsm_tkg/experiments/regcn/run_regcn_wiki_yago_4090.sh /path/to/RE-GCN

# ICEWS18 & ICEWS05-15
python3 lsm_tkg/experiments/regcn/eval_regcn_sidecar_icews.py \
  --dataset icews18_raw_100pct --ckpt /path/to/ckpt --out results/regcn/regcn_sidecar_icews18_report.json
```

### 3. Qwen2.5-7B-Instruct-AWQ Full-Test Controls (Single RTX 4090 + vLLM)
```bash
bash lsm_tkg/experiments/llm/run_qwen_icews18_0515.sh
```

### 4. Regenerate Figures
```bash
python3 lsm_tkg/scripts/plot_fig3_and_fig6_cross.py
python3 lsm_tkg/scripts/plot_fig2_pareto.py
```
