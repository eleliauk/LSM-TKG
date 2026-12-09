# Two-Tier LSM-TKG — Unified Paper & Code Repository

本仓库为 **Two-Tier LSM-TKG**（流式时序知识图谱分层工作记忆压缩）的统一协作仓库，内部按“代码实验”与“论文写作”清晰划分为两个子目录：

```text
.
├── AGENTS.md / CLAUDE.md   # 总控 AI 协作入口（自动索引下方两个子目录指南）
├── lsm_tkg/                # 代码、实验脚本、原始 JSON 结果（含独立 AGENTS.md / CLAUDE.md）
│   ├── core/               # 核心算法库
│   ├── experiments/        # 按论文章节分组（online_replay / tlogic / regcn / llm）
│   ├── scripts/            # 全部 6 张高清论文图绘制脚本
│   ├── results/            # 5 大基准 × 4 大范式的全部原始 JSON 报告
│   ├── data/               # 本地数据集（gitignored）
│   └── baselines/          # 官方 RE-GCN / TLogic 代码（gitignored）
└── lsm_tkg_paper/          # 双人论文协作目录（含独立 AGENTS.md / CLAUDE.md）
    ├── manuscript/         # 论文中文初稿定稿、主架构定稿、acl-core-references.bib
    ├── figures/            # 全部 6 张定稿图（PDF + 300 DPI PNG + SVG）
    ├── reports/            # 分模块 GPU 完整实验报告
    ├── writing_guides/     # 顶会写作与作图规范
    ├── slides/             # 汇报 PPT 与讲稿
    └── references_pdf/     # 参考文献 PDF（gitignored）
```

## 快速上手
1. **一键拉取 `.gitignore` 中的数据集与官方基线**（仅需在跑实验的机器上执行一次，写论文无需下载）：
   ```bash
   bash lsm_tkg/scripts/setup_data_and_baselines.sh
   ```
   该脚本会自动拉取官方 `TLogic`、`RE-GCN`，解压并整理 `ICEWS14` / `ICEWS18` / `ICEWS05-15` / `YAGO` / `WIKI` 全部 5 个数据集及 RE-GCN 格式目录。
   *(如需跑开源大模型 Qwen2.5-7B-Instruct-AWQ，请通过 HuggingFace/ModelScope 下载 `Qwen/Qwen2.5-7B-Instruct-AWQ` 并修改 `lsm_tkg/experiments/llm/run_qwen_icews18_0515.sh` 中的 `MODEL` 路径。)*
2. **写论文 / 翻英文 LaTeX**：请先阅读 [lsm_tkg_paper/AGENTS.md](lsm_tkg_paper/AGENTS.md)（内含全部冻结权威数据与写作红线）。
3. **跑实验 / 重画图表**：请先阅读 [lsm_tkg/AGENTS.md](lsm_tkg/AGENTS.md) 与 [lsm_tkg/README.md](lsm_tkg/README.md)。
