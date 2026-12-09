# LSM-TKG Paper Collaboration Repository (`lsm_tkg_paper`)

双人协作论文写作仓库（与代码仓库 `lsm_tkg` 分离，轻量同步、零大文件污染）。

## 目录结构
- `manuscript/`：论文中文初稿定稿、CCF-A 主架构定稿、`acl-core-references.bib`（后续英文 LaTeX 建议建 `latex/` 目录）。
- `figures/`：全部 6 张顶会级高清图表（300 DPI PNG + 矢量 PDF）。
- `reports/`：GPU 完整实验报告（RE-GCN 5 基准侧挂、Qwen2.5-7B 全量评测）。
- `writing_guides/`：顶会写作与作图规范笔记。
- `slides/`：组会 / 导师汇报 PPT 与讲稿。
- `references_pdf/`：本地参考文献 PDF（已在 `.gitignore` 中排除，不上传 Git）。
- `AGENTS.md` / `CLAUDE.md`：给协作者与 AI 助手（Claude Code / Codex / Cursor / Antigravity）的完整上下文、权威数据速查表与写作红线。

## 协作建议
1. **每次开写前**：先 `git pull --rebase`，并让 AI 先读 `AGENTS.md` / `CLAUDE.md`。
2. **修改数字时**：所有数据均来自 `lsm_tkg/results/` 中的原始 JSON，请勿凭记忆改数。
3. **更新图表时**：在代码仓库 `lsm_tkg/scripts/` 运行绘图脚本，会自动输出到本仓库 `figures/`。
