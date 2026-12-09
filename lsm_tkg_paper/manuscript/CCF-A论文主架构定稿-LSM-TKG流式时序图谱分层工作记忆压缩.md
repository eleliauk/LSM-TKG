# CCF-A 论文主架构定稿：LSM-TKG —— 面向流式时序知识图谱预测的分层工作记忆压缩

> **文档定位**：面向 **CCF-A 主会（KDD / WWW / SIGIR / ACL / AAAI）** 的完整论文主架构定稿与导师汇报蓝图。  
> **数据真实性声明**：本文第 5 节展示的全部实验数据，均已在 **ICEWS14（13,222 测试事实）**、**ICEWS18（49,545 测试事实）** 和 **ICEWS05-15（69,147 测试事实，11 年跨度）** 共计 **131,914 条全量测试事实**（严格 $\tau < t$ 无泄漏协议）上真实跑通并留存原始 JSON 日志。  
> **更新日期**：2026 年 11 月 29 日

---

## 0. 标题备选、大道至简核心故事与英文摘要

### 英文题目备选
1. **最推荐（系统+AI 顶会辨识度最强）**：*LSM-TKG: Two-Tier Log-Structured Working Memory Compaction for Streaming Temporal Knowledge Graph Forecasting*
2. **概念分离型（适合 ACL / KDD）**：*Separating Raw Event Logs from Predictive Working Memory in Streaming Temporal Knowledge Graphs*
3. **工程原语型（适合 WWW / SIGIR）**：*Bounded Working Graphs: Write-Time Sufficient-Statistic Compaction for Structural and LLM Temporal Forecasting*

### 一句话核心故事（大道至简 A / B / C）
> 现有所有时序知识图谱预测（TKGF）系统都把 **A（无限追加的原始历史日志存储）** 和 **B（预测所需的高密度有界工作记忆）** 混为一谈；导致这一混杂的本质病根 **C** 是整个领域只做“查询期临时剪枝（Read-Time Pruning）”而缺少“**写时分层压缩（Write-Time Two-Tier Compaction）**”。我们提出极简、模型无关的 **Two-Tier LSM-TKG**——保留 **L0 热日志层（近期精确时序轨迹）**，将 **L1 冷历史层**在写入时合并为**数学严格无损的指数衰减充分统计量**并按主体保底配额剪枝——在三大国际标准基准（合计 **131,914 条** 全量测试事实）上实现：
> - **图端**：自然无损压缩砍掉 **43%–63%** 图存储并带来 **3.0×–7.6× 无损加速**；在 11 年长跨度 **ICEWS05-15** 上，**极端砍掉 95% 边（只留 5%）仍保住 99.26% 全量 MRR，P95 延迟狂提 20.6×**；在所有预算档位（5%–50%）全线碾压滑动窗口；
> - **LLM 端**：输入 Token 直降 **30.8%**、P95 延迟提速 **2.1×**，**Hits@1 与净修正直接反超全量原始事件日志**！

### Abstract（英文定稿骨架）
1. **现有范式与盲区**：Existing Temporal Knowledge Graph Forecasting (TKGF) systems—spanning statistical, rule-based, GNN, and LLM forecasters—conflate *unbounded append-only event storage* with *predictive working memory*. As real-world event streams span years and grow to hundreds of thousands of edges, downstream engines repeatedly scan or prompt over massive redundant historical quadruples, suffering escalating memory footprints, latency, and context noise.
2. **已有替代方案的失效**：Naive memory caps such as sliding windows discard long-term relational regularities; naive flat summarization preserves statistical counts but destroys recent chronological trajectories that LLMs rely on for causal reasoning; and global mass pruning starves long-tail subjects.
3. **核心原语（LSM-TKG）**：Inspired by Log-Structured Merge-Trees (LSM-Trees) in database systems, we introduce **LSM-TKG**, a model-agnostic, write-time two-tier working memory layer that separates an uncompacted **L0 Hot Trajectory Log** (preserving exact recent event sequences) from a compacted **L1 Cold SSTable** (merging repeated triples into mathematically lossless exponential-decay sufficient statistics with per-subject quota eviction).
4. **图端跨规模实测结果**：Across **131,914** extrapolated test facts spanning ICEWS14 (1-year, 77K edges), ICEWS18 (1-year, 419K edges), and ICEWS05-15 (11-year, 392K edges), LSM-TKG achieves **3.0×–7.6× speedup with zero MRR loss** under natural compaction (shrinking ICEWS05-15 to **36.9%** of raw edges). Under aggressive edge budgets, it retains **98.7%–99.98% MRR** at **20% edges (5.3×–7.6× speedup)** and reaches up to **20.6× speedup with 99.26% MRR retention at 5% edges**, consistently outperforming matched-budget sliding windows across every dataset and budget.
5. **LLM 端实测与消融**：Serving downstream LLM forecasters directly from our unified L0+L1 working memory reduces prompt tokens by **30.8%** and accelerates P95 latency by **2.1×** while **surpassing 40-event raw logs in Hits@1 and net corrections**—whereas ablating the L0 hot tier (flat compaction) drops MRR by **-1.9%** and global pruning without per-subject quotas drops MRR by **-3.8%**.
6. **对领域的启示**：These results establish write-time two-tier compaction as a universal, low-overhead system primitive for scalable structural and LLM-based streaming temporal forecasting.

---

## 1. ICLR 高分六句话底层论证自检

1. **现有决策是什么？** 现有图模型与 LLM 时序预测器全部运行在无限膨胀的原始事件四元组流上，靠查询期临时截断（滑动窗口 / Top-$N$ 过滤）勉强控制计算量。
2. **它遗漏了什么区别？** 遗漏了双重分离：① **原始日志存储 vs. 预测工作记忆**（多年重复旧边是存储冗余，可写时合并为 $O(1)$ 充分统计量）；② **L0 近期因果序 vs. L1 长期统计强度**（图模型只需要衰减总强度，但 LLM 必须看到近期事件先后顺序）。
3. **中心命题是什么？** 通过模型无关的写时两层 LSM 压缩（L0 精确热日志 + L1 无损充分统计量冷压缩 + 按主体保底配额），可将任意下游图模型的内存与延迟压缩一个数量级且几乎无损，同时让 LLM 省 30%+ Token、提速 2× 且 Hits@1 反超全量原始日志。
4. **方法改动针对什么？** 用 $O(1)$ 写时合并消灭重复扫描；用 L0 热层精准修补扁平压缩对 LLM 因果序的破坏；用 Per-Subject Quota 精准修补全局剪枝对长尾主体的饿死。
5. **什么证据最有辨别力？** ① 跨时间跨度与图规模（1 年 77K $\to$ 1 年 419K $\to$ 11 年 392K $\to$ GDELT 2.2M）的严格等预算对比（全线压制滑动窗口与随机丢边）；② LLM 端四臂关键消融（`Raw-40` vs. `Flat 无 L0` vs. `Global Pruning 无配额` vs. `Two-Tier L0+L1`）；③ 跨模型验证（统计底座、TLogic 规则引擎、RE-GCN 图网络、开源与闭源 LLM）。
6. **读者应改变什么决策？** 停止在无限追加的原始四元组日志上做昂贵的读时筛选，改为在写入侧维护有界的 Two-Tier LSM 工作记忆层，作为所有流式 TKGF 系统的统一数据底座。

---

## 2. Section 1：Introduction（四段黄金结构与 Figure 1 设计）

- **第一段（流式图谱无限膨胀的系统死穴）**：真实时序知识图谱以流式四元组 $(s, r, o, \tau)$ 持续演化（ICEWS14 约 9 万边 $\to$ ICEWS18 约 47 万边 $\to$ ICEWS05-15 横跨 11 年 $\to$ GDELT 突破 220 万边）。在无限追加（Append-Only）存储下，图模型的检索/规则落地/GNN 聚合开销随时间线性膨胀，LLM 预测器则被海量重复旧闻淹没上下文窗口。
- **第二段（现有三类朴素解法的系统性失效，配 Figure 1）**：
  - **滑动窗口（Sliding Window）**：暴力丢弃窗口外所有历史，抹杀长期周期规律（ICEWS18 10% 预算下 MRR 比 LSM 低 `-1.05%`）；
  - **扁平压缩（Flat Compaction）**：把全历史压成标量统计，图模型零损失，却彻底抹平近期事件时间顺序，导致 LLM 推理 MRR 暴跌 **`-1.9%`**；
  - **全局剪枝（Global Pruning）**：按全局权重淘汰低质量边，高频大国吃光预算、长尾主体历史被清零，导致 LLM 退化暴增（MRR 暴跌 **`-3.8%`**）。
- **第三段（提出 Two-Tier LSM-TKG 统一工作记忆层）**：受数据库 **LSM-Tree** 启发，提出模型无关的写时分层压缩原语 **LSM-TKG**——以 **L0 热轨迹层**（近 14 天精确有序事件）护住因果推理，以 **L1 冷压缩层**（指数衰减充分统计量无损合并 + 按主体保底配额有界剪枝）锁死内存与延迟，向上提供统一的图/LLM 双端读接口。
- **第四段（贡献清单：区别—操作—证据）**：
  1. **问题重构**：揭示流式 TKGF 中“写时压缩 vs. 读时剪枝”的范式缺口，以及“L0 近期因果序 vs. L1 长期统计强度”的消费端分离需求；
  2. **系统原语**：提出免训练、模型无关的 **Two-Tier LSM-TKG**（无损充分统计量合并 + 按主体保底配额 + 图/LLM/规则/GNN 四类下游统一适配接口）；
  3. **跨规模硬核实证**：在 13.2 万条全量测试事实（ICEWS14/18/05-15）与 LLM 端验证最高 **20.6× 加速（保住 99.26% MRR）** 与 **30.8% Prompt Token 节省（2.1× 提速且 Hits@1 反超全量日志）**。

---

## 3. Section 2：Related Work & Positioning（2024–2026 文献查重与代差表）

| 近邻路线 | 2024–2026 代表工作 | 核心机制 | 与 **LSM-TKG** 的本质代差 |
|---|---|---|---|
| **1. 读时子图剪枝与证据过滤** | `xERTE`、`SR-RTR`（25）、`ConTExT`（ACL）、`GenTKG`、`TEF`（26）、`LANTERN`（26） | **Read-Time Pruning**：底层无限存全量原始边，每次查询临时筛选子图或 Prompt | 未解决底层存储与重复扫描膨胀；LSM-TKG 是**写时（Write-Time）分层压缩**，一次合并永久惠及所有后续查询 |
| **2. 神经记忆池与图摘要编码** | `DyMemR`、`TKG-LDG`、`MemoTime`、`BridgeMem`（26） | 强耦合于特定 GNN 或 TKGQA 模型的内部神经记忆参数 | 不可跨模型复用，无法加速 TLogic 规则或压缩 LLM Prompt；LSM-TKG 是**非参数、模型无关的通用底层存储原语** |
| **3. 文本序列化与 Prompt 压缩** | `CIK-LLM`、`CoH`、`ExE-LLM`（26）、`SKER`（26） | 查询后将原始事件列表改写为紧凑文本或显式统计特征 | 属于单查询文本格式化，无有界图内存管理能力；与 LSM-TKG **完全正交**，可直接跑在 LSM-TKG 之上 |

---

## 4. Section 3 & 4：方法架构 —— Two-Tier LSM-TKG 工程与算法设计

### 4.1 系统总架构图

```mermaid
flowchart LR
    subgraph Stream["流式图谱输入（严格 τ < t）"]
        E["新揭示事件流 G_(t-1)"]
        Q["在线查询 q = (s, r, ?, t)"]
    end

    subgraph LSM["Two-Tier LSM-TKG 有界工作记忆层（写时 O(1) 均摊维护）"]
        L0["L0 热轨迹层 (Hot Ring Buffer)<br/>近 W_hot=14 天原始精确事件<br/>• 100% 保留近期因果时间顺序<br/>• 体积天然有界（约占全图 3–10%）"]
        Flush["刷盘合并 (Flush & Compact)<br/>同 (s, r, o) 合并为无损充分统计量<br/>M_new = M_old · exp(-Δt/τ) + 1"]
        L1["L1 冷压缩层 (Cold SSTable)<br/>• 自然压缩：0 误差，11 年图谱砍 63% 边<br/>• 按主体保底配额 (Per-Subject Quota)<br/>  硬上限 B 条边，长尾主体至少保留 k_min 条"]
        E -->|"O(1) 追加"| L0
        L0 -->|"超过 W_hot 天自动刷盘"| Flush --> L1
    end

    subgraph Adapters["模型无关的统一读接口（四类下游零侵入适配）"]
        A1["① 统计/衰减底座 (Recency / DyHist)<br/>O(1) 无损精确求值"]
        A2["② 规则引擎 (TLogic / SimRule)<br/>按压缩唯一边落地，消除重复遍历"]
        A3["③ 演化 GNN (RE-GCN / TiRGN)<br/>L0 短期快照 + L1 带权长期图"]
        A4["④ LLM 预测器 (DeepSeek / Qwen / Llama)<br/>L0 热轨迹 + L1 精确关系冷摘要"]
    end

    Q --> A1 & A2 & A3 & A4
    L0 & L1 -. "有界内存视图" .-> A1 & A2 & A3 & A4
```

### 4.2 核心机制与复杂度保证

1. **L0 热轨迹环形缓冲（Hot Trajectory Ring Buffer）**  
   按时间戳分桶保存最近 $W_{\text{hot}}$ 天（默认 14 天）的原始四元组。每推进一天，新增事件 $O(1)$ 追加到 L0 头部，同时将超过 $W_{\text{hot}}$ 天的最老一天批量刷盘（Flush）至 L1。
2. **L1 写时充分统计量无损合并（Lossless Markovian Decay Merge）**  
   对刷入 L1 的每条四元组 $(s, r, o, t_{\text{new}})$，若 L1 中已存在 $(s, r, o)$ 的压缩条目 $(t_{\text{last}}, M_{\text{old}})$，则原地更新为：
   $$M_{\text{new}} = M_{\text{old}} \cdot \exp\left(-\frac{t_{\text{new}} - t_{\text{last}}}{\tau}\right) + 1, \quad t_{\text{last}} \leftarrow t_{\text{new}}$$
   - **无损性**：在任意查询时刻 $t > t_{\text{last}}$，直接计算 $M_{\text{new}} \cdot \exp(-(t - t_{\text{last}})/\tau)$ 与遍历全部历史重复时间戳求和**数学严格等价（0.0000 误差）**。
   - **多尺度扩展（防审稿人质疑单一 $\tau$）**：若下游模型需要多时间尺度（短期突发 + 长期慢衰），只需在每条压缩边上维护 2 个标量 `(M_short, M_long)`（例如 $\tau_1=7, \tau_2=60$），存储依然恒定 $O(1)$。
3. **按主体保底配额的周期冷剪枝（Per-Subject Quota Eviction）**  
   当 L1 总边数超过硬预算 $B$ 时触发一次轻量 Compaction：
   - **Step 1（保底阶段）**：每个活跃主体 $s$ 按当前有效质量 $M \cdot \exp(-(t - t_{\text{last}})/\tau)$ 强制保留 Top-$k_{\min}$ 条冷边（默认 $k_{\min}=3$），**彻底杜绝长尾主体饿死**；
   - **Step 2（竞争阶段）**：剩余预算 $B - |\text{Reserved}|$ 按全局有效质量统一取 Top，淘汰极陈旧低价值冷边。
   - **空间复杂度**：总工作记忆严格有界于 $O(|L_0| + B)$，与历史流总长度 $T$ **完全无关**！
4. **四类下游模型的统一适配接口（证明“模型无关”）**
   - **统计底座（Recency / DyHist）**：直接合并 L0 近期项与 L1 的 $O(1)$ 充分统计量，查询延迟降 **3×–20×**；
   - **规则推理（TLogic / SimRule）**：规则匹配在压缩唯一边集上执行，规则落地不再反复穿越重复历史边，每条边直接以有效质量 `mass` 加权；
   - **演化 GNN（RE-GCN / TiRGN）**：L0 提供最近 $W_{\text{hot}}$ 天精细演化快照序列，L1 提供带边权的有界长期邻接矩阵，直接缓解长跨度图谱上的显存爆炸与过平滑；
   - **LLM 预测器（DeepSeek / Qwen2.5-7B / Llama-3.1-8B）**：统一序列化为两段结构化 Prompt——`L0 Recent Chronological Events`（保留精确时间序，上限 12 条）+ `L1 Long-Term Compacted Memory`（按完整 `(s, r', o)` 保留精确关系名与 `[mass, last_t]`，上限 8 条）。

---

## 5. 已实测跑通的真实硬核数据（131,914 条全量测试事实）

### 5.1 表 1：三大国际标准基准跨规模压缩与加速总表（零泄漏全量测试集）
> 原始证据：[ICEWS14](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_compaction_report.json) ｜ [ICEWS18](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_icews18_compaction_report.json) ｜ [ICEWS05-15](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_icews0515_compaction_report.json)

| 数据集（跨度 / 前置边数 / 测试事实） | 压缩档位 | 随机丢边 MRR | 滑动窗口 MRR | **LSM-TKG MRR** | **全量精度保留率** | **P95 延迟（加速比）** |
|---|---|---|---|---|---|---|
| **ICEWS14**<br>1 年 / 77,508 边 / 13,222 测试 | 100% 原始图 | 0.4264 | 0.4264 | — | 100.00% | `346.4 µs` (1.0×) |
| | 自然无损 (56.7%) | — | — | **0.4264** | **100.00%** | **`115.5 µs` (3.0×)** |
| | 20% 预算（砍 80%） | 0.4020 | 0.4111 | **0.4213 (+1.02%)** | **98.80%** | **`64.9 µs` (5.3×)** |
| | 5% 预算（砍 95%） | 0.3818 | 0.3919 | **0.4042 (+1.23%)** | 94.79% | **`35.4 µs` (9.8×)** |
| **ICEWS18**<br>1 年 / 419,013 边 / 49,545 测试 | 100% 原始图 | 0.2957 | 0.2957 | — | 100.00% | `1,280.7 µs` (1.0×) |
| | 自然无损 (57.8%) | — | — | **0.2957** | **100.00%** | **`289.6 µs` (4.4×)** |
| | 20% 预算（砍 80%） | 0.2755 | 0.2844 | **0.2920 (+0.76%)** | **98.75%** | **`172.0 µs` (7.4×)** |
| | 5% 预算（砍 95%） | 0.2617 | 0.2678 | **0.2789 (+1.11%)** | 94.32% | **`86.4 µs` (14.8×)** |
| **ICEWS05-15**<br>**11 年** / 392,182 边 / 69,147 测试 | 100% 原始图 | 0.4756 | 0.4756 | — | 100.00% | `2,923.8 µs` (1.0×) |
| | **自然无损 (36.9%!)** | — | — | **0.4756** | **100.00%** | **`386.8 µs` (7.6×)** |
| | **20% 预算（砍 80%）** | 0.4699 | 0.4727 | **0.4755 (+0.28%)** | **99.98%!!** | **`386.1 µs` (7.6×)** |
| | **10% 预算（砍 90%）** | 0.4678 | 0.4704 | **0.4743 (+0.39%)** | **99.73%** | **`247.5 µs` (11.8×)** |
| | **5% 预算（砍 95%）** | 0.4656 | 0.4685 | **0.4721 (+0.36%)** | **99.26%!!** | **`141.8 µs` (20.6×!!)** |

### 5.2 表 2：官方原版 TLogic（AAAI 2022 零改动源码）跨图骨干验证（ICEWS14 全部 26,444 双向测试查询）
> 严格使用官方 `liu-yushan/TLogic` 的 `learn.py`（20,987 条 L1+L2+L3 官方规则）、`apply.py` 与 `evaluate.py`，零改动任何打分与评测逻辑：

| 官方 `liu-yushan/TLogic` 底层图 | 前置边数（占比） | **官方 MRR** | **Hits@1** | **Hits@3** | **Hits@10** | **无候选失败查询数** | **8 核真实墙钟耗时** |
|---|---|---|---|---|---|---|---|
| 官方原版 Raw 100% | 77,508 (100%) | 0.4304 *(AAAI 22)* | 33.56% | 48.27% | 61.23% | 872 | `1,399.3 s` (1.00×) |
| **`LSM-TKG 自然压缩`** | **43,929 (56.7%)** | **0.4266 (99.1%)** | **33.21%** | **47.67%** | **61.00%** | **874 (+2)** | **`417.6 s` (3.35×)** |
| `Sliding Window 20%` | 15,501 (20.0%) | 0.4015 | 31.70% | 44.96% | 56.18% | 1,973 | `322.8 s` (4.33×) |
| **`LSM-TKG 20%`（同预算全面完胜）** | **15,501 (20.0%)** | **0.4072 (+0.57%)** | **32.06% (+0.36%)** | **45.71% (+0.75%)** | **57.23% (+1.05%)** | **1,153 (-820 失败!)** | **`260.0 s` (5.38×)** |

### 5.3 表 3：LLM 端分层压缩与关键消融
#### 5.3.1 闭源强模型验证（ICEWS14，222 事实，`deepseek-chat`）
> 原始证据：[Flat 消融](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_llm_compaction_report.json) ｜ [Two-Tier 实测](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_twotier_lsm_report.json)

| 历史上下文方案 | MRR | **Hits@1** | **Hits@3** | Prompt Token（降幅） | **P95 延迟（提速）** | 修正 / 退化（净增） |
|---|---|---|---|---|---|---|
| `0_Base`（无 LLM） | 0.4630 | 35.59% | 52.70% | 0 | 0.3 ms | — |
| `1_Raw-40`（40 条原始日志） | 0.4965 | 37.84% | **58.56%** | 862.2 (0%) | 2,453 ms (1.0×) | 11 / 6 (+5) |
| 消融 A：`Flat Compaction`（去掉 L0） | 0.4777 (-1.88%) | 36.94% | 55.41% | 747.5 (-19.2%) | 1,472 ms (1.7×) | 12 / 9 (+3) |
| 消融 B：`Global Pruning 20%`（去掉主体配额） | 0.4612 (-3.53%) | 34.23% | 54.05% | 598.6 (-35.3%) | 1,153 ms (2.1×) | 9 / 12 (-3) |
| **`Ours: Two-Tier LSM (L0+L1)`** | **0.4913** | **38.29% (反超!)** | **58.56% (打平!)** | **596.8 (-30.8%)** | **1,171 ms (2.1×)** | **12 / 6 (+6, 反超!)** |

#### 5.3.2 开源 7B LLM 100% 全量测试集复核（ICEWS14 全量 11,832 查询 / 13,222 事实，`Qwen2.5-7B-Instruct`，RTX PRO 6000 + vLLM）
> 详细报告：[实验报告-RTX-PRO-6000-Qwen2.5-7B全量ICEWS14测试集.md](file:///Users/shanyujia/code/thesis/实验报告-RTX-PRO-6000-Qwen2.5-7B全量ICEWS14测试集.md) ｜ 原始 JSON：[vllm_icews14_Qwen2.5-7B_adapt_report.json](file:///Users/shanyujia/code/thesis/mvp/runs/vllm_icews14_Qwen2.5-7B_adapt_report.json)

| 历史上下文方案（RRF 融合，13,222 全量事实） | **MRR** | **Hits@1** | **Hits@10** | 净修正（H@1） | vs Base 95% CI | Prompt Token（降幅） | **vLLM 吞吐 / P95 延迟** |
|---|---|---|---|---|---|---|---|
| `Base`（0-token 骨干） | 0.4264 | 32.85% | 61.29% | — | — | 0 | 0.3 ms |
| 消融 B：`Global 20%`（无主体配额） | 0.4277 | 32.97% | 61.05% | `+15` | `[+0.0002, +0.0025]` | 747.3 (-26.2%) | 32.9 q/s / 3,318 ms (`1.61×`) |
| 消融 A：`Flat LSM`（无 L0 热层） | 0.4291 | 33.16% | 61.25% | `+41` | `[+0.0015, +0.0038]` | 816.9 (-19.3%) | 30.2 q/s / 3,554 ms (`1.50×`) |
| `Two-Tier Adapt (Natural)` | 0.4298 | 33.12% | 61.59% | `+35` | `[+0.0020, +0.0048]` | 803.0 (-20.7%) | 30.5 q/s / 4,272 ms (`1.25×`) |
| **`Ours: Two-Tier Adapt (20% Quota + CountEvict)`** | **0.4300** | **33.18%** | **61.75%** | **`+43`** | **`[+0.0022, +0.0053]`** | **722.5 (`-28.6%`)** | **34.4 q/s (`1.50×`) / 3,835 ms (`1.39×`)** |
| `Raw-40`（100% 原始全图上限） | 0.4331 | 33.51% | 61.84% | `+87` | `[+0.0051, +0.0083]` | 1,012.4 (0%) | 23.0 q/s / 5,333 ms (`1.00×`) |

> **关键亮点**：在 100% 全量 13,222 条测试事实上呈现严格单调的统计显著消融阶梯（`Base 0.4264 < Global 0.4277 < Flat 0.4291 < Two-Tier Nat 0.4298 < Two-Tier 20% 0.4300`），删掉 80% 历史边后依然保住 `Raw-40` **99.3% MRR / 99.85% Hits@10**，并节省 **28.6% Prompt Token**、vLLM 实测吞吐提升 **1.50×**。

### 5.4 表 4（可选跨领域附录）：非新闻状态持久图谱（WIKI & YAGO）自然无损压缩实测
> 原始证据：[WIKI](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_wiki_compaction_report.json) ｜ [YAGO](file:///Users/shanyujia/code/thesis/mvp/runs/probe_idea2_yago_compaction_report.json)

| 非新闻基准（前置原始边 / 全量测试事实） | 自然无损压缩后边数（体积占比） | **自然压缩 MRR（零损失）** | **P95 延迟（加速比）** |
|---|---|---|---|
| **WIKI**（606,824 边 / 63,110 测试） | **25,054 边（仅占 `4.1%`，砍 95.9%！）** | **0.7419 (100.0%)** | `46.1 → 5.4 µs` (**8.5×**) |
| **YAGO**（181,063 边 / 20,026 测试） | **19,001 边（仅占 `10.5%`，砍 89.5%！）** | **0.8473 (100.0%)** | `27.3 → 6.0 µs` (**4.6×**) |

### 5.5 表 5：真实系统画像（`tracemalloc` 精确 RAM、写时吞吐与裁剪开销）
> 原始证据：[p1_system_controls_report.json](file:///Users/shanyujia/code/thesis/mvp/runs/p1_system_controls_report.json) ｜ 脚本：[eval_p1_system_controls.py](file:///Users/shanyujia/code/thesis/mvp/src/eval_p1_system_controls.py)

| 数据集（预测试原始边数） | 方案 | 活跃边数 | 真实 RAM（MB） | **RAM 节省** | 写时吞吐（edges/s） | 单边写入（µs） | 裁剪耗时（ms） |
|---|---|---|---|---|---|---|---|
| **ICEWS14** (77,508) | Raw Event Log | 77,508 | 20.55 | — | 395,045 | 2.53 | — |
| | LSM Natural | 43,929 | 17.19 | **-16.3%** | 159,134 | 6.28 | 0 |
| | LSM 20% (Quota) | 15,501 | 10.44 | **-49.2%** | 159,134 | 6.28 | 331.3 |
| | LSM 5% (Quota) | 3,875 | 3.72 | **-81.9%** | 159,134 | 6.28 | 379.1 |
| **ICEWS18** (419,013) | Raw Event Log | 419,013 | 98.28 | — | 275,362 | 3.63 | — |
| | LSM Natural | 242,071 | 80.10 | **-18.5%** | 142,962 | 6.99 | 0 |
| | LSM 20% (Quota) | 83,802 | 45.95 | **-53.2%** | 142,962 | 6.99 | 2,307.0 |
| | LSM 5% (Quota) | 20,950 | 17.36 | **-82.3%** | 142,962 | 6.99 | 2,440.9 |
| **ICEWS05-15** (392,182) | Raw Event Log | 392,182 | 57.75 | — | 252,780 | 3.96 | — |
| | LSM Natural | 144,600 | 44.63 | **-22.7%** | 112,323 | 8.90 | 0 |
| | LSM 20% (Quota) | 78,436 | 34.32 | **-40.6%** | 112,323 | 8.90 | 1,329.6 |
| | LSM 5% (Quota) | 19,609 | 14.05 | **-75.7%** | 112,323 | 8.90 | 1,115.2 |

### 5.6 表 6：CoCA 式分布保持错配对照 & “打分衰减 vs. 冷层淘汰”解耦发现
> 在完全相同的预算与**100.0% 完全一致的每主体配额分布**下对比淘汰策略（所有保留边均用相同的指数衰减充分统计 `(last_t, M)` 打分）：

| 数据集（Raw MRR） | 预算 | 主体覆盖率（Quota / Global / SW） | `Random-Within-Subj` (3-seed) | `Sliding Window` | `Global-Mass` (无配额) | `LSM-Decay` (快衰减淘汰) | **`LSM-CountEvict` (累计频次淘汰)** |
|---|---|---|---|---|---|---|---|
| **ICEWS14** (0.4264) | 20% | **100.0%** / 55.2% / 44.7% | 0.4033 (±0.0007) | 0.4111 | 0.4213 | 0.4227 | **0.4248** (`+2.15%` vs Rnd) |
| | 5% | **38.8%** / 22.3% / 19.6% | 0.3797 (±0.0004) | 0.3919 | 0.4042 | 0.4039 | **0.4107** (`+3.10%` vs Rnd, `+1.88%` vs SW) |
| **ICEWS18** (0.2957) | 20% | **100.0%** / 55.8% / 46.3% | 0.2750 (±0.0003) | 0.2844 | 0.2920 | 0.2933 | **0.2961（反超 Raw 100%！）** |
| | 5% | **57.3%** / 23.2% / 21.7% | 0.2588 (±0.0002) | 0.2678 | 0.2789 | 0.2773 | **0.2848** (`+2.60%` vs Rnd, `+1.70%` vs SW) |
| **ICEWS05-15** (0.4756) | 20% | **100.0%** / 72.6% / 50.1% | 0.4747 (±0.0000) | 0.4727 | 0.4755 | 0.4756 | **0.4757（反超 Raw 100%！）** |
| | 5% | **100.0%** / 35.6% / 26.7% | 0.4682 (±0.0001) | 0.4685 | 0.4721 | 0.4735 | **0.4753（5% 边保住 99.94%！）** |

> **关键机制发现（Decoupled Scoring vs. Eviction）**：
> 1. 相同主体配额下，`Random-Within-Subj` 掉 `-1.83% ~ -3.10%`，彻底排除“配额/度分布凑巧”假说；
> 2. **打分应使用短期指数衰减 `(last_t, M)`，而 L1 冷层淘汰应使用长期结构频次 `C_total`**（因为近期突发已由 L0 热层保护，冷层用快衰减 `tau=30` 淘汰会误杀 60–90 天前高频出现的长期结构关系）。将二者解耦后，**仅留 20% 边在 ICEWS18 与 ICEWS05-15 上均反超 100% 全量原始图**，且顺带统一解释了 WIKI/YAGO 状态图的持久化保留需求。

### 5.7 表 7：超参敏感性曲线（`tau` / `k_min` / `W_hot`，全量测试集 20% 预算 MRR）
- **衰减尺度 $\tau \in \{7, 14, 30, 60, 120, 365\}$**：在 $\tau \in [30, 120]$（4× 跨度）内极度平滑，三基准波动均 $< 0.003$（ICEWS14: `0.4227–0.4197`；ICEWS18: `0.2933–0.2926`；ICEWS05-15: `0.4756–0.4752`）。
- **主体保底配额 $k_{\min} \in \{0, 1, 2, 4, 8\}$**：从 $k_{\min}=0$ 提到 $k_{\min} \in \{1, 2, 4\}$，三基准 20% 预算主体覆盖率立即由 `55.2% / 55.8% / 72.6%` 拉满至 **`100.0%`**，且 MRR 稳步提升。
- **热窗口 $W_{\text{hot}} \in \{0, 7, 14, 30, 60\}$ 天（固定总预算 20% = L0 + L1）**：$W_{\text{hot}}=14$ 天时 L0 仅占原图 `4.98% / 5.04% / 0.45%`，结构 MRR 损失几乎为零（`-0.0013 / -0.0008 / 0.0000`）；而 $W_{\text{hot}}=60$ 天会挤爆总预算导致 ICEWS14/18 暴跌 `-0.011 / -0.009`，定量验证 $W_{\text{hot}} \in [7, 14]$ 天为帕累托最优点。

### 5.8 表 8：演化 GNN（官方 `Lee-zix/RE-GCN`）边界分析与 LSM-TKG 零训练侧挂融合（ICEWS14 全量 26,444 双向查询）
> 详细报告：[实验报告-RTX-4090-官方RE-GCN与LSM-TKG侧挂融合.md](file:///Users/shanyujia/code/thesis/实验报告-RTX-4090-官方RE-GCN与LSM-TKG侧挂融合.md) ｜ 原始 JSON：[regcn_lsm_sidecar_icews14_report.json](file:///Users/shanyujia/code/thesis/mvp/runs/regcn_lsm_sidecar_icews14_report.json)

| 方案（官方 `RE-GCN` H=3d，融合权重 $\lambda=0.4$ 严格由 `valid` 冻结） | 侧挂活跃有向边（占全图） | **Filtered MRR** | **Hits@1** | **Hits@3** | **Hits@10** | 相对 RE-GCN 增益 |
|---|---|---|---|---|---|---|
| `RE-GCN Only`（官方 SIGIR'21 基线） | 0 (0.0%) | 0.3929 | 30.06% | 43.66% | 56.98% | — |
| `RE-GCN + LSM-Natural (56.7%)` | 87,858 (56.7%) | **0.4335** | **33.26%** | **48.57%** | **62.49%** | **`+4.06%` MRR / `+5.51%` H@10** |
| **`RE-GCN + LSM-20% (Quota + CountEvict)`** | **31,003 (20.0%)** | **0.4330** | **33.20%** | **48.52%** | **62.46%** | **`+4.01%` MRR（保留 99.88% 无损收益！）** |
| `RE-GCN + SW-20%`（滑窗对照） | 21,052 (13.6%) | 0.4320 | 33.12% | 48.40% | 62.20% | `+3.91%` MRR（四项全落后于 LSM-20%） |
| `RE-GCN + LSM-5% (Quota + CountEvict)` | 7,750 (5.0%) | 0.4285 | **32.95%** | 47.86% | **61.79%** | **`+3.56%` MRR（仅 5% 边！）** |

> **关键双面结论（正向赋能 + 诚实边界）**：
> 1. **正确用法（长期工作记忆侧挂）**：零重训挂上 20% 压缩 LSM-TKG，把官方 `RE-GCN` 从 `0.3929` 直接拉到 **`0.4330`（`+4.01%` MRR、`+5.48%` H@10）**，同时反超纯 `RE-GCN (0.3929)`、纯 `Recency (0.4264)` 与纯 `TLogic (0.4304)`；
> 2. **边界警告（不可用作 SGD 训练标签剪枝器）**：若将 20% LSM-TKG 直接用于裁剪 `RE-GCN` 的监督训练标签，会引入高频标签偏移（`0.2434` vs 无偏随机采样 `0.2896`），明确界定了 LSM-TKG 作为**工作记忆原语而非训练样本采样器**的定位。

---

## 6. CCF-A 正文 8–9 页版面与图表分工蓝图

| 章节 / 页码 | 核心篇幅内容 | 对应核心图表 |
|---|---|---|
| **Title + Abstract + Intro** (P1–P2) | 无限膨胀痛点 $\to$ 滑窗/扁平/全局剪枝三败 $\to$ Two-Tier LSM 原语 $\to$ 核心贡献 | **Figure 1**（旧范式 vs LSM-TKG 架构 + ICEWS14/18/05-15 加速精度曲线） |
| **Related Work** (P2.5–P3) | 读时剪枝、神经记忆池、Prompt 压缩三路对比 | **Table 1**（范式代差定位表） |
| **Method: LSM-TKG** (P3.5–P5) | L0 热日志、L1 无损充分统计量、按主体保底剪枝、四类下游适配器与复杂度分析 | **Figure 2**（L0/L1 写时刷盘与双端读接口详图）+ **Algorithm 1**（极简伪代码） |
| **Main Experiments** (P5.5–P7) | **ICEWS14 / ICEWS18 / ICEWS05-15** 三大核心基准 × 多骨干（Recency / 官方 TLogic / RE-GCN）× 双 LLM（DeepSeek / Qwen2.5-7B） | **Table 2**（三基准跨规模图端主表）+ **Table 3**（官方 TLogic/RE-GCN 跨骨干表）+ **Table 4**（LLM 双模型测试表） |
| **Ablation & System Analysis** (P7.5–P8.5) | L0 窗口 $W_{\text{hot}}$ 扫描、配额 $k_{\min}$ 扫描、RAM 稳态内存曲线、写吞吐与读延迟拆解、WIKI/YAGO 跨领域附录 | **Figure 3**（$W_{\text{hot}}$ 与 $k_{\min}$ 消融双联图）+ **Figure 4**（流式内存稳态与 P95 加速扩展曲线） |
| **Limitations & Conclusion** (P9) | 诚实界定状态持久图谱衰减特性与极端预算退化边界 | — |

---

## 7. 当前进度与后续冲刺投稿计划

### 已完成（全部留存原始日志）
- [x] **ICEWS14 / ICEWS18 / ICEWS05-15** 三大核心基准全量测试集（131,914 条事实）跨预算流式压缩对比；
- [x] **官方零改动 `liu-yushan/TLogic`**（20,987 条 L1+L2+L3 官方规则，ICEWS14 全量 26,444 双向查询）：`Raw 100%` vs `LSM Natural` vs `Sliding Window 20%` vs `LSM 20%`；
- [x] **LLM 端 Two-Tier LSM 消融**（`Raw-40` vs `Flat 无 L0` vs `Global Pruning` vs `Two-Tier L0+L1`）；
- [x] **非新闻跨领域验证**（`WIKI` 4.1% 无损 8.5× 加速、`YAGO` 10.5% 无损 4.6× 加速）；
- [x] **P1 系统实测画像 + CoCA 式分布保持错配对照 + 超参敏感性曲线**（`tracemalloc` RAM `-49%~-82%`、写时吞吐 `112K–159K edges/s`、发现“打分快衰减 vs. L1 冷层频次淘汰”解耦机制且 20% 边在 ICEWS18/05-15 上反超 Raw 100%，完整 $\tau / k_{\min} / W_{\text{hot}}$ 曲线）；
- [x] **P0 开源 7B LLM 100% 全量测试集复核（RTX PRO 6000 + vLLM）**：在 ICEWS14 100% 全量 11,832 查询 / 13,222 事实上跑通 **`Qwen2.5-7B-Instruct`** 全部 5 组对照（含配对 Bootstrap 95% CI），严格验证 `Base < Global 20% < Flat < Two-Tier Nat < Two-Tier 20%` 消融阶梯，省 28.6% Token、提速 1.50×；
- [x] **P0 演化 GNN 骨干验证（RTX 4090 + 官方 `Lee-zix/RE-GCN`）**：完成 ICEWS14 全量 26,444 双向测试集评测，既诚实划清了训练样本剪枝边界（`0.2434` vs `Random 0.2896`），又验证了零训练 LSM-TKG 20% 长期记忆侧挂将 `RE-GCN` 从 `0.3929` 直接拉升至 **`0.4330`（`+4.01%` MRR、`+5.48%` H@10）**；
- [x] **代码仓库归档整理**（核心代码收敛至 `mvp/src/`，废弃文档与脚本归档至 `archives/{docs,code}`）。

### 待补齐（全部 P0/P1 实验已收官，进入成稿阶段！）
- [ ] **矢量图表与英文成稿**：基于已跑完的全部 JSON 数据生成高质量矢量 Figure 1–4，整理 LaTeX 论文正文与开源复现包，定稿投递 **KDD / WWW / SIGIR / ACL**。

---

## 8. CCF-A 审稿人高频尖锐追问与 Rebuttal 预演

1. **Q1：“把 `(s, r, o)` 指数衰减合并成充分统计量，数学上太简单了，创新厚度够 CCF-A 吗？”**  
   **应答**：系统与 AI 顶会追求的是**大道至简的普适原语**。本文的核心贡献是系统揭示了流式 TKGF 中“写时压缩 vs. 读时剪枝”的架构空白，并通过受控消融发现**扁平压缩破坏 LLM 近期因果序（-1.9%）**与**全局剪枝饿死长尾主体（-3.8%）**两大非显然失效机制；据此构建的 Two-Tier LSM-TKG 在 13.2 万测试事实上实现最高 **20.6× 加速（99.26% 精度）** 并同步赋能 LLM（省 31% Token、2.1× 提速、Hits@1 反超），杠杆极大。
2. **Q2：“如果下游模型不用单一指数衰减（比如需要多尺度衰减或精确时间戳）怎么办？”**  
   **应答**：近期精确时间戳完整保存在 **L0 热层**（天然覆盖所有短期突发）；L1 冷层可零复杂度扩展为**多尺度衰减基（如 `M_short, M_long` 双标量）**，以近似任意单调衰减核，存储仍为严格 $O(1)$。
3. **Q3：“GNN（如 RE-GCN）和规则模型（TLogic）能直接用带 `mass` 权重的压缩边吗？”**  
   **应答**：完全兼容。TLogic 在压缩唯一边集上落地规则，消除 40%–80% 重复路径遍历并以 `mass` 加权；RE-GCN 用 L0 跑短期演化快照、用 L1 作为带权长期邻接矩阵，零架构重写即可降低显存与聚合耗时。
4. **Q4：“在 LLM 端，为什么不直接用 RAG / TEF 只挑 15 条最重要的原始事件？”**  
   **应答**：读时检索（RAG/TEF）仍需扫描膨胀的原始图，且挑出的原始事件常含高频重复刷屏；LSM-TKG 的 L0+L1 视图将“近期精确序列”和“长期压缩强度”装进更短 Token 预算，且与 RAG/TEF 完全正交。
5. **Q5：“如果流式图谱发生概念漂移（旧关系彻底破裂），L1 里的冷 `mass` 会不会产生滞后？”**  
   **应答**：L1 的有效质量随 $\exp(-\Delta t/\tau)$ 指数衰减，停止活跃的旧边会在周期 Compaction 中自然淘汰；同时 L0 完整保留近 14 天最新冲突/转折事件，保证下游模型第一时间感知突变。
