# ICLR 2027 高分论文：论证结构、表达模板与实验设计

分析日期：2026-11-17（北京时间）。本报告是研究写作与实验设计分析，不是录用预测。

## 阅读范围与证据等级

“所有高分论文”在这里限定为此前讨论的 **2026-11-06 初审评分快照中，审稿均分 ≥3.5/4 的全部 38 篇**，不声称覆盖后续新增或改分的投稿。筛选使用原始评分数组，而非四舍五入后的展示均分。其中 3 篇当时只有 2 份评分，不能将其均分与更多审稿人的均分视为同等稳定。

本次核对了 38 篇的作者摘要字段；其中 8 篇进一步查阅了完整 PDF 中的引言、方法、实验或证明概要及相关附录。这 8 篇是 Context Language Models、Latent Taxonomies、Matryoshka Language Model Suites、Periodic Weak Spots、Variable-Width Transformers、CoCA、Dion3、Tree Search With Distributional Predictions。全文查阅不等于独立复现或逐行证明核验，其余 30 篇只能作摘要层面的结构分析。逐篇卡片明确标注证据等级。

评分来自公开快照；摘要来自 Paper Copilot 对 OpenReview 作者字段的镜像。技术内容以作者原文为分析对象，不采用第三方评论作为技术结论。可获取全文者进一步用作者 arXiv PDF 核对。摘要镜像与 arXiv 可能属于不同修订版本，本文避免拼接版本间的数值。没有系统读取全部原始审稿意见，也没有低分对照组，因此不能证明下面这些表达或实验设计“导致了高分”。

此前讨论过的 The Missing Primitive 在该快照中为 4/3/3，均分 3.33，不计入这 38 篇。本次附送的 8 篇 PDF 均来自上述 ≥3.5 集合；PDF 集合明确列于文末。

## 1. 可以复用的完整逻辑

有价值的学术包装，是让读者准确理解贡献及其证据。可以先写完下面六句话，再决定方法名称和论文结构：

1. **现有决策是什么？** 人们据什么指标、假设或流程判断系统有效？
2. **它遗漏了什么区别？** 两种本来不同的状态，为何被同一个分数或操作混在一起？
3. **你的中心命题是什么？** 用一句可以被实验反驳的话表达发现。
4. **方法改动针对什么？** 新操作与刚才的区别有何直接联系？
5. **什么证据最有辨别力？** 哪个对照能区分你的解释与最强的替代解释？
6. **读者应改变什么决策？** 改变测量、训练、部署、预算分配还是理论适用条件？

这不是要求所有论文都有因果机制或闭合理论。它要求每个核心主张找到适合自己的证据。

| 论文类型 | 中心贡献 | 最关键的证据 | 不应强求的内容 |
|---|---|---|---|
| 现象与诊断 | 以前被混淆的行为可以被区分 | 受控对照、可重复规律、针对替代解释的干预 | 必须再提出一个刷新榜单的方法 |
| 方法 | 新设计在目标约束下改善结果 | 强基线、公平预算、关键设计对照、适用范围 | 每个工程选择都有完整理论 |
| 系统 | 具体瓶颈得到解决 | 实测成本、规模曲线、质量保持、部署条件 | 用 FLOPs 直接代替实际吞吐 |
| 基准与平台 | 新能力或新失效模式变得可测量 | 构念定义、可验证任务、协议可靠性、区分能力 | 任务量越大就自然越有贡献 |
| 理论 | 更准确的条件、界限或算法保证 | 定理假设、上/下界、关键反例或构造 | 必须增加大量真实模型实验 |

## 2. 八种叙事结构：按证据选择，不按流行词选择

下列分类是本报告的归纳，允许一篇论文属于多个类别，不是作者自报标签。

| 叙事结构 | 如何组织 | 对应论文例子 | 适用前提 |
|---|---|---|---|
| 被平均值隐藏的结构 | 总体表现正常 → 按关键坐标分解 → 暴露规律性失效 → 改变评测方式 | Periodic Weak Spots；WBench；CoCA | 分组变量有科学意义，且不是事后只挑最差切片 |
| 两个概念的分离 | 常被等同的 A/B → 构造能区分二者的条件 → 解释各自作用 | Latent Taxonomies；Drift Is Not Enough；Feature Formation | 测量确实对应不同概念，不能仅改名称 |
| 改变系统的基本操作 | 外置固定流程 → 可学习的基本操作 → 推导多种自然用途 | Context Language Models；EWS | 多种用途共享同一个改变 |
| 固定资源的重新分配 | 总量不变 → 分配方式改变 → 同预算性能与成本曲线 | Variable-Width；Matryoshka；Sparse Multi-Landmark | 资源口径清楚，避免额外训练混入 |
| 信息保留与对齐 | 已有信号被汇总、错配或浪费 → 保留结构 → 对准更新对象 | CoCA；SoupFold；CAMVC | 证明对应关系有用，区别于更多数据或更多模型 |
| 理论边界与条件修正 | 常见条件不足 → 找到反例/障碍 → 给出成立条件或更紧界 | Asynchronous Optimization；Anti-Distillation；Contrastive VC | 原定理与新问题的假设范围清楚 |
| 工作流程与评测协议修正 | 训练/评测代理任务 → 真实部署要求 → 显式刻画二者差距 | OSWorld 2.0；DTap；Web2LongTraj | 真实任务的新增困难可定义、可检验 |
| 统一瓶颈的分层解决 | 同一个瓶颈在算法、实现、通信等层面出现 → 各层对应一个设计 | Dion3；VolS-GS；OSFAL | 每个组件都能说明解决了哪项约束 |

不要由这些例子推断“高分论文必须方法简单”。Dion3 和若干多视图工作都有多个组件。可复用的要求是：**组件之间有共同问题，每项复杂度都能找到其承担的作用。**

## 3. 八篇全文样本中最有用的技巧

### 3.1 Variable-Width：共享规律不等于共享最优点

论文探索不同层宽分配，用相对深度和相对宽度重新表达参数，在小规模模型上比较后固定后续配置。§3.3 明确说没有一个参数对在所有规模上始终最好，强调的是归一化后较一致的趋势。[原文](https://arxiv.org/html/2606.18246v1)

可迁移做法：先区分三种结论——规律相近、某个固定配置可迁移、存在统一最优公式。前两者可以独立构成贡献，不需要冒称第三者。若配置已由开发集或既有扫描选出，就如实说明选择来源，再用未用于选择的条件验证。

成本表述也值得学习：其约 22% FLOPs 降幅来自拟合的等损失曲线，不能写成实际训练时间下降 22%；论文还讨论了异构宽度的 kernel 与并行开销。

### 3.2 Periodic Weak Spots：让解释产生可干预的预测

作者把检索性能按压缩窗口内相位分解，并对相关注意力组件做干预。尤其有辨别力的是：若 gate 的位置偏好参与形成相位弱点，循环移动偏好后，性能曲线应相应平移；论文在选定模型中检验了这一预测。[原文](https://arxiv.org/abs/2609.36322)

可迁移做法：观察“两个量相关”之后，先问能否在基本任务不变时改变其中的结构，使结果按预期方向改变。这里支持的是相关机制的因果贡献，不是宣布它是全部失效的唯一原因。你的论文若只能完成行为诊断，也可以停在该贡献层级。

### 3.3 Latent Taxonomies：把无法控制的历史变成可控制的实验变量

作者使用伪词实体与属性，将已知层级结构混入真实语言模型的继续预训练，比较同类与跨类的属性迁移，并观察训练过程及表征。这样避免仅用自然实体时难以控制的既有共现知识。[原文](https://arxiv.org/html/2610.15836v1)

可迁移做法：受控实验负责辨别解释，现实条件负责检验适用性，两者承担不同任务。固定数据预算下“大模型归纳更弱”的发现也示范了如何保留反直觉结果，同时写清条件。不能据此概括为模型越大越不会推理。

### 3.4 Context Language Models：一个基本改动，多个可检验后果

将上下文变为模型可编辑的文件，让上下文管理成为模型行为；零样本使用、策略学习与服务优化围绕同一接口展开。原文把重新预填充等成本纳入核算，而非只比较输出 token 数。[原文](https://arxiv.org/abs/2609.37725)

可迁移做法：先找能统一各部分的操作，再展示它在不同层面的结果。多个实验最好回答同一原则带来了什么，而不是分别证明几个互不依赖的模块有用。本文摘要镜像与 arXiv 在一项 held-out 提升上存在版本差异，因此这里不拼接具体提升数字。

### 3.5 Matryoshka：先确定应该优化的对象

论文把优化对象从一个模型扩大为多尺寸模型套件。共享训练和推测解码的收益都围绕套件结构；实验同时提供等训练 token 与等 FLOPs 参照，并在较小规模研究结构选择。[原文](https://arxiv.org/html/2608.09703v1)

可迁移做法：如果实际交付的是多个检查点、多个任务版本或整个 agent 流程，成本单位也应与交付对象一致。小规模实验适合排除设计选项；最终效果仍要在目标规模确认，不能把小规模机制自动外推。

### 3.6 CoCA：保留分布、打乱对应关系；拆开收益与损害

CoCA 把 rubric 的 criterion 级结果用于信用方向与预算，把 criterion 诱发的分布变化用于 token 相关性。其 Shuffled 对照保留聚合 token advantage 的分布，破坏其与响应 token 的对应关系。另分别统计原本未满足条件的 correction 与原本已满足条件的 regression。[原文 PDF](https://arxiv.org/pdf/2610.17733)

可迁移做法：相较于“删掉模块”，错配对照更能检验结构信息本身是否有用。总分提升可以拆为修正与退化，但两个比例分母不同，不能直接相减当作净收益。打乱后的下降支持对应关系的重要性，不足以唯一识别所有内部机制。

### 3.7 Dion3：多组件也可以是一条完整叙事

论文围绕正交化优化器的计算和通信开销，连接算法、kernel、更新规则和通信批处理，并分别展示成本贡献与模型质量。摘要中的约 6 倍加速针对 optimizer step，不是整个训练过程。[原文](https://arxiv.org/abs/2608.11612)

可迁移做法：给多组件方法制作“瓶颈—设计—测量”对应表。只要论证单位是统一的瓶颈，就不必为了表面简单而删除必要组件。报告总收益时，不能把不同条件下的局部倍率相乘。

### 3.8 Tree Search：理论论文不必模仿大模型实验论文

论文在预测分布不一定准确的条件下研究树搜索，提供算法保证及相应下界，再以真实和合成树补充查询开销实验。[原文](https://arxiv.org/abs/2609.32260)

可迁移做法：理论贡献要先定义问题、误差与复杂度口径，再展示改进所在。对于经验方法论文，可借鉴其“理想条件与误差退化分开说”的清晰度，无需照搬完整最优性证明的工作量。

## 4. 一套有辨别力的实验设计菜单

以下是本报告的实验建议，不表示 38 篇都执行过这些实验。选择能影响核心结论的少数项即可。

| 技巧 | 要排除的替代解释 | 最小设计 | 最有用的展示 | 常见误用 |
|---|---|---|---|---|
| 最强简单替代 | 收益只来自缩放、温度、更多步骤或更多输入 | 与能模拟主要效果的简单方法比较；匹配关键预算/保留率 | 效果—代价或收益—保留率曲线 | 只打败明显弱的默认基线 |
| 交叉因子 | 新数据与新算法同时改变，贡献不清 | 旧/新数据 × 旧/新算法，条件可行时形成 2×2 | 四格表及交互效应 | 三个格子冒称完整因果分解 |
| 保持分布的错配 | 只是权重波动或正则化带来收益 | 保留权重、幅度或输入统计，打乱对应关系 | 原配/错配/均匀三组 | 错配引入大幅 OOD 后仍作唯一机制结论 |
| 修正—退化分解 | 总分掩盖收益来源和副作用 | 对同一样本记录前后预测状态 | 转移矩阵、修正率、退化率 | 比例分母不同却直接相减 |
| 条件曲线 | 平均数掩盖结构性薄弱区 | 对自然有意义的难度、证据、长度等坐标分层 | 曲线或二维相图，附样本数 | 根据测试结果专挑有利切片 |
| 定向干预 | 解释只是相关 | 改变结构变量并提出方向性预测 | 干预前后曲线是否按预测移动 | 单一干预被说成唯一机制证明 |
| 固定配置迁移 | 每个数据集都重新挑最好参数 | 开发条件选定后，固定到未用于选择的条件 | 同一配置的逐域结果 | 把事后选择称为无标签或预先固定 |
| 约束一致比较 | 两种方法的资源或质量目标不同 | 按主张选择等 token、等 FLOPs、等调用或等质量 | Pareto 曲线与实际使用点 | 默认所有资源维度能同时匹配 |
| 边界实验 | 方法被叙述为无条件有效 | 一个有科学意义的弱效/失效条件 | 随条件变化的趋势 | 将随机负结果事后包装成预测成功 |
| 小规模定位、大规模确认 | 把所有消融搬到最贵条件 | 低成本筛设计，目标规模保留决定性比较 | 两阶段结果及差异 | 未验证就宣称尺度无关 |

### 四格交叉设计应该怎样解释

设结果为 Y(D,M)，D 表示数据或信息源，M 表示方法：

| | 旧方法 M0 | 新方法 M1 |
|---|---|---|
| 旧数据/来源 D0 | Y00 | Y01 |
| 新数据/来源 D1 | Y10 | Y11 |

方法在新数据上的增量为 Y11−Y10；数据在旧方法上的增量为 Y10−Y00；交互量为 (Y11−Y10)−(Y01−Y00)。这些是受该实验设置约束的比较，不应自动称作所有场景下的因果效应。若某格没有科学含义，使用匹配对照并说明无法辨别的部分，不为凑矩阵创造不合理方法。

### 修正与退化的精确记账

在相同 N 个二元判定样本上，设 n01 是从错到对，n10 是从对到错，则准确率净变化为 (n01−n10)/N。修正率 n01/N_initial_wrong 与退化率 n10/N_initial_correct 的分母不同；它们解释变化方式，不能直接相减。对长音频，若同一录音产生多个问题，配对区间应考虑录音内相关性；小幅结论优先给出配对差值及其不确定性，避免只列两个独立误差条。

### 优先级与停止条件

| 等级 | 选择标准 | 典型工作 | 何时可以停止 |
|---|---|---|---|
| P0 | 结果可能推翻中心贡献或改变归因 | 强简单基线；数据/方法混杂；协议或指标错误；选择泄漏 | 主要替代解释得到直接比较，主张范围明确 |
| P1 | 支持论文已经声称的迁移或机制 | 一个独立设置；固定配置；一个对应关系对照；关键边界 | 已覆盖所声称的变化轴 |
| P2 | 提高解释性与可读性 | 修正/退化；成本分解；少量有代表性的案例 | 不再改变主要判断 |
| P3 | 仅增加结果数量 | 更多相近模型；重复证明同一结论；大规模无假设扫描 | 通常不启动 |

优先级由缺口决定，不由实验名称决定。对于机制论文，某项干预可能是 P0；对于只主张实用改进的方法论文，同一干预可能是 P2。已有证据足够支持准确限定的主张时，应停止扩张实验。

## 5. 可复用的表达结构

下面英文句子均为新写的模板，并非论文原句。方括号只能填入已有证据支持的内容；模板本身不产生发现。

### 摘要六句

1. `Current [systems] are evaluated by [metric], but this measure does not distinguish [A] from [B].`
2. `We study this distinction by [controlled comparison] while holding [key factors] fixed.`
3. `We find that [specific result] under [scope].`
4. `Motivated by this finding, we introduce [method], which [one concrete operation].`
5. `Across [independent settings], the method [measured benefit] at [matched constraint].`
6. `These results suggest that [specific design or evaluation practice] should account for [identified factor].`

没有提出方法的诊断论文，可将第 4 句换成测量协议；理论论文应将第 2–5 句换成设定、关键条件、保证及与既有结果的差异。

### 引言的四段功能

第一段：从实际决策与其误差代价开始，迅速界定问题。第二段：说明既有方法为何不能区分关键情况，以一个最清楚的例子或结果展示。第三段：给出中心命题与主要操作，解释设计为什么针对该问题。第四段：按贡献列证据，每项对应可在正文定位的结果。

“提出方法、做了大量实验、获得最好结果”三条通常没有增加信息。更有效的贡献清单分别陈述：识别了什么区别、实现了什么新操作、证据把结论支持到什么范围。

### 八种句式及使用门槛

| 用途 | 英文模板 | 使用条件 |
|---|---|---|
| 量化区分 | `The same aggregate score can arise from substantially different [behaviors].` | 有同分或相近分数下不同表现的证据 |
| 纠正推断 | `An improvement in [A] alone does not establish an improvement in [B].` | 明确定义 A/B，不能偷换概念 |
| 对应关系 | `The gain depends on how [signals] are matched to [targets], beyond their marginal distribution.` | 存在保持分布的对应关系对照 |
| 强基线后剩余增量 | `At matched [constraint], [method] improves [outcome] over [simple alternative].` | 两种方法实际满足同一约束 |
| 共享规律 | `The normalized coordinates reveal a similar trend across [settings], although their optima differ.` | 多设置趋势得到展示，承认最优点差异 |
| 固定迁移 | `We select [configuration] using [development source] and keep it fixed for [evaluation settings].` | 实际选择流程如此；旧结果不可改写成预注册 |
| 条件性有效 | `The benefit is concentrated in [regime] and decreases when [condition].` | 边界来自完整报告，不隐去反例 |
| 保守机制 | `The intervention supports a contribution of [mechanism] to [effect] under [conditions].` | 有干预；不宣称唯一或完整解释 |

### 标题的五种可复用形式

- 现象：`[Memorable phenomenon]: [precise technical scope]`。
- 概念分离：`Separating [A] from [B] in [setting]`。
- 测量：`Measuring [unmeasured property] under [constraint]`。
- 设计：`[Method name]: [operation] for [problem]`。
- 条件修正：`When Does [assumption] Suffice for [goal]?`。

标题先服务于贡献辨识，再追求记忆点。尽量避免在证据有限时使用 universal、fully、eliminates、guarantees 等绝对词，也不要只用 toward 等词稀释已经测实的发现。

## 6. 图表与正文的分工

| 位置 | 应让读者迅速看懂的内容 | 推荐呈现 |
|---|---|---|
| Figure 1 | 为什么旧评测或旧操作不足；新操作改了哪里；最关键的结果 | 一个可见差异 + 简洁操作图 + 一项主证据，避免堆小字 |
| 主结果表 | 在目标约束下方法是否有用 | 强基线、准确预算、绝对差值；均值不要掩盖任务差异 |
| 决定性对照 | 收益为何不能被最强简单解释完全替代 | 配对点图、三臂对照或交叉表 |
| 稳定性图 | 哪些趋势稳定，哪些最优点变化 | 归一化坐标的曲线/热图，保留完整扫描和选择规则 |
| 成本图 | 改善发生在何种代价上 | 质量—实际成本曲线；理论成本和实测成本分开 |
| 边界图 | 哪些条件下收益减弱或消失 | 有科学意义的条件轴，附样本数和不确定性 |
| 附录 | 复核而非隐藏主张 | 完整协议、全网格、训练种子、额外案例、详细推导 |

主文应按读者的疑问排序，而不是按项目实施时间排序：问题成立吗 → 方法有效吗 → 简单解释能解释吗 → 结论能支持到哪里。涉及核心贡献的新颖性边界或明显失败条件，不宜只埋进附录。

## 7. 对音频证据、模型更新与 Agent 研究的迁移

这里只给研究设计建议，不据历史记忆判定你最新稿件是否已经完成某项实验。

| 研究主线 | 最合适的主叙事 | 决定性区别 | 优先考虑的证据 | 需要控制的外推 |
|---|---|---|---|---|
| Silent Twins 类诊断 | 任务收益与训练音频的必要性分离 | 移除训练音频后仍获得的收益，与推理时使用特定录音的程度不同 | 匹配训练干预；推理时真实/失配证据比较，分别解释 | 静音训练有效不等于模型完全不听音频 |
| STS 类更新方法 | 依据诊断构造更新，并检验超出简单缩放的增量 | 有害方向抑制、整体更新缩小、源域收益保留 | 强 scaling 对照；一致保留率下的比较；固定配置迁移 | 少数任务上的局部优势不等于普适优越 |
| 异构共识或蒸馏 | 信息来源、对应关系与可迁移学习 | 来源更多、来源不同、权重更好三者 | 与最强单源、等预算同源多视图比较；必要时做对应关系对照 | 推理集成收益不自动等于学生训练收益 |
| CabinBench 类评测 | 回答能力、证据获得、证据引用和拒答可分别测量 | 答对与可追溯证据链不同 | 可答/不可答定义、证据来源、预算与协议一致性；逐阶段失败分解 | 工具回传或引用映射错误不能归因于模型推理 |
| 音频 Agent 方法 | 固定听音预算下的证据获取策略 | 输入更多、切片更细、检索更准确、推理更好 | 同预算策略比较；实际访问记录；端到端与阶段指标 | 名义预算一致不保证实际听音与可用信息一致 |

尤其值得进一步全文核对的是 P25 **Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning**。其作者摘要提出，用基座模型 text-only 激活估计子空间，再投影微调更新以抑制文本捷径。这与你的证据依赖和更新干预主题接近，但本次未获取全文，不能据摘要判定它与 Silent Twins/STS 的具体关系、时间优先权或完全重合。可用的比较轴是：干预对象、参照信号来源、投影或减法的定义、训练/推理成本、评测目标。摘要中的主张也不能直接移植为自己的已证结论。

对当前写作最有实际价值的选择是：每篇稿件确定一个中心命题、一个最强替代解释、一项能区分它们的对照，再围绕其组织已有结果。只有新的实验会改变中心判断时，才提高优先级。

## 8. 逐篇阅读卡片

以下卡片覆盖该快照全部 38 篇。“作者内容”概括已读取原文；“可复用设计”是本报告建议，不暗示作者已经执行；“边界”说明目前阅读证据能支持到哪里。

### P01. Context Language Models

初审：4/4/4；均分 4.00；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=U1ObEVC4A7)

- **叙事结构：** 基本操作重构。
- **作者内容：** 把上下文管理变成模型可执行的编辑操作，并围绕它讨论零样本使用、策略学习及缓存效率。
- **可复用设计：** 先展示一个基本操作，再验证它带来的学习与部署后果；成本计入上下文修改后的重新预填充。
- **边界：** 多任务结果分别依赖具体模型和预算；摘要修订版与 arXiv 个别数字不同。

### P02. Latent Taxonomies: How Property Induction Develops in Language Model Pre-training

初审：4/4/4；均分 4.00；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=m5TLPK0U7O)

- **叙事结构：** 概念分离与受控学习。
- **作者内容：** 用可控的实体—属性层级研究类别归纳如何在继续预训练中形成，并比较行为与内部表征。
- **可复用设计：** 用未见过的命名和可控共现区分记忆与迁移；同时考察数据预算、规模与学习阶段。
- **边界：** 大规模模型归纳较弱的结论有固定数据预算等条件，不能概括为规模普遍有害。

### P03. Zero-Shot Control with Gaussian Representations and Test-Time Adjustment

初审：4/4；均分 4.00；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=WeUNn9rlIi)

- **叙事结构：** 表示几何与检索分解。
- **作者内容：** GLDSF 改善 successor features 的表示几何，再在预训练策略族中进行测试时调整。
- **可复用设计：** 将表示质量与检索策略拆成两个可单独评估的环节，列明是否更新参数或增加环境交互。
- **边界：** 零参数更新不代表零计算成本；本次只有摘要证据。

### P04. Bridging the Gap Between Homogeneous and Heterogeneous Asynchronous Optimization Is Surprisingly Difficult

初审：4/4/4/3；均分 3.75；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=XsOXBiKamY)

- **叙事结构：** 不可能性与充分条件。
- **作者内容：** 常见一阶、二阶相似性及弱插值不足以消除异步优化的异质性代价；另给出条件组合下的改进保证。
- **可复用设计：** 分别说明哪些常见假设不够、添加什么条件后结论成立；让反例成为贡献的一部分。
- **边界：** “最小条件”必须在论文明确的理论框架内理解。

### P05. Allocation-Dependent Distortion for Fair Clustering Ensembles

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=V84yBc0EgP)

- **叙事结构：** 目标函数与公平性条件。
- **作者内容：** 群体分配比例直接影响对应失真；分析显示完整目标并不保证差异总是单向减小，实证呈现所测数据上的收益。
- **可复用设计：** 把无条件断言收缩为有解释力的条件结论；区分固定失真分析与完整优化过程。
- **边界：** 不能将目标含公平项等同于保证所有情况下公平性改善。

### P06. Books, Copyright, and the Future of Foundation Models: An Empirical Study of Fiction in Pretraining

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=NpBFkL2BTm)

- **叙事结构：** 数据价值的受控比较。
- **作者内容：** 固定 token 预算预训练不同书籍/网页配比模型，研究小说数据作用及合成替代。
- **可复用设计：** 把数据来源作为实验因子；比较下游收益之外的可归属性等后果。
- **边界：** 这是训练数据的实证研究，不能直接推出法律许可或权利归属。

### P07. Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descen

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=qcR1vctbGZ)

- **叙事结构：** 基本算子替换。
- **作者内容：** 以约束集与局部球交集上的线性最小化替代投影步骤，发展多种条件下的收敛理论。
- **可复用设计：** 清楚写出旧算子、新算子和理论改变；理论贡献可用小实验说明而不伪装成大规模应用突破。
- **边界：** 免投影不等于每类约束上的新子问题都更便宜；摘要明确贡献主要为理论。

### P08. CURVSPREAD: CRITICAL CONFINEMENT FOR HYPERBOLIC GRAPH SELF-SUPERVISION

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=ZD2jXlzQ4b)

- **叙事结构：** 几何坐标与临界条件。
- **作者内容：** 区分 wrapped 与 intrinsic 分布；推导受限强度相对于双曲体积增长率的阈值，并检查跨几何设置的响应。
- **可复用设计：** 若理论真正给出归一化坐标，用跨条件曲线检验预测，而非只展示最优超参。
- **边界：** 不要将理想分布阈值与训练编码器所有行为完全等同；本次未核对全文证明。

### P09. Co-folding with a Soup of Representations

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=Jn7WiQ9LtS)

- **叙事结构：** 互补表示的迁移。
- **作者内容：** SoupFold 把多个 co-folding 模型的 pair representations 映射到公共空间，在冻结原模型下组合。
- **可复用设计：** 把互补性的作用位置说清楚：输出、表示或更新；建议额外区分更多来源与同预算同源多视图。
- **边界：** 后一项是本报告建议，不能据摘要断言论文已经做过该对照。

### P10. DecodingTrust-Agent Platform (DTap): A Controllable and Interactive Red-Teaming Platform for AI Agents

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=q1jd5DsPfx)

- **叙事结构：** 可控评测基础设施。
- **作者内容：** DTap 提供多领域 agent 仿真环境、自主红队与按安全策略验证结果的评估链。
- **可复用设计：** 贡献可以是使问题可重复测量的环境、干预和判定协议；按失效种类组织结果。
- **边界：** 平台规模与自动 judge 数量本身不足以证明现实外推或判定正确率。

### P11. Drift Is Not Enough: A Diffusive Floor for Gradient Propagation in Recurrent Networks

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=X4lPQWX5Ds)

- **叙事结构：** 均值与波动分离。
- **作者内容：** 在特定随机动力系统框架中区分梯度的长期漂移与有限时域波动，并研究同时约束两者。
- **可复用设计：** 当现有标量只控制第一阶行为时，研究残留波动及其任务后果。
- **边界：** 渐近理论有其过程与模型假设；不能由“零漂移不够”推成所有模型的普遍不可能性。

### P12. Extending SSMs with the Exponentially Weighted Signature

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=8vm8TVPHjv)

- **叙事结构：** 统一表示与可退化特例。
- **作者内容：** EWS 将 SSM 纳入深度一的特例，再通过时钟、生成器与更高阶项扩展表达能力。
- **可复用设计：** 用可验证的退化关系解释新方法与旧方法；各扩展轴应对应不同任务需求。
- **边界：** 统一表示不意味着所有被包含模型在优化与成本上等价。

### P13. Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=WynVXMD98I)

- **叙事结构：** 目标改变与优化景观。
- **作者内容：** 在高斯混合模型的明确条件下，将 Fisher divergence 的期望从 teacher 改到 student，得到新的全局收敛结果。
- **可复用设计：** 解释一个目标层面的改动如何改变原有失败；实验应与定理条件形成对应。
- **边界：** 固定权重、协方差、初始化和分离条件都属于结论的一部分。

### P14. Is Preventing Model Distillation Possible? A Theoretical Perspective

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=ClRV6QBTCx)

- **叙事结构：** 可行与不可行边界。
- **作者内容：** 用学习理论形式化反蒸馏，区分依赖学习难度和服务器状态性的可防御与不可检测攻击情形。
- **可复用设计：** 把二元的大问题拆成由关键条件决定的可行性分类。
- **边界：** 不能将某类理论攻击/防御扩展为所有实际 API 的可行性结论。

### P15. Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=ZZ2jyq4qFC)

- **叙事结构：** 更弱假设与最优速率。
- **作者内容：** WISE 在上下文排队 bandit 中给出无需已知时域的速率保证，并放宽部分常用条件。
- **可复用设计：** 用“假设—保证”对照表突出新结果；专门测试旧条件失效但新条件仍成立的设置。
- **边界：** 这里优化的是队列长度 regret，不能与普通累计 reward regret 混用。

### P16. Matryoshka Language Model Suites

初审：4/4/3；均分 3.67；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=IgVNSa3MMg)

- **叙事结构：** 交付对象与共享成本。
- **作者内容：** 把多尺寸语言模型构造成嵌套套件，联结共享训练、蒸馏和推测解码。
- **可复用设计：** 按整个套件核算成本，同时提供等 token、等 FLOPs 参照；小规模定位结构选择。
- **边界：** 套件收益不等同于每个单模型在所有部署条件下都更快。

### P17. OSFAL: Orthogonal Cross-Spectral Feature Alignment and Layer-Localized Cross-View Learning for Any-Scenario Person Re-Identification

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=3WJt45k8b3)

- **叙事结构：** 异质困难分别处理。
- **作者内容：** OSFAL 对光谱差异采用正交对齐，对视角差异选择层级进行监督。
- **可复用设计：** 先证明困难的性质不同，再让各模块承担不同职责；避免“统一对齐”掩盖不同问题。
- **边界：** 摘要的主要实验来自 WHU-MARS，不能据 any-scenario 名称推断任意场景泛化。

### P18. OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=ddJW429f5j)

- **叙事结构：** 真实工作流与失败分类。
- **作者内容：** OSWorld 2.0 以长时、跨来源、有隐含状态和动态事件的流程评估 computer-use agents。
- **可复用设计：** 任务难度按现实约束定义；分别观察完成、部分进展、预算和失效阶段。
- **边界：** 得分取决于模型版本、步数及工具配置；低分本身不是基准价值的充分证据。

### P19. On the Stability and Convergence of Flow Map Training

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=YDa8hCw653)

- **叙事结构：** 经验技巧的动态解释。
- **作者内容：** 分析 flow map 训练中的 stop-gradient、归一化和重加权，联系连续动态与有限更新稳定性。
- **可复用设计：** 解释常用技巧何时必要，并把理论条件映射为可测的稳定区间。
- **边界：** 连续函数梯度流结论不能直接当作有限参数网络的无条件训练保证。

### P20. Optimal VC Dimension of Contrastive Learning With Margin

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=cRvwvthrBO)

- **叙事结构：** 界限收紧。
- **作者内容：** 对带 margin 的对比学习给出更紧 VC 维上界及匹配范围内的下界。
- **可复用设计：** 把与旧结果的差异定位到阶数、参数依赖和成立区间，而不是泛称更好理论。
- **边界：** 下界有 margin 与维度等条件；VC 结果不直接给出具体模型的实测泛化率。

### P21. Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression

初审：4/4/3；均分 3.67；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=2dhoYgHiC2)

- **叙事结构：** 平均值隐藏的条件规律。
- **作者内容：** 按压缩窗口内相位揭示检索差异，并在受控模型中检验组件作用及 gate 偏好平移。
- **可复用设计：** 用结构坐标重新组织性能；让机制解释产生可操纵的预测。
- **边界：** gate 专化是所测模型中的贡献因素，不是所有相位现象的唯一原因。

### P22. Reliable Correspondence Learning for Incomplete and Unaligned Multi-View Clustering

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=Lkq8S9i7Qm)

- **叙事结构：** 对应不确定性与错误传播。
- **作者内容：** CAMVC 处理缺失且未对齐的多视图数据，以软对应与可靠性控制后续学习。
- **可复用设计：** 将输入难度的两轴拆开：缺失程度与错配程度；检验方法在二者变化下的表现。
- **边界：** 多组件效果及每项机制需全文消融支持，摘要不能确认具体归因。

### P23. Rethinking Multi-View Clustering as Symmetric Incremental Reasoning

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=5PWu6Ds1fO)

- **叙事结构：** 融合过程重构。
- **作者内容：** VIR-SCI 把多视图融合表述为逐视图、逐特征的增量推理，并结合语义约束。
- **可复用设计：** 若用 reasoning 描述结构，应具体说明步骤间传递什么、为何有别于既有融合。
- **边界：** 摘要仅笼统报告全面实验，不能据此确认每项增量推理机制。

### P24. RoboBranch: Branching Exploration as a New Scaling Axis for Robot-Use Agents

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=TJteJVAzk1)

- **叙事结构：** 改变探索单位。
- **作者内容：** RoboBranch 从同一决策状态复制分支、执行多候选，并利用各分支结果更新任务指导。
- **可复用设计：** 让动作差异在相同初态下比较；区分分支宽度、总计算与并行耗时。
- **边界：** 相同状态复制依赖仿真条件，不能直接承诺现实机器人具有同样扩展性。

### P25. Suppressing the Shortcut Hidden Behind the Gains of VideoLLM Fine-Tuning

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=PPII4JrkqX)

- **叙事结构：** 训练收益与捷径分离。
- **作者内容：** VETO 的作者摘要称，利用基座 text-only 激活标定子空间，对微调更新做正交投影以抑制文本捷径。
- **可复用设计：** 用训练域收益与分布变化下的证据使用分别检验；与 Silent Twins/STS 比较干预对象和参照来源。
- **边界：** 仅摘要级读取，不据此判断具体算法等价、先后关系或完全覆盖。

### P26. Tight End-to-End Accounting for Differentially Private Synthetic Data

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=XDED9vSNBq)

- **叙事结构：** 统一核算精度。
- **作者内容：** 对异质隐私机制的组合给出更紧端到端核算，使同等隐私水平下可以减少噪声。
- **可复用设计：** 改进可以来自更准确地核算已存在的资源或风险；比较必须约束在同一水平。
- **边界：** 隐私定义与转换条件需保持一致，本报告不作实际隐私合规判断。

### P27. Training Honesty Adapters To Detect Deception In LLMs

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=gpt1K3Ia4D)

- **叙事结构：** 数据来源与监测器分离。
- **作者内容：** 使用 on-policy 数据训练 honesty adapter，并与相同数据及 off-policy 数据上的 probe 比较。
- **可复用设计：** 同数据换方法、同方法换数据能更清楚地辨别增益来源；条件可行时再补全四格。
- **边界：** 摘要中的三个比较不能自动称为完整 2×2；高检测分数不等于生成模型被变得诚实。

### P28. Uncertainty-Driven Trustworthy Multi-modal Information Bottleneck Clustering

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=n9zG3wmMK9)

- **叙事结构：** 不确定性与决策对齐。
- **作者内容：** UNIT-MIB 把不确定性压缩、语义融合与证据决策联系起来，并采用方向性对齐。
- **可复用设计：** 对多组件论文，逐项写明它解决的失效与对应测量，而非依靠理论名词数量。
- **边界：** 信息瓶颈或证据理论名称本身不保证可靠性；具体机制尚需全文核验。

### P29. Variable-Width Transformers

初审：4/4/3；均分 3.67；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=6pbC57phxh)

- **叙事结构：** 资源重新分配与经验规律。
- **作者内容：** 在参数量匹配下改变各层宽度分配；用归一化参数观察跨规模趋势。
- **可复用设计：** 清楚区分共享规律、固定配置可迁移与共享最优点；分别报告理论和实际成本。
- **边界：** 拟合曲线上的等损失 FLOPs 优势不等于同幅度墙钟加速。

### P30. VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=RWcRiQ45vV)

- **叙事结构：** 结构先验与受限解释。
- **作者内容：** VolS-GS 用可微传输求解器表示非局部次表面散射，使信息可在对象内部传播。
- **可复用设计：** 将欠缺的物理关系转为可计算路径；给模块的可解释性画出准确边界。
- **边界：** 从图像拟合的系数不等于测得真实材料参数，作者摘要也明确区分。

### P31. WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=PQdqz0vaG5)

- **叙事结构：** 多维能力评测。
- **作者内容：** WBench 将交互世界模型评测拆成画质、设定遵循、交互遵循、一致性和物理性。
- **可复用设计：** 避免单总分掩盖能力交换；给不同接口提供明确可比协议。
- **边界：** 多种自动指标仍需各自验证，维度齐全不等于 judge 无误。

### P32. WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention

初审：4/4/3；均分 3.67；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=lDfs80UfAL)

- **叙事结构：** 坐标统一与不确定性传播。
- **作者内容：** WorldRoPE 在公共世界坐标中描述 token 的概率几何支持，再对旋转嵌入取期望。
- **可复用设计：** 把不确定性显式传入已有操作，并验证退化为确定性方法的特例。
- **边界：** 这种几何不确定性不能直接等同于模型答案的概率校准。

### P33. CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning

初审：4/3；均分 3.50；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=BzSjz4MgZ3)

- **叙事结构：** 结构化信用分配。
- **作者内容：** CoCA 分开 criterion 的结果信用与 token 相关性；用 uniform、shuffled、shared 等分配对照分析。
- **可复用设计：** 保持边际分布而破坏对应关系；分别统计修正与退化，解释总分如何改变。
- **边界：** 其均分当时仅来自两份审稿；医学等 benchmark 改善不能被说成临床有效性证明。

### P34. Dion3: Full-Stack Orthogonal Updates

初审：4/4/3/3；均分 3.50；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=QZLw9EZ9KA)

- **叙事结构：** 统一瓶颈的分层优化。
- **作者内容：** Dion3 从正交化算法、实现、更新和通信共同减少优化器开销，并检查质量保持。
- **可复用设计：** 多模块围绕同一瓶颈展开；分解各层贡献及实际时间占比。
- **边界：** optimizer step 的加速不能写成整体训练的同倍率加速。

### P35. Sparse Multi-Landmark Supervision for Longitudinal EHR Survival Prediction

初审：4/3；均分 3.50；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=7pBmxUNjQK)

- **叙事结构：** 训练与重复使用的错位。
- **作者内容：** 以患者轨迹中的多个预测时刻训练，检验重复风险预测；控制更新数或 token 数等资源。
- **可复用设计：** 研究部署重复调用与训练单时点之间的差别；分别评估时间一致性和有信息的变化。
- **边界：** 两份初审评分；医学模型基准指标不等于临床部署收益。

### P36. Theory of Feature Formation, Expression and Reorganization in Quadratic Networks

初审：4/4/3/3；均分 3.50；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=oujY5QnNgb)

- **叙事结构：** 形成与使用分离。
- **作者内容：** 在二次网络中分别研究特征方向形成、强度表达及训练中的重组。
- **可复用设计：** 可测到表征存在与模型实际利用它是不同主张，设计应分别对应。
- **边界：** 二次网络、总体梯度流等条件不可省略，不直接证明大模型同样机制。

### P37. Tree Search With Distributional Predictions

初审：4/4/3/3；均分 3.50；证据等级：全文重点章节核对。[OpenReview](https://openreview.net/forum?id=zzqLU5eSbj)

- **叙事结构：** 误差稳健的算法保证。
- **作者内容：** 树搜索利用分布预测，同时分析预测不准时的查询复杂度，并给出匹配下界。
- **可复用设计：** 把良好预测的收益与错误预测的退化分别表述；实验服务于理论规定的复杂度。
- **边界：** 查询次数与端到端运行时间是不同指标，理论条件包括树结构参数。

### P38. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training

初审：4/4/3/3；均分 3.50；证据等级：作者摘要级分析。[OpenReview](https://openreview.net/forum?id=96sojUA2ug)

- **叙事结构：** 数据生产方式与长度结构。
- **作者内容：** Web2LongTraj 从网络问题求解记录构造轨迹，以依赖距离和任务组合两个轴扩展长度。
- **可复用设计：** 长轨迹不只按 token 数定义；分别控制预算并检查通用能力是否保持。
- **边界：** 来源约束与审核不自动保证所有轨迹可在真实环境执行。

## 9. 八篇原文 PDF 与来源

PDF 包仅含以下 8 篇作者原文，均位于该初审快照 ≥3.5 集合。它们是本次实际取得并重点查阅的样本，不声称是按分数独占的前八名；同分论文很多。匿名审稿版与 arXiv 版可能不同。

| 文件 | 原文 | 初审均分 |
|---|---|---|
| 01_Context_Language_Models.pdf | [arXiv](https://arxiv.org/abs/2609.37725) | 4.00 |
| 02_Latent_Taxonomies.pdf | [arXiv](https://arxiv.org/abs/2610.15836) | 4.00 |
| 03_Matryoshka_Language_Model_Suites.pdf | [arXiv](https://arxiv.org/abs/2608.09703) | 3.67 |
| 04_Periodic_Weak_Spots.pdf | [arXiv](https://arxiv.org/abs/2609.36322) | 3.67 |
| 05_Variable_Width_Transformers.pdf | [arXiv](https://arxiv.org/abs/2606.18246) | 3.67 |
| 06_CoCA.pdf | [arXiv](https://arxiv.org/abs/2610.17733) | 3.50 |
| 07_Dion3.pdf | [arXiv](https://arxiv.org/abs/2608.11612) | 3.50 |
| 08_Tree_Search_With_Distributional_Predictions.pdf | [arXiv](https://arxiv.org/abs/2609.32260) | 3.50 |

来源与追溯：

- [初审评分快照页面](https://shiqiangw.github.io/iclr-2027-scores/)，快照时间 2026-11-06 13:54:47 UTC；评分数据字段为 number/forum/title/ratings/conf/first。
- [评分原始数据](https://shiqiangw.github.io/iclr-2027-scores/data/papers.json) 与 [快照元数据](https://shiqiangw.github.io/iclr-2027-scores/data/site.json)。
- [Paper Copilot 原始作者字段镜像](https://github.com/papercopilot/paperlists/blob/main/iclr/iclr2027.json)，本次读取于 2026-11-17；仅使用标题、作者摘要等字段，未把机器生成评论当作论文事实。
- 各论文 OpenReview 原始链接见逐篇卡片；8 篇全文来源见上表。

复用时先填一页：中心命题 / 最强替代解释 / 决定性对照 / 主结果与成本 / 适用边界 / 读者应改变的决策。六项能互相对应后，再扩写摘要、引言与实验章节。
