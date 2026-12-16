# MoA 调研与 AgentRouter 架构1层结合方案

> 调研目标：摸清 MoA（Mixture-of-Agents，多模型自适应编排）现状与前沿，再评估如何融入 AgentRouter 的架构1层（模型选择层）。

---

## 一、MoA 现状

### 1. 原论文（Wang et al., ICLR 2025 · arXiv 2406.04692）

**核心思想**：用「分层多模型聚合」替代「单模型」，让多个 LLM 协作产出更高质量回答。

- **协作性（collaborativeness）**：LLM 在看到其他模型的输出后，生成质量会提升——**哪怕那些输出比它自己差**。这是 MoA 成立的根基。
- **两层角色**：
  - **Proposer（提议者）**：擅长产出「多样、有上下文」的参考回答（本身未必最强，但能提供不同视角）；
  - **Aggregator（聚合者）**：擅长把多份回答「综合」成一份高质量输出（即使输入比它自己差，也能保持/提升质量）。
- **分层结构**：l 层 × 每层 n 个模型；每层每个模型拿「上一层全部输出 + 原问题」生成；最后一层 1 个模型做最终聚合输出。
- **无微调**：纯 prompt（Aggregate-and-Synthesize 提示词），只用生成接口。
- **与 MoE 的关系**：MoA 是「模型级 MoE」（MoE 是激活级）。MoE 的「门控网络 + 专家」被一个 LLM 的「综合提示词能力」隐式替代。
- **关键发现**：
  1. **MoA 显著强于「LLM ranker」**（用聚合模型去「选」一个答案）——聚合者不是简单挑选，而是做「复杂综合」。这条直接挑战「路由 = 选最好的那个」的假设。
  2. 选模型靠两条：**性能** + **多样性**（异构模型 > 同模型多次采样）。
- **结果**：纯开源模型 AlpacaEval 65.1%（超 GPT-4 Omni 57.5%）；MoA-Lite（2 层）更省，质量仍 +1.8%。

### 2. 代码（GitHub：togethercomputer/MoA，Apache 2.0）

- `moa.py`：50 行最小实现（2 层，4 个参考模型 + 1 个聚合）。
- `advanced-moa.py`：3+ 层。
- `bot.py`：多轮交互 demo。
- 参数：`--aggregator` / `--reference_models` / `--rounds`（= 层数-1）/ `--temperature` / `--max_tokens` / `--num_proc`（并行）。

### 3. 商业应用（Together AI，及其他）

- Together AI 把 MoA 放进官方 **workflow patterns** 文档（docs.together.ai/build/agents/workflow-patterns/moa）——「给定 prompt，同时发给 4 个不同的开源 LLM，再聚合」。
- 现状定位：MoA 不是一个独立产品，而是**跑在推理平台上的「多模型编排 workflow 模式」**（平台出模型 API，编排逻辑由你按模板搭）。

---

## 二、MoA 前沿（2025→2026，一年内的关键演进）

| 工作 | 时间 | 核心贡献 | 与 AgentRouter 的关系 |
|---|---|---|---|
| **RouteMoA**（arXiv 2601.18130，venue 未核证）| 2026-01 | **动态路由 + MoA**：①「轻量 scorer」从 query 预测粗粒度性能、**不做推理**就筛出高潜子集；②「mixture of judges」用已有输出做自评/互评的**后验修正**；③「模型排序」按性能/成本/延迟平衡选模型。成本 **−89.8%**、延迟 **−63.6%** | **最直接对标**：几乎就是「AgentRouter 的 score 网络 + 排序」再叠加 MoA |
| **Efficient MoA Serving**（arXiv 2512.18126）| 2025-12 | 树形路由 + 自适应剪枝 + prefill-decode 重叠 | 服务侧优化，对应 AgentRouter 的 M3 延迟/服务层 |
| **CERA-MoA**（arXiv 2609.18779）| 2026-09 | 路由器和 agent **协同进化**（RL 闭环持续学习）| 对应 AgentRouter 的 M2 在线更新（闭环再往前一步）|

**前沿结论一句话**：MoA 从「全量多模型推理」走向 **「先用轻量 scorer 选子集，再聚合」**——即 MoA 正在「路由化」，而 RouteMoA 证明「路由 + 聚合」是当前最优解。

---

## 三、MoA 与 AgentRouter 的对比（关键差异）

| 维度 | AgentRouter 架构1层 | MoA | RouteMoA（桥接点）|
|---|---|---|---|
| 输出 | 选 **1 个**模型（排序列表里取 top-1）| 跑 **n 个**模型 + 聚合 | 选 **top-k 子集** + 聚合 |
| 决策器 | score 网络（learning-to-rank，学出来的）| 无（固定全量/人为选）| 轻量 scorer + judge 精修 |
| 延迟特性 | 单次推理（低延迟）| n+1 次推理（高延迟）| 子集推理（中，可控）|
| 质量来源 | 「选对」那个最强模型 | 「综合」多个模型（> 单模型，> ranker）| 两者叠加 |
| 多样性 | 排序不显式奖励多样性 | **多样性是关键**（异构 proposer）| 排序 + 多样性 |

**核心张力**：AgentRouter 的「质量-延迟帕累托」假设「质量 ↔ 模型档」，MoA 揭示「**质量还有一个来源：多模型综合**」——这不在 AgentRouter 当前的 score 特征里。

---

## 四、结合方案（把架构1层做得更好更扎实）

结合方向不是「用 MoA 替代路由」，而是 **「路由的产出从『1 个模型』升级为『1 个模型 或 1 个 top-k 子集』」**，落地为一个可选的「MoA 复合档」+ 一条「多样性」维度。

### 方案 A（推荐）：MoA 作为架构1层的「复合模型档」

1. **新增虚拟模型档 `MoA_{weak,medium,strong}`**：在模型画像里加一类「复合画像」——它不是一个真模型，而是「top-k 个 proposer + 1 个 aggregator」的编排描述。
2. **架构1层（router）输出不变（仍是画像排序）**，但画像池里多了「复合档」；当任务**质量优先、延迟不敏感**时，score 把「复合档」排到 top-1，执行层就落实为「调 k 个设备 + 聚合」。
3. **架构3层（agent 执行）加一个「聚合」分支**：RemoteChannel.call 若命中「复合档」，则依次调 top-k 设备 + 用 aggregator 模型综合（复用 MoA 的 Aggregate-and-Synthesize 提示词）。
4. **好处**：三层层层职责不变（决策/选设备/执行），只是「模型」的概念从「单模型」扩展成「单模型 或 复合档」，架构1层天然地学会了「什么时候该用 MoA 拼质量、什么时候老老实实选单模型」。

### 方案 B（把 MoA 的两条洞察补进 score/选择）

1. **多样性进排序**：MoA 证明「异构 proposer > 同质」。在架构1层给排序加一个「多样性」维度（选择 top-k 时尽量跨能力档/跨系列），避免 top-k 全是同系列模型。
2. **Proposer/Aggregator 分角色**：路由不只排「谁最强」，而是学「谁适合当多样 proposer、谁适合当强 aggregator」，为复合档的组件选择服务。
3. **后验修正（RouteMoA 的 judge 精修）**：M3+ 可加「轻量 judge 自评/互评」对 score 做后验修正——这正是 AgentRouter 现在缺的一环（score 是纯先验、跑完之后不再修正）。

### 方案 C（把 RouteMoA 当「对标的完整版」逐条对照）

RouteMoA = 「轻量 scorer（先验筛选）→ judge 精修（后验）→ 性能/成本/延迟排序（帕累托）」。AgentRouter 已有 1 和 3（score 网络 + 帕累托），**缺的是中间那步 judge 后验修正**。可把 RouteMoA 的三段式直接映射成 AgentRouter 架构1层的「先验 score →（可选）后验 judge → 帕累托排序」。

---

## 五、结论与建议

1. **MoA 是「聚合」不是「路由」**——它和 AgentRouter 架构1层是互补关系，不该替换，该是「路由选出来的子集再聚合」。
2. **最值得吸收的是 RouteMoA**——它证明「轻量 scorer + 子集选择 + 聚合」能在几乎不损质量的前提下省 89.8% 成本、63.6% 延迟；这正是「把架构1层做扎实」的路线。
3. **落地建议**：以「方案 A（复合档）+ 方案 B 的多样性/分角色」为最小可落地的第一步，把「复合档」作为 M3 之后的一个新里程碑（M3.5），不必打乱现有 M1→M2→M3 节奏。
4. **守弱提醒**：MoA 质量提升的代价是 n+1 次推理（延迟/算力/设备占用翻多倍），与 AgentRouter「端侧延迟敏感 + 帕累托」的定位有张力——所以它应该是**可选的「质量优先档」**，由 λ 旋钮控制何时启用，而不是默认全走 MoA。

---

## 六、最近半年 MoA 演进再分析（2026-06 ~ 12）

> 补充调研（2026-12 核）：用 arXiv API 搜 "mixture of agents"（共 61 篇，按提交时间倒序），重点看最近半年（2026-06~12）里真正做 MoA 核心的十几篇。核心发现：**社区在「纠偏」——一面拆穿「无脑多模型=更好」，一面用「路由/调度/角色/闭环」让 MoA 在特定条件下成立。**

### 6.1 前提澄清：MoA = 单设备多模型，AgentRouter = 多设备多模型

- MoA 原典 = 单平台（云）× 多模型（6 proposer + 1 aggregator 全在云 API，无所谓「设备」）；
- AgentRouter = 多设备 × 多模型（三档分布 jiuwen / synco）；
- 不冲突：AgentRouter 复合档 = MoA 的「多模型协作」再叠加「跨设备」这一层，比原典多一个「设备」维度。

### 6.2 五条主线

**主线 1：拆穿「多=好」（最关键）**

| 论文 | 核心发现 |
|---|---|
| PACE（arXiv 2611.17610）| 审计 9 个研究：debate/MoA 在「等 token 预算」下打不过 self-consistency；多数「多智能体增益」是「多采样」假象 |
| The Interaction Tax（arXiv 2608.23541, ICML 2026）| 全量互看输出让模型一轮内收敛、抹掉多样性；独立生成才保多样性 |
| Co-Failure Ceiling（arXiv 2606.27288）| 67 模型：组合增益被「同题全错率 β」封顶；增益来自「模型在不同题上错」，不是「多加模型」|
| Universe of Universes（arXiv 2609.15314）| 「收益函数 + 内爆阈值 θ*」：模型加到 N 之后整体性能开始下降 |

**主线 2：路由化（MoA 的正确打开方式）**

| 论文 | 核心 |
|---|---|
| RouteMoA（2601.18130）| 轻量 scorer 先验筛子集 + judge 后验精修 + 排序，省 89.8% 成本 / 63.6% 延迟 |
| Sufficient Compute（2610.02491）| 测「每 token 最小算力」，0.5B 复现 92-95% token → 喂路由 |
| Fusion-MoA（2609.26080）| 单 Executor 主写 + specialist 按需看压缩视图（0.4% token）|

**主线 3：服务 / 调度（端侧最相关）**

| 论文 | 核心 |
|---|---|
| Efficient MoA Serving（2512.18126）| 树形路由 + 自适应剪枝 + prefill-decode 重叠，延迟 −90% |
| MOSAIC（2606.03014）| 置信度感知自适应聚合：proposer 一致时跳过重 aggregator，2.7~3.4× 加速 |

**主线 4：闭环 / 协同进化**

- CERA-MoA（2609.18779）：router + agent 策略一起 RL 进化；
- Agon（2607.07690）：两模型互为 grader 的竞争式 RL。

**主线 5：小模型 + 角色分工**

- Role-Specialized MoA（2608.22176）：大 analyst + 小 integrator 追平闭源；
- CogArch（2612.02741）：一个 1.5B 当 4 persona 专家 + 协调器。

### 6.3 对 AgentRouter 的三类映射

- ✅ **印证**：learning-to-rank score = Co-Failure Ceiling 要的「query-level routing signal」；「异构三档 + λ 旋钮」= Role-Specialized / Fusion-MoA 的「按需激活」；「单次聚合」天然避开 Interaction Tax。
- 🔧 **机会**：MOSAIC 自适应聚合（低熵跳过 aggregator）→ M3.5 真机后加；Sufficient Compute「难度→算力」→ 呼应已有「难度指示」结构化特征。
- ⚠️ **天花板**：β 封顶 → 复合档填不了「所有模型都错」的题（对应 OOD 上云语义）。

---

*调研来源（更新）：MoA 原论文 arXiv 2406.04692（ICLR 2025）+ togethercomputer/MoA + Together AI docs（MoA workflow pattern）+ RouteMoA arXiv 2601.18130（venue 未核证）+ Efficient MoA Serving arXiv 2512.18126 + CERA-MoA arXiv 2609.18779 + 最近半年补充（PACE / Interaction Tax / Co-Failure Ceiling / UoU / Sufficient Compute / Fusion-MoA / MOSAIC / Agon / Role-Specialized MoA / CogArch，见 §六）。*
