# AgentRouter · 论文横向对比（20+ agent 多步路由论文）

> **对比基准**：AgentRouter v25 = 纯模型排序（learning to rank）+ agent 两层 fallback（id→设备列表）+ 每步 GT 监督排序 + 星闪设备间 + 云侧控制面。

---

## 1. 论文归簇（按路由方案）

| 簇 | 论文 | 路由方案 |
|---|---|---|
| **A. step-level 设备-云 RL** | Hera(2605.24598) | 每步选设备/云，IL+RL |
| **B. 图记忆/workflow MDP** | GraphPlanner(2604.23626) | 每步选 backbone+角色，图记忆 |
| **C. 路由-LLM 共演化** | CERA-MoA(2609.18779) | router 与 agent 策略共训 |
| **D. 进度引导** | ProgRouter(2608.25992) | 任务进度 + meta-gating |
| **E. LLM-as-router** | Router-R1、COMPASS(2610.27822)、Planner-as-Router | LLM think+route |
| **F. 多步 RL 训练技巧** | RIVET(2610.23239)、Handoff(2610.15993)、EvoRouter(2610.35690) | 中间步 credit/supervision/蒸馏 |
| **G. 模式选择** | RouteWeaver(2610.19705)、AgentOrch | 选 single/multi/agentic 模式 |
| **H. 在线/持续** | MixLLM(2502.18482)、Routed Continual Learning、TalentRL | bandit 持续更新 |
| **I. 中间步奖励/验证器** | R2V(2605.16604)、Actions EARN | 过程奖励/credit |
| **J. 画像** | SkillEval(2610.28767)、RouteFM(2609.37362) | 能力画像（认知诊断/行为观测） |
| **K. 评测/上限/失败** | TwinRouterBench(2605.18859)、RouterWorld、Strong Reasoners(2611.04098)、Evaluating Escalation、SynAct、Knowing When | 评测基准/β上限/升级信号 |

---

## 2. 横向对比表（每簇 vs AgentRouter）

| 簇 | 与我们的异同 | 它的优点（我们没做） | 它的缺点（我们避开） |
|---|---|---|---|
| **A. Hera** | **最接近**，同"每步选设备/云" | 完整 IL+RL 配方（我们借了"离线答案表+监督"思想） | 它选"设备/云"二元，我们选"模型+设备实例"两层；它 RL 策略梯度，我们监督排序更稳 |
| **B. GraphPlanner** | 都单层 MDP，但它选"角色"非"模型" | 显式图记忆（长程规划） | 图记忆复杂，目标是"角色分工"非"端侧省延迟" |
| **C. CERA-MoA** | 我们 router 独立、agent 固定；它共训 | 共演化让"路由成为 agent 能力" | 共训复杂不稳定；端侧训 agent 不现实 |
| **D. ProgRouter** | 我们状态=完整上下文，无显式进度 | 显式进度信号（停不停更准） | 进度开放域难定义；我们靠每步 GT 避开 |
| **E. LLM-as-router** | 我们 router=轻量网络，它 router=LLM | 零训练、可解释 | 端侧延迟 0.6-1.8s 出局；我们 1ms |
| **F. 多步 RL 技巧** | 我们吸收了 RIVET/Handoff 思想 | RIVET response-informed、EvoRouter self-improvement | 它们解决"无每步 GT"稀疏；我们 M1 用每步 GT 绕开 |
| **G. RouteWeaver** | 我们固定"每步一次推理"，没选模式 | 模式也学（更灵活） | 模式选择增动作空间复杂度；我们场景"每步一次推理"够用 |
| **H. MixLLM** | 我们 M1 离线固定，M2 才在线 | 在线持续 + 候选集动态 | 在线会退化；我们 M1 先离线验证 |
| **I. R2V** | 我们 M1 不需要（每步 GT） | 无 GT 时中间步判据 | 验证器可靠性（五自欺）；我们用每步 GT 避开 |
| **J. 画像** | 我们直接用 SkillEval+RouteFM | 这是我们的**补齐**：cap_embed 升 per-skill | —（吸收而非对比） |
| **K. 评测/β** | 我们用 TwinRouterBench 评测、β 当天花板 | — | —（工具，非方案） |

---

## 3. 守弱总结（定位 + 优缺点）

**核心定位（区别于 20+ 论文）**：

```
"纯模型排序（learning to rank）" + "agent 两层 fallback" + "每步 GT 监督排序"
= 把"决策（排模型）"和"执行（排设备实例+实时约束）"彻底解耦
```

**优点**（相对论文）：

1. **端侧延迟 1ms**（vs LLM-as-router 0.6-1.8s）——无人做；
2. **监督排序不用 RL**（vs Hera/CERA 的 RL）——更稳、无稀疏奖励问题；
3. **设备实例两层 fallback**——把"设备状态/模型占用/实时延迟"外置给 agent，路由器只学稳定画像；
4. **每步 GT 从根源消稀疏**（vs RIVET/R2V 补稀疏）——M1 有 benchmark 时最简单。

**缺点**（要认）：

1. **依赖每步 GT**——M1 有 benchmark 才成立，M2 无 GT 得回到 RIVET/WPM/Self-Credit（还没做）；
2. **依赖画像分布内泛化**——全新能力档/跨域无保证（学习式路由同病）；
3. **无模式选择**——RouteWeaver 说模式也该学（见 §4）；
4. **无图记忆**——GraphPlanner 长程规划没吸收。

---

## 4. 待决策：模式选择（RouteWeaver）要不要用

RouteWeaver 主张"路由模式（single/multi/agentic）也学，而非预设"。我们的场景 V25 里：

- **工具调用（agentic）**：已由**主 agent 统一执行**（LLM 输出工具调用 → 主 agent 执行 → 结果喂回），不是"路由器选的模式"；
- **single vs multi（一次答完 vs 多步）**：已由**停/继续**和"每步一次推理"隐含覆盖。

**守弱结论**：RouteWeaver 的"模式选择"在我们架构里**已被"每步一次推理 + 工具执行在主 agent + 停/继续"隐含分解覆盖**，显式的"模式门"收益存疑。

**建议**：**不纳入 M1 核心**，作为 **M2 的可选 ablation**——对比「固定模式（当前）vs 学模式（RouteWeaver 模式门）」的收益，有收益再上、没收益就丢掉。

---

> **一句话定位**：AgentRouter 在 20+ 论文里是**唯一**「纯模型排序 + 两层 fallback + 每步 GT 监督排序 + 端侧 1ms」的组合——在**端侧延迟 + 训练稳定 + 易变信息解耦**上优于所有论文；代价是**依赖每步 GT**、**画像泛化同病**、**无模式选择/图记忆**（模式选择留 M2 ablation）。