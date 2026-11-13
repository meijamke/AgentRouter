# 四设备模型路由 · 架构设计与整体方案（agent 多步路由 v23）

> **定位**：四设备（手表/手机/平板/PC）+ 云，做 **agent 多步路由**——一个 query 拆多步，每步选一台设备 + 选一种执行模式。
> **核心**：**单层 MDP**，直接 RL 优化「任务成功 − 累计成本」；quality-estimator-free。
> **v23 修订（基于《定位与审视》+ 三条落地措施）**：
> 1. **中间步 reward 不稀疏**：M1 让 benchmark **每步都有 GT**（continue 任务的中间结果也判对错），答案表存"每步对错"，中间步天然有 reward——shaping/RIVET 从"必须"降级为"可选"（它们是"补稀疏"的，稀疏没了就不必强上）。
> 2. **cap_embed → 行为观测驱动画像**：从"手工四维常数"升级成"per-model 能力画像 token"（M1 SkillEval 离线认知诊断 / M2 RouteFM 在线行为观测）。
> 3. **最优解定位 = 冷热路径分离**：画像生成/更新走**离线冷路径**（慢无所谓），每步决策走**热路径**（轻量网络 ~1ms）。

---

## 0. 定位（来自《AgentRouter 定位与审视》）

AgentRouter = **② 直接 RL（Agent 外 + 轻量网络）**，是「端侧延迟敏感 + 多步 + 质量-成本-延迟帕累托」组合下的**较优解**（唯一同时扛住 C1 帕累托 / C4 多步 / C5 1ms）。最优解 = **冷热路径分离 + 三块拼图**（多步 MDP + 行为观测画像 + 轻量网络直接 RL），本方案正朝它逼近。

---

## 1. 一句话设计

```
用户 query → agent 拆多步 → 每步策略在「停」∪「single/multi/agentic × 在线设备」里选一个
→ 直到任务完成；每步只"前进"（做下一步/出答案/调工具），没有"重做当前步"（Handoff 实证重做无优势）
```

---

## 2. 单层 MDP（Hera 主骨架 + 中间步 reward 不稀疏）

```
State:  s_t = (任务进度, 上一步输出, 已用成本 C_t, 设备状态 D_t, λ偏好, [各模型画像 token])
Action: a_t ∈ { Stop } ∪ { single, multi, agentic } × { 在线可执行设备 }
        agentic 再选一个工具（M1 预定义工具集）
Reward: R = Σ_t r_t；其中 r_t = 本步成功 − 本步成本     ← 每步都有 GT，中间步不稀疏
折扣/深度: γ=1；T_max = 可执行设备数（M1=3）
```

**关键（v23 核心改动）**：`r_t = 本步成功 − 本步成本` **每步可判**——因为 benchmark 每步都有 GT（§4 答案表存"每步对错"）。这样**中间步奖励问题从根源消失**：不需要 shaping 去"造"、不需要 R2V/PRM 去"补"稀疏。

**成本函数**：`κ(设备i) = c_tier(cap_embed_i) + λ_lat·延迟 + λ_energy·能耗 + λ_kv·KV`（本机 kv=0）。**λ 条件化进 State**（换偏好免重训，RouteFM）。

**骨架主次**：Hera（step-level 多步）为主，RLCascadeRouter（VAS/CE）为实现；无"重试"（每步只前进）。

---

## 3. 策略网络（VAS 模式门 + CE 选设备，cap_embed 换画像 token）

```
CE： self-attention 处理 {Stop} ∪ (模式×设备) 实例 → 打分（能力互补）
     e_i = [h_s; 画像token_i; 状态_i; f(q,device_i)]      ← 画像token 替代 cap_embed
VAS： 模式门 产 {停, single, multi, agentic} logits + Critic
最终： softmax( mask([logit_stop] ∪ [logit_mode + score_i]) )
```

- **无 P(fail)**（quality-estimator-free）；升级信号推迟 M2 且过"五种自欺"清单；
- **画像 token（cap_embed 的升级）**：不是手工四维常数，而是 per-model 能力画像（文本/代码/数学/多模态分维），来源见 §7。

---

## 4. 训练（离线答案表每步可判 + 两阶段）

### 4.0 离线答案表（训练前一次性建，存"每步对错"）

```
对每个 task × 每步 × 每设备：真实 API → 该步答案 + 成本 → 判该步对错（对照该步 GT）
→ answer_table[task][step][device] = (correct_step, cost)
→ 训练全查表，几十万局不碰真实 API；中间步 reward = 该步 correct − 该步成本（不稀疏）
```

### 4.1 IL 冷启动（只当"不崩"初始化 + Handoff target）

- 标签 = 最便宜够用设备（答案表每步 GT）；标签用"剩余工作所需能力档 + 前方困难步"（Handoff）；
- 交叉熵训网络；目的只是"先选最便宜够用设备、别崩"。

### 4.2 cost-aware RL（核心，查表采样）

```
① 以 IL 权重初始化
② 查表采样：每步策略采样 (模式,设备) → 查表拿该步 correct/cost → 更新状态
③ 奖励 = Σ_t (本步成功 − λ·本步成本)     ← 每步稠密，无需 shaping
④ REINFORCE/PPO + exploration，学"用哪台设备 + 收尾/续步/调工具"
```

- **shaping / RIVET 降级为可选**：中间步 reward 已稠密，shaping 不再是"必须"；RIVET（response-informed）只在"某步 GT 判不准"时作训练侧辅助。
- **β 只作评估天花板（1−β）**：不进 RL 输入、不做 ROI gate。

---

## 5. 数据模型

| 结构 | 字段 |
|---|---|
| `DeviceState` | device_id, 画像token(cap_embed升级), battery, temp, mem, network, can_execute, online |
| `StepState` | 任务进度, 上一步输出, C_t, D_t, t, λ, [画像token] |
| `StepAction` | action(Stop / 模式×设备×工具) |
| `StepObservation` | output, cost, correct(本步GT判), latency, energy, kv |
| `TrainingRecord` | 轨迹（每步 state/action/本步reward）+ 终态 |

---

## 6. 模块清单

| 层 | 模块 | 输入 → 输出 |
|---|---|---|
| L1 | 设备发现·心跳 / 状态采集 | — → List\<DeviceState\> |
| L1 | **画像生成**（冷路径，离线） | 行为观测/benchmark → per-model 画像 token |
| L2 | 状态编码 | 进度+输出+设备状态+λ+画像 → StepState |
| L2 | 策略网络（VAS/CE） | StepState → 动作分布 → StepAction |
| L3 | 执行器 | 动作 → 输出+观测（本机0迁移/跨设备KV） |
| L4 | 离线答案表 + IL + RL | 轨迹 → 网络权重 |

---

## 7. 演进路线

| 里程碑 | 交付 | 中间步奖励 / 画像 的解法 |
|---|---|---|
| **M1** | 多步路由（3 设备 × 3 模式），单层 MDP + VAS/CE + IL/RL | **每步 GT 可判**（答案表每步对错）；画像 = SkillEval 离线认知诊断 |
| **M2** | 在线更新 + 开放域 | **WPM（预训练进度判断）+ Self-Credit（模型自标注）**；画像 = RouteFM 在线行为观测 |
| **M3** | 四设备全池 + KV 迁移 | 同 M2 |
| **M4** | 路由内化 + 训 LLM（四门槛） | — |

**验收**：同样成功率下成本节省；多种子+误差棒；消融比 Pareto；β 天花板；评测用 TwinRouterBench。

---

## 8. 设计红线（守弱 5 条）

1. 不预设「自我改进会稳定增益」；2. 技能/训 LLM 不是免费午餐；3. 在线更新会退化（回滚+锚校验）；4. 每轮更新必做新vs旧对照（rsi_eval 式）；5. 零样本跨域是开放问题（最多 RouteFM 少样本）。

---

## 9. 落地路线图

```
M1：二维 benchmark（模式×难度，每步 GT）→ 弱强分化验证 → 建答案表(每步对错) → IL → RL → TwinRouterBench 评估
M2：WPM 进度判断 + Self-Credit 自标注 + RouteFM 行为观测画像 + MixLLM bandit
M3：四设备 + KV
M4：训 LLM（四门槛）
```

> **一句话**：单层 MDP 是问题的数学形式；中间步奖励问题用"M1 每步 GT / M2 WPM+Self-Credit"从根源消除（而非 shaping/PRM 补稀疏）；cap_embed 用行为观测画像（SkillEval/RouteFM）补齐动态设备池的软肋。