# AgentRouter · 跨设备模型路由方案

四设备（手表 / 手机 / 平板 / PC）+ 云可互相发现感知场景下的**模型路由**：每个 agent 步骤决定「用哪个模型、用哪台设备」。核心是 **learning to rank 监督排序（路由器）+ 实例选择层（选设备）** 两层解耦，agent 本身只做执行。

## 架构总览

**逻辑视图**（模块与职责）：

![AgentRouter 逻辑视图](diagrams/architecture-v26-logical.png)

**三层分工**（路由器排模型 → 实例选择层排设备 → agent 执行）：

![AgentRouter 三层分工架构](diagrams/architecture-v25-overview.png)

**部署形态**（端侧 score 前向 + 实例选择 + agent；云侧离线训练 / 画像 / 更新下发）：

![AgentRouter 部署形态](diagrams/architecture-v25-deploy.png)

## 决策链（每步怎么走）

![AgentRouter 运行时序列](diagrams/architecture-v26-sequence.png)

> **一句话**：用户 query → agent 组装上下文 → **score 排模型**（画像 id 排序，不感知设备）→ **实例选择层查 DeviceRegistry**（可用性过滤 + 设备折扣排序，选出「模型 id + 设备 id」）→ **agent 调该设备上的目标模型** → response → 工具调用回主 agent 执行 → 停 / 继续。

## 核心思想（三层分工）

| 层 | 职责 | 依据 | 学不学 |
|---|---|---|---|
| 路由器（score） | 排「模型」 | 质量（能力画像）− 模型速度 | ✅ learning to rank |
| 实例选择层 | 排「设备实例」（模型@设备） | 设备状态 + 设备折扣 + 实时时延 | ❌ 不学（易变实时约束）|
| agent | 执行（组装上下文 + 调模型 + 工具执行） | — | — |

## 里程碑

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M1 | TwinRouterBench 数据 + 答案表 + 监督排序（score 网络）+ 实例选择层 | ✅ 完成 |
| M2 | 开放域在线更新（WPM / Self-Credit / RouteFM / online_update）| ✅ 完成 |
| M3.5 | MoA 复合档（λ 旋钮控制的质量优先档，默认不走 MoA）| ✅ 完成 |
| M3 | 端侧真实化（端侧小模型 / 星闪组网 / 真实延迟 / 真机 KV / 轨迹重训 / OOD 泛化）| 🔄 代码就绪，真机执行待做 |

## 关键结果（M1 · 训练分布内）

- **NDCG vs V = 0.9493** —— score 网络学出的模型排序，与理想「质量 − 延迟」排序 95% 接近；
- **分化占比 = 47.92%** —— 近一半任务的最优选不是「无脑选最强」，路由有真实价值；
- **score 前向 0.095–0.134ms** —— 决策开销远低于 1ms 预算（架构红线 #10），几乎不添延迟。

> 注：以上为训练分布内（TwinRouterBench 前缀）成绩；分布外泛化见 M3 的 OOD 评测。

## 设备映射（2 台真机）

| 档 | 模型 | 设备 | 端点 |
|---|---|---|---|
| strong | Qwen3.8-27B-4bit | jiuwen | `http://192.168.3.5:8081/v1` |
| medium | Qwen3.5-9B-4bit | synco | `http://192.168.3.4:8090/v1` |
| weak | Qwen3.5-0.8B-4bit | synco（共置）| `http://192.168.3.4:8091/v1` |

## 快速开始

```bash
pip install -r requirements.txt
pytest            # 481 passed（全量单测）
```

## 核心文档

- **[架构方案.md](docs/架构方案.md)** —— 架构总纲（v26 三层分工 + 守弱 10 条红线 + 设计原则由来）
- **[M1-详细设计.md](docs/M1-详细设计.md)** —— M1 开发蓝图（数据 + 答案表 + 监督排序 + 实例选择层）
- **[M2-详细设计.md](docs/M2-详细设计.md)** —— M2 开放域在线更新
- **[M3-详细设计.md](docs/M3-详细设计.md)** —— M3 端侧真实化（六件事 + 真实设备轨迹重训）
- **[详细开发工单.md](docs/详细开发工单.md)** —— 详细工单拆分
- **[AgentRouter定位与审视.md](docs/AgentRouter定位与审视.md)** —— 四大方向 + 演进因果 + 三条裂缝
- **[AgentRouter改进路线·守弱版.md](docs/AgentRouter改进路线·守弱版.md)** —— 守弱改进路线
- **[模型路由·2026最新论文清单.md](docs/模型路由·2026最新论文清单.md)** —— 前沿论文清单