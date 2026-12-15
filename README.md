<div align="center">

# AgentRouter

### 跨设备模型路由 · learning to rank 监督排序 + 实例选择层三层分工

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)]()
[![tests](https://img.shields.io/badge/tests-481%20passed-brightgreen.svg)]()
[![architecture](https://img.shields.io/badge/architecture-v26-lightgrey.svg)]()

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#架构">架构</a> ·
  <a href="#关键结果">关键结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#设备映射">设备映射</a> ·
  <a href="#里程碑">里程碑</a> ·
  <a href="#文档">文档</a>
</p>

</div>

---

## Overview

**四设备（手表 / 手机 / 平板 / PC）+ 云可互相发现感知**场景下的模型路由：每个 agent 步骤决定「用哪个模型、用哪台设备」。

- **两层排序彻底解耦**：路由器（score 网络）排「模型」，实例选择层排「设备实例」（模型 @ 设备），agent 只做执行；
- **learning to rank**：学「模型排序」而非「选哪个」——标签稠密、无稀疏奖励，稳定可学；
- **守弱设计**：设备状态 / 折扣 / 时延等易变实时信息外置给实例选择层，不进稳定学习。

<div align="center">
<img src="diagrams/architecture-v25-overview.png" width="95%" alt="AgentRouter 三层分工">
</div>

## 架构

**逻辑视图**（模块与职责）：

![AgentRouter 逻辑视图](diagrams/architecture-v26-logical.png)

**运行时序列**（每步决策链：score 排模型 → 实例选择层排设备 → agent 执行）：

![AgentRouter 运行时序列](diagrams/architecture-v26-sequence.png)

**部署形态**（端侧 score 前向 + 实例选择 + agent；云侧离线训练 / 画像 / 更新下发）：

![AgentRouter 部署形态](diagrams/architecture-v25-deploy.png)

### 三层分工

| 层 | 职责 | 依据 | 学不学 |
|---|---|---|---|
| 路由器（score） | 排「模型」 | 质量（能力画像）− 模型速度 | ✅ learning to rank |
| 实例选择层 | 排「设备实例」 | 设备状态 + 设备折扣 + 实时时延 | ❌ 不学（易变实时约束）|
| agent | 执行（组装上下文 + 调模型 + 工具执行） | — | — |

## 关键结果（M1 · 训练分布内）

<div align="center">

**NDCG vs V = 0.9493　·　分化占比 = 47.92%　·　score 前向 = 0.095–0.134ms**

</div>

| 指标 | 值 | 含义 |
|---|---|---|
| **NDCG vs V** | 0.9493 | 学出的模型排序与理想「质量 − 延迟」排序 95% 接近（top-1 几乎总选对）|
| **分化占比** | 47.92% | 近一半任务的最优选不是「无脑选最强」——路由有真实价值 |
| **score 前向** | 0.095–0.134ms | 决策开销远低于 1ms 预算（架构红线 #10），几乎不添延迟 |

> 注：以上为训练分布内（TwinRouterBench 前缀）成绩；分布外泛化见 M3 的 OOD 评测。

<div align="center">
<img src="diagrams/m1-pareto.png" width="80%" alt="M1 质量-延迟帕累托（三档模型正确率 vs 延迟）">
</div>

## 快速开始

```bash
pip install -r requirements.txt
pytest            # 481 passed（全量单测）
```

## 设备映射（2 台真机）

| 档 | 模型 | 设备 | 端点 |
|---|---|---|---|
| strong | Qwen3.8-27B-4bit | jiuwen | `http://192.168.3.5:8081/v1` |
| medium | Qwen3.5-9B-4bit | synco | `http://192.168.3.4:8090/v1` |
| weak | Qwen3.5-0.8B-4bit | synco（共置）| `http://192.168.3.4:8091/v1` |

## 里程碑

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M1** | TwinRouterBench 数据 + 答案表 + 监督排序（score 网络）+ 实例选择层 | ✅ 完成 |
| **M2** | 开放域在线更新（WPM / Self-Credit / RouteFM / online_update）| ✅ 完成 |
| **M3.5** | MoA 复合档（λ 旋钮控制的质量优先档，默认不走 MoA）| ✅ 完成 |
| **M3** | 端侧真实化（端侧小模型 / 星闪组网 / 真实延迟 / 真机 KV / 轨迹重训 / OOD 泛化）| 🔄 代码就绪，真机执行待做 |

## 文档

- **[架构方案.md](docs/架构方案.md)** —— 架构总纲（三层分工 + 守弱 10 条红线 + 设计原则由来）
- **[M1-详细设计.md](docs/M1-详细设计.md)** —— M1 开发蓝图
- **[M2-详细设计.md](docs/M2-详细设计.md)** —— M2 开放域在线更新
- **[M3-详细设计.md](docs/M3-详细设计.md)** —— M3 端侧真实化
- **[详细开发工单.md](docs/详细开发工单.md)** —— 详细工单拆分
- **[AgentRouter定位与审视.md](docs/AgentRouter定位与审视.md)** —— 四大方向 + 演进因果 + 三条裂缝
- **[AgentRouter改进路线·守弱版.md](docs/AgentRouter改进路线·守弱版.md)** —— 守弱改进路线
- **[模型路由·2026最新论文清单.md](docs/模型路由·2026最新论文清单.md)** —— 前沿论文清单

---

<div align="center">

**AgentRouter** — 跨设备模型路由的 learning-to-rank 实现

</div>