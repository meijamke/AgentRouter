# 跨设备模型路由方案

四设备（手表 / 手机 / 平板 / PC）+ 云可互相发现感知场景下的模型路由方案，核心是 **learning to rank 监督排序 + 实例选择层三层分工**。

## 架构总览

**三层分工**（路由器排模型 → 实例选择层排设备 → agent 执行）：

![AgentRouter 三层分工架构](diagrams/architecture-v25-overview.png)

**部署形态**（端侧 score 前向 + 实例选择层 + agent 执行；云侧离线训练 / 画像 / 更新下发）：

![AgentRouter 部署形态](diagrams/architecture-v25-deploy.png)

## 核心文档

- **[四设备模型路由·基于直接RL的架构方案.md](docs/四设备模型路由·基于直接RL的架构方案.md)** —— **架构方案 v26**（learning to rank + 实例选择层三层分工，总纲）
- **[M1-详细设计.md](docs/M1-详细设计.md)** —— **M1 开发蓝图**（TwinRouterBench 数据集 + 答案表 + 监督排序 + 实例选择层，开发看这份）
- **[M2-详细设计.md](docs/M2-详细设计.md)** —— M2 开放域（WPM / Self-Credit / RouteFM，无 GT 信号 + 画像在线更新）
- **[M3-详细设计.md](docs/M3-详细设计.md)** —— M3 端侧真实化（六件事 + 真实设备轨迹重训）
- [AgentRouter定位与审视.md](docs/AgentRouter定位与审视.md) —— 四大方向 + 演进因果 + 三条裂缝
- [模型路由·2026最新论文清单.md](docs/模型路由·2026最新论文清单.md) —— 前沿论文清单

## 核心思想（v26 三层分工）

1. **路由器（score）**：learning to rank 纯模型排序，不感知设备（学「稳定可学的」）；
2. **实例选择层（Instance Selector）**：模型id → 设备实例（设备状态可用性过滤 + 设备折扣排序），不学（实时约束）；
3. **agent**：执行（组装上下文 + 调模型 + 工具执行 + 停/继续）。

## 决策链（一句话）

```
用户 query → agent 组装上下文 → score 排模型（画像id排序）
  → 实例选择层查 DeviceRegistry → 可用性过滤 + 折扣排序 → 选 (模型id, 设备id)
  → agent 调模型 → response → 工具循环 / 停
```
