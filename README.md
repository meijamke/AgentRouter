# AgentRouter · M1 v7（learning to rank + agent 两层 fallback）

跨设备模型路由 M1：路由器输出**模型画像 id 排序**（learning to rank 监督排序），agent 两层 fallback 选设备实例（id→设备列表→排实例→锁→星闪调模型）。

## 架构（对齐架构方案 v25）

```
路由器（学）：score(模型) = f(上下文, 模型画像{id+能力+速度}) → 输出 [画像id1, 画像id2, ...]
agent（不学）：拿画像id排序 → 查「id→设备列表」→ 排实例(状态+折扣+网络时延) → 锁(占用/释放) → 调模型
```

## 文件

| 文件 | 职责 |
|---|---|
| `schema.py` | 数据模型（ModelProfile/DeviceState/StepState/RouteOutput/StepObservation） |
| `config.py` | 模型画像清单 + 设备清单 + V 权重 |
| `benchmark.py` | 二维 benchmark（模式×难度，每步 GT） |
| `answer_table.py` | 离线答案表（每步 GT + 模型速度，按模型建） |
| `router.py` | score 网络（learning to rank） |
| `train.py` | 监督排序训练（pairwise ranking loss，不用 RL） |
| `agent.py` | 两层 fallback（id→设备列表 + 锁） |
| `smoke_test.py` | 冒烟测试（mock 端到端） |

## 运行

```bash
python smoke_test.py   # mock 端到端
```

## 当前状态（M1 骨架）

- ✅ 架构机制完整：benchmark 每步 GT → 答案表 → 监督排序训练 → 路由器输出画像id排序 → agent 两层 fallback（id→设备列表+锁）；
- ⚠️ **上下文特征为占位**（固定 4 维），未实现真实 context encoder——所以路由器学不到"任务难度→选弱/强模型"，排序质量是"全局平均"的折中；
- ⚠️ mock 执行（弱强分化用简化的能力档阈值），未接真实 API。

**下一步**：①实现真实 context encoder（让路由器感知任务难度）；②接真实 LLM API 建答案表；③实现 KV 迁移。