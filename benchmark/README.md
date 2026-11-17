# benchmark —— AgentRouter M1 自建 benchmark（工单①）

对应 `docs/M1-详细设计.md §1`。本包提供 **2 模式 × 3 难度** 的自建 benchmark，
所有 **GT 由脚本程序化生成/校验**，无任何人工标注。

## 结构

| 文件 | 职责 |
|---|---|
| `tasks.py` | `Step` / `Task` 数据模型、确定性出题、`compute_step_answer` 程序化算 GT、`verify_ground_truth` 复算校验 |
| `scoring.py` | 答案抽取（稳健处理说明文字/千分位/Markdown）、`grade_step`/`grade_task`/`step_accuracy` 判分 |
| `differentiation.py` | 「弱 < 0.6 且 强 ≥ 0.9」分化任务判定、2 模式 × 3 难度分化统计、确定性本地 mock |

## 2 模式 × 3 难度

- **single**：1 个子问题（有 GT）
- **multi**：3 个子问题依赖链（每个有 GT，后一步题干携带前一步 GT 数值）

难度按数字规模与题目类型递进：

| 难度 | 数字位数 | single 题目类型 | multi 链 |
|---|---|---|---|
| easy | 1–2 | 加减 | 加减 → 乘 → 乘 |
| medium | 3–4 | 加减/乘/数字和/n! 末位零 | 加减 → 乘 → 数字和 |
| hard | 5–7 | 乘/数字和/n! 末位零/模幂 | 加减 → 乘 → 数字和/模幂 |

固定 seed 下生成 6 × 17 = **102 道任务**，可复现。

## GT 脚本可验

每个 `Step` 只保存 `kind` + `parameters`，答案由 `compute_step_answer(kind, parameters)`
当场算出；`verify_ground_truth` 用同一套规则逐步复算比对，杜绝人工标注混入。

## 试跑

```bash
# 无密钥：确定性本地 mock，验证统计口径与出题分化性
python probe_differentiation.py

# 真实 API 试跑（密钥走环境变量 SILICONFLOW_API_KEY / ORIGINAL_API_KEY）
python probe_differentiation.py --api --max-tasks 4
```

验收口径：分化任务 = 弱模型(Qwen3-8B)正确率 < 0.6 且 强模型(DeepSeek-V4-Pro)
正确率 ≥ 0.9；分化任务占比 **≥ 30%** 达标。

## 单测

```bash
pytest tests/test_benchmark.py
```

覆盖：任务加载（6 单元/102 道/步数结构）、GT 程序化复算校验、链式依赖、
答案抽取、判分、mock 分化统计 ≥ 30% 口径。
