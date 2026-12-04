# AGENTS.md — AgentRouter M1 开发约定

> 本文件是 agent worker 每次动手前必读的工作守则。权威设计见 `docs/四设备模型路由·基于直接RL的架构方案.md` 和 `docs/M1-详细设计.md`；冲突时以设计文档为准。

## 1. 语言与环境

- **Python 3.12**（本机路径 `C:\Users\wei-r\AppData\Local\Programs\Python\Python312\python.exe`）。
- 依赖：`openai`（API 调用）、`torch`（score 网络）。用 `requirements.txt` 或 `pyproject.toml` 声明。
- API endpoint 与模型 id 常量（重建 `config.py` 时照此填写；**key 由 `config.load_secrets()` 从 `~/.agentrouter/secrets.json` 读** `SILICONFLOW_API_KEY` / `ORIGINAL_API_KEY`，**严禁走环境变量**（DSH 执行环境会剥掉含 KEY 的变量）。**严禁在代码里硬编码或打印任何密钥。**）：

  | endpoint 名 | baseURL | key 字段名 |
  |---|---|---|
  | `siliconflow` | `https://api.siliconflow.cn/v1` | `SILICONFLOW_API_KEY` |
  | `original` | `https://113.46.219.251/v1` | `ORIGINAL_API_KEY` |

  模型 id 命名：画像 id 用 `model:<名称>:v<版本>` 格式，三档映射如下（2026-12-03 定版）：

  | 档位 | 画像 id | API 模型名 | endpoint |
  |---|---|---|---|
  | weak | `model:qwen2.5-7b:v1` | `Qwen/Qwen2.5-7B-Instruct` | `siliconflow` |
  | medium | `model:qwen2.5-32b:v1` | `Qwen/Qwen2.5-32B-Instruct` | `siliconflow` |
  | strong | `model:deepseek-v4.1-flash:v1` | `deepseek-ai/DeepSeek-V4.1-Flash` | `siliconflow` |
  | judge（单独画像，不进三档）| `model:deepseek-v4-pro:v1` | `DeepSeek-V4-Pro` | `original` |

## 2. 构建与测试

- **测试框架：pytest**。每个模块要有对应单测；跑通命令 `pytest`。
- 冒烟/探测脚本统一前缀 `probe_`、`smoke_`，不纳入单测。
- 改动后必须：`python -c "import <改动的模块>"` 通过 + 相关 pytest 通过，再提交。
- **诚实报告（红线）**：真实 API 调用**严禁 mock / 严禁伪造达标**——跑不了就如实报 `blocked` + 失败原因，不得用 mock 假结果冒充真实验收。带真实 API/真实指标的工单，验收必须是真跑的结果。

## 3. 目录与模块（对应 M1 详细设计 §10 的 10 个工单：①…⑦，④含④a④b、⑥含⑥a⑥b⑥c）

| 文件/模块 | 职责 |
|---|---|
| `schema.py` | 数据模型（ModelProfile / DeviceState / StepState） |
| `config.py` | 模型画像 + API endpoint + `load_secrets()`（key 读 `~/.agentrouter/secrets.json`，token/s 实测值在此） |
| `answer_table.py` | 离线答案表 |
| `context_encoder.py` | 上下文结构化特征（方案 C） |
| `router.py` | score 网络（轻量 MLP ≤ 几万参数，前向 ≤ 1ms） |
| `train.py` | ranking loss 监督排序训练 |
| `device_env.py` | 真实 API 执行（多 endpoint） |
| `agent.py` | 实例选择层纯逻辑（id→设备列表 + 可用性过滤 + 折扣排序 + 锁/换机/上云），只依赖 DeviceRegistry |
| `interfaces/`（⑥a） | `ModelExecutor` / `DeviceRegistry` / `RemoteChannel` 三个可 mock 接口 |
| `scoring_pipeline.py`（④a） | 答案表跑分管道（prefix→3 模型→runs.jsonl，断点续跑） |
| `docs/` | 设计文档（只读参考，勿随意改） |

## 4. 关键约定（务必遵守）

1. **模型速度**用 `input_tps` / `output_tps`（实测值在 `config.py`，云侧统一标准实测），**参数量 `param_b` 只用于内存预估，不作速度代理**；禁止"弱快强慢"假设。
2. **答案表 schema**：`answer_table[prefix][model_id] = (correct, input_tokens, output_tokens, latency_ms)`；`input_tokens/output_tokens` 用 API 的 `usage` 字段；`latency_ms` 仅供延迟对比、不进 V。
3. **训练价值**：`V = w_q·correct − w_d·(input_tokens/input_tps + output_tokens/output_tps)`。
4. **上下文编码 = 结构化特征**（难度指示/模式/步数/数字规模/上一步对错，第一步默认 0），不是文本 embedding。
5. **实例选择层只依赖三个接口**（`DeviceRegistry` 归实例选择层查设备状态；`ModelExecutor`/`RemoteChannel` 归 agent 调模型），不 import 真机/星闪/锁库；验收**只验控制流，不验设备选择语义**。
6. **超时即失败**：调真实 API 超时（45s）判为失败；长调用可用更长超时，但不要在 worker 会话里跑长批处理（见 §7）。
7. **真实 API 调用不自动重试**（`max_retries=0`），避免重复付费；失败用断点/重试机制显式补跑。

## 5. 提交与验收规范

- 提交信息用中文，格式：`<模块或阶段>: <一句话>`。
- 一个 PR = 一个工单，不夹带无关改动。
- **密钥不得进入提交**；发现硬编码密钥要立即移出并轮换。
- **每个 PR 必须自带**：① 相关 pytest 运行结果；② 一段自审报告（做了什么、怎么验证的、哪些是真实运行哪些是占位）。operator 据此 review，不必自己重跑测试。

## 6. 范围边界（M1 不做的事）

- 不做真机/星闪/真实 KV/真实设备状态（这些是 M3）；
- 不做 tool 模式（已砍，M2/M3 再说）；
- 不做文本 embedding encoder（M3 才换）。

## 7. 长任务与分工（重要）

- worker 会话每个回合会被终止，**长批处理（跑分 970×3、训练几十万局）不要在一个 worker 会话里跑完**，只做：搭好管道 + 支持断点续跑 + 跑一小段验证 + 把"续跑命令和剩余数"报告给 operator。
- **跑分/训练的实际长跑由 operator 在本机后台执行**（`python -m scoring_pipeline --limit N --retry-failed --timeout 90` 之类），worker 负责写代码、测逻辑、给命令。
- 工单验收关注「代码正确 + 断点续跑机制 + 单测」，不等 worker 把全量数据跑完。