# AgentRouter 全仓代码 Review 报告

> **范围**：通读全仓（config / schema / router / train / answer_table / context_encoder / scoring_pipeline / evaluator / skill_eval / agent / interfaces / device_env / edge_env / mesh_env / real_env / real_telemetry / real_latency / ood_eval / device_trajectory / trajectory_retrain / trajectory_store / online_update / routefm / self_credit / wpm / routing_eval / execution_agent / twinrouterbench + tests）。
> **维度**：① 正确性 ② 设计缺陷（对照「三层分工 + 守弱 10 条红线」，`docs/架构方案.md` §1/§9）③ 测试缺口 ④ 代码异味。
> **基线**：`pytest` 全绿 **481 passed**（`481 passed in 52.16s`）。本次为只读审视，未修改任何业务代码，唯一新增文件是本报告。

---

## 0. 结论摘要

- **三层分工落实良好**：`router.py`/`train.py`（排模型）、`agent.py`+`interfaces/`（排设备实例、只依赖三接口）、`device_env`/`edge_env`/`mesh_env`/`real_env`（执行）边界清晰；「真实 API 严禁 mock」「超时即失败」「断点续跑」「画像匿名」「防退化门」等守弱红线大多有代码 + 单测支撑。
- **最严重的一类**：**「先 `select()` 记录、再 `Agent.run()` 内部重选执行」的二次选择模式**在 `routing_eval.run_route` 与 `device_trajectory.collect_step` 两处出现，换机/上云兜底时记录的「选中模型/设备」与实际执行不一致——后者会**静默污染重训数据**（critical）。
- **系统性问题**：JSONL 增量读写 + judge JSON 解析在 4 个模块重复 6 份，且都对「崩溃半写行」不设防，威胁断点续跑；M2 替代信号链里 Self-Credit 的连续 `credits` 被消费端降级为二元首步信号且存在死分支。

---

## 1. Critical

### C1. 轨迹采集「选中项」与实际执行错标，静默污染重训数据

- **文件:行**：`device_trajectory.py:315-319`（`collect_step`）
- **维度**：正确性
- **问题**：`selection = self._selector.select(ranked, ctx)` 先记录一次选中结果（`315` 行），随后 `Agent(self._selector, ...).run(ranked, ctx)` 在**内部 `reset()` 后重新 `select()` 并执行**（`agent.py:403-404`），且 `channel.call` 失败时会换机/上云兜底。`318-319` 行用**第一次** `selection` 的 `model_id`/`device_id`/`is_cloud` 落 `selected_model_id`/`selected_device_id`，而 `output`/`latency_ms` 来自 `Agent.run` 实际执行。一旦发生换机/上云，轨迹把「云端输出」记成「某台本地设备所选画像」的成功观测 → 错误地给该画像记 correct/credit，**污染 `trajectory_retrain` 的训练样本**，且事后极难发现。
- **建议**：让 `Agent.run` 返回实际执行的 `Selection`（或 `(model_id, device_id, is_cloud)`），`collect_step` 用它回填，删除 `315` 行预选；同样修法适用于 `routing_eval.run_route`（见 M4）。

### C2. 不受信 candidate patch 在宿主机全权限执行（任意代码执行/密钥盗取）

- **文件:行**：`execution_agent.py:483-486`（`_clone_and_apply` → `git apply` candidate patch → `_setup_venv` `pip install -e .` → `_run_tests` pytest）
- **维度**：安全性（违背守弱红线 8「安全：防恶意 query 借路由攻击设备」）
- **问题**：candidate patch 是弱模型/恶意 query 借路由产出的**不受信 diff**，流水线先 `git apply candidate_patch`（`543` 行）把它写进工作树，随后 `pip install -e .`（`_setup_venv`，执行被 patch 篡改过的 `setup.py`/`pyproject` 构建钩子）与 `pytest`（`_run_tests`，执行被篡改的 `conftest.py`/测试代码）都在**同一份被污染的工作树上、以当前用户完整权限 + 完整环境 + 完整文件系统**运行，无容器/受限账号/网络隔离/密钥隔离。进程可读取 `~/.agentrouter/secrets.json` 的 API key 并外发，构成任意代码执行与密钥盗取。模块自身 docstring 已承认「官方 SWE-bench 需 Docker」而本模块是无沙箱的「本机复刻」，属已知但真实的红线缺口。
- **建议**：install/test 必须跑在 OS 级沙箱（容器或专用低权限一次性账号）：剥离 `*_API_KEY`/`*SECRET*` 环境变量、对 venv 与 pytest 子进程禁网、屏蔽/审计 `secrets.json` 句柄；至少在应用 patch 后校验 diff 不触碰 `setup.py`/`pyproject.toml`/`conftest.py`/pytest 插件等可执行入口，并对不受信来源的 patch 强制人工确认后再真执行。

---

## 2. Major

### M1. Self-Credit 连续 `credits` 被消费端降级为二元首步信号，且存在死分支

- **文件:行**：`online_update.py:99-107`（`credit_importance_from_record`）、`self_credit.py:199-202`（`key_steps_from_citations`）、`self_credit.py:318-326`（`credit_to_dict`）
- **维度**：正确性 / 设计
- **问题**：Self-Credit 设计产出「组内归一化的连续 `credits`」表示逐步重要性，但下游 `credit_importance_from_record` **优先取 `key_steps[0]`（布尔）**，仅当 `key_steps` 为空才回退 `credits[0]`。而 `credit_to_dict` 永远写出长度≥1 的 `key_steps` 列表，故「回退 credits」是**死代码**。更糟：当 judge 返回 `credits=[1.0,...]` 但 `citations=[]`（单步/无关键步，见 `self_credit.py` 提示词「If no step is clearly key, use an empty list」），`key_steps` 全 `False` → importance=0.0 → `soft_correct=0.5`，**WPM 的 progressed/regressed 信号被中和**，该样本退化为无信息参与排序训练。
- **建议**：消费端优先用连续 `credits[0]`（或对非零 credit 的首步按 `credits[0]` 归因），`key_steps[0]` 仅作覆盖；并补跨模块回归测试（见 §4 T1）。

### M2. `trajectory_retrain` 空样本直接崩溃，且 `--save` 无退化门

- **文件:行**：`trajectory_retrain.py:126-127`（`retrain_from_steps` 空 queries → `train_score_net([])`）；`trajectory_retrain.py:310-318`（`--save` 无条件保存首个种子模型）
- **维度**：正确性 / 设计
- **问题**：① `success` 全 `None` 时 `train.build_queries` 返回空，`train.train_score_net([])` 走「候选数不统一」else 分支 `torch.cat([])` 抛 `RuntimeError`，而不是可诊断报错（结合 C1/M3，M3-⑦ 链端到端跑不通时表现为崩溃而非提示）。② `--save` 分支**不判断 `retrained_ndcg` 是否优于 baseline**（`retrained_wins`）就保存首个种子重训模型——违背守弱红线 3/4「在线更新会退化需回滚 + 每轮必做新 vs 旧对照」，退化模型可能被持久化误当达标。
- **建议**：调用前显式 `if not queries: 报错/return`；`--save` 前校验多种子 `retrained_ndcg > baseline_ndcg`（含显著性/容差），不达标拒绝保存并给回滚建议。

### M3. `device_trajectory` CLI 未接 judge，`success` 恒 `None`，重训链实际跑不通

- **文件:行**：`device_trajectory.py:262`（`judge` 默认 `None`）、`device_trajectory.py:284`（`success = judge(...) if judge else None`）、`device_trajectory.py:516`（`main()` 构造 collector 未传 `judge`，且无 `--judge` 参数）
- **维度**：设计
- **问题**：docstring 诚实声明「未接 judge 则 success 恒 None，不伪造」，但 `main()` 没有任何接 judge 的入口（全仓也无 judge 实现），按文档用法 `python -m device_trajectory` 采集的每条观测 `success` 全为 `None` → 落到 `trajectory_retrain` 后 `build_queries` 丢弃全部样本（见 M2）。属「诚实占位但接线缺失」，使 M3-⑦ 重训链路端到端不可用。
- **建议**：CLI 提供 `--judge` 接线（至少可注入一个本地可判的 judge 回调），或未接 judge 时显式拒绝进入重训并提示，避免产出空正确率轨迹。

### M4. `routing_eval.run_route` 二次选择，e2e 报告「选中设备」失实

- **文件:行**：`routing_eval.py:263-264`
- **维度**：正确性 / 设计
- **问题**：`run_route` 先 `selector.select(ranked, ctx)` 记录 `selected_*`，再 `Agent(selector, ...).run(ranked, ctx)` 内部 `reset()+重选` 执行；换机/上云兜底时报告的「选中模型/设备/is_cloud」是第一次且被 `reset` 丢弃的候选，与实际执行不一致——破坏「可审计」（红线 9）。与 C1 同根因，此处影响评估报告而非训练数据。
- **建议**：删除预选，让 `Agent.run` 返回最终 `Selection` 并用它填充结果。

### M5. 四处 JSONL 读入无防御解析，崩溃半写行会击穿断点续跑

- **文件:行**：`scoring_pipeline.py:268-280`、`evaluator.py:336-348`、`wpm.py:290-302`、`self_credit.py:329-341`（`iter_*_records` 内裸 `json.loads(line)`）
- **维度**：正确性 / 代码异味
- **问题**：管道是「边跑边 `f.write+f.flush` 追加」，进程写一行中途被 kill 会留下半行；下次 `load_*_map` 读到时 `json.loads` 抛 `JSONDecodeError`，整文件读不进 → **断点续跑失效**（违背 AGENTS.md §7 与各模块 docstring 承诺）。`ood_eval.load_run_records`（`ood_eval.py:197-215`）是唯一做了逐行校验的实现，可作参照。
- **建议**：抽公共 `storage.py`（`iter_jsonl(path, on_bad_line=skip)` 逐行 try/except），四模块复用；或写盘改「临时文件 + 原子 rename」。

### M6. OOD 随机基线口径「只对已采样候选取均值」，可能高估「显著优于随机」

- **文件:行**：`ood_eval.py:288-306`（`compute_ood_metrics` 的 comparable 过滤 + `random_probs`）
- **维度**：正确性
- **问题**：docstring（`ood_eval.py:44-45`）声明随机基线 =「在 weak/medium/strong 里均匀随机挑一档的期望正确率」，实现却把 `candidate_outcomes` 中 `null`（未采样）档位**从分母剔除**，且 comparable 只要求「至少一个候选非 null」而非「三档齐」。单候选被采时 `random_probs` 退化为 0/1 确定性分布，Poisson-binomial 显著性虚高/虚低——影响 OOD 红线指标（架构方案 §9 红线 9「OOD 泛化是核心」）。
- **建议**：随机基线只计入三档候选全部非 null 的记录，或显式记录「over-sampled」口径并在指标标注样本数差异；`better_than_random` 前置条件收紧。

### M7. 设备轨迹把真实 context/output 明文落盘，隐私红线无说明

- **文件:行**：`trajectory_store.py:216-231`（`append`/`load` 原文写读 `~/.cache` jsonl）
- **维度**：设计
- **问题**：轨迹把真实用户 `context` 与原始 `output` 明文追加到 `~/.cache/agentrouter/*.jsonl`，无脱敏/保留期限/用户同意说明，与守弱红线 6「隐私：跨设备路由传上下文，需最小化/匿名」存在缺口。
- **建议**：文档明确隐私与留存策略；对 `context`/`output` 提供可注入脱敏钩子或 TTL 约定。

### M8. 多轮 BFCL 的 `tool_calls` 被压成单轮，多轮任务永远判错

- **文件:行**：`execution_agent.py:1050`（`_judge_bfcl` 把扁平 `tool_calls` 包成单轮 `[list(tool_calls)]`，CLI `1118` 同样 `[list(calls)]`）
- **维度**：正确性
- **问题**：多轮 BFCL 任务（`multi_turn`）需要按轮次传 `tool_calls_by_turn`，但 `judge_execution` 接口根本没有该参数，`execute_and_check` 里 `results` 按 `entry['question']` 长度初始化却按 turn 索引写入，`[1..N-1]` 恒为空，`multi_turn_checker` 对多轮任务永远判 False/异常 → 多轮 BFCL 无法被正确判分。
- **建议**：`judge_execution`/`_judge_bfcl`/CLI 增加 per-turn 结构入参（`Sequence[Sequence[Mapping]]`），按轮传入并按轮写 `results[turn]`；对 `results[turn]` 加越界保护，轮数不一致返回 `correct=None` + 原因。

### M9. `run()` 只捕获 `ExecutionError`，其余异常击穿 `evaluator.py`

- **文件:行**：`execution_agent.py:495-496`
- **维度**：正确性
- **问题**：`run()` 仅捕获 `ExecutionError`；`_run_cmd` 只把 `FileNotFoundError`/`TimeoutExpired` 转成 `ExecutionError`，其余（`PermissionError`、`OSError`、venv 缺失、非法 argv 的 `ValueError`、透传 kwargs 的 `TypeError`、`datasets`/网络异常等）原样上抛并击穿 `evaluator.py`，违背模块自述「跑不动明确返回 `correct=None` + 原因」的契约。
- **建议**：`run()` 顶层兜底 `except Exception as exc` 返回 `ExecutionVerdict(None, method, f'执行异常:{exc!r}', evidence)`，保证 `judge_execution` 永不向调用方抛异常；同时保留 `ExecutionError` 精确分支用于分类。

### M10. `execute_and_check`（BFCL 核心状态机）零测试覆盖

- **文件:行**：`execution_agent.py:802`（`BfclLocalChecker.execute_and_check`）
- **维度**：测试缺口
- **问题**：这是三类 workload 里唯一真正执行核心状态机的路径，但 `test_execution_agent.py` 完全没有它的测试：无 `bfcl_eval` mock、无 `convert_to_tool`/`execute_multi_turn_func_call`/`multi_turn_checker` 分支、无正确/错误/缺依赖/版本不匹配返回路径，零覆盖。
- **建议**：用 `unittest.mock` 打桩 `bfcl_eval` 的 import 与其内部函数，覆盖单轮通过、多轮（修复后）通过、decode ValueError→False、缺字段→None、checker 异常→None、以及 results 长度校验分支。

---

## 3. Minor（正确性 / 边界 / 一致性）

| # | 文件:行 | 问题 | 建议 |
|---|---|---|---|
| m1 | `agent.py:414-418` | `except Exception` 吞掉所有异常当「换机兜底」，掩盖 `ValueError`/`TypeError` 等编程缺陷，可能死循环换机 | 只捕获已知执行失败（`ModelExecutionError`/`ConnectionError`/`TimeoutError`） |
| m2 | `routing_eval.py:372` | `evaluate_routed_vs_strong` 的 `strong_correct_rate` 是「路由选中也有 verdict」的配对子集，非「全用最强」全量基线，与字段注释口径不符 | 分别报告全量强基线与配对子集，或改字段名 |
| m3 | `routing_eval.py:312` | `differentiation_rate` 实为 per-prefix「weak 错且 strong 对」，docstring 仍挂 §9「弱<0.6 且 强≥0.9」集合口径，标题易误读 | 标注落地简化口径，说明与集合口径差异 |
| m4 | `routing_eval.py:517`、`probe_wd.py:44-49` | `_mean_std` 用总体方差 ÷n 估「±标准差」，应 ÷(n−1)，系统性低估离散度 | 改样本标准差，两处抽公共工具 |
| m5 | `routing_eval.py:161` | `composite_skill_profile` 写死 aggregator skill + 固定正 offset（`MOA_COOP_GAIN_OFFSET`），预设 MoA 必有协作增益且未实测回填，与「不预设稳定增益」红线有张力 | 标注为待实测占位，给真实复合评测回填入口 |
| m6 | `ood_eval.py:182` | `latency_from` 裸 `float(value)`，非数值抛无字段定位 ValueError；负时延/NaN 静默接受 | 校验数值且非负，错误带 `record_id`+字段名 |
| m7 | `ood_eval.py:502` | `extract_number` 文档声称容忍百分号但只 `replace('$',' ')`，未处理 `%`；`\d[\d,]*` 把 `1,2,3` 去逗号变 123 | 明确百分号语义或从 docstring 删，收紧逗号模式 |
| m8 | `scoring_pipeline.py:209-218`、`edge_env.py:131-140` | `getattr(...,None) or ... or 0` 把合法 `0` token 短路到 fallback | 改 `is None` 判断 |
| m9 | `train.py:137`、`routefm.py:88-93` | `compute_group_values`/`normalize_latency` 空序列 `min()` ValueError，`corrects`/`delays` 同键为隐式契约 | 入参加空集/键一致性防御或断言 |
| m10 | `online_update.py:376-385` | 冷启动 `init_state=None` 时「旧权重」是随机网络，对照退化为「精调 vs 随机」而非「vs 当前部署」 | 无旧权重时显式跳过下发或改用静态基线 |
| m11 | `train.py:375` | `ndcg` 在 `idcg==0` 返回 1.0（完美分），语义应是无定义 | 返回 NaN/0 并让调用方显式跳过 |
| m12 | `device_trajectory.py:477` | `--state` 分支把 `skill_profile` 设空、`records` 设空，用空画像特征前向，预训练 state 路由退化不可用 | `--state` 仍重建 skill_profile（仅跳过训练），或加 CLI 参数 |
| m13 | `trajectory_retrain.py:89` | `steps_to_records` 把已 flatten 的 context 重包成单条 user 消息，丢原始多轮 messages，`context_encoder` 步数/模式特征与训练分布失配 | `DeviceTrajectoryStep` 保留原始 messages 原样重建 |
| m14 | `trajectory_retrain.py:312` | `--seeds ""` → `seeds=[]`，`--save` 分支 `seeds[0]` IndexError | 解析后校验非空，空则提示并 return |
| m15 | `real_latency.py:495` | `ping_once` 的 `recv(link)` 无超时，真硬件 pong 丢失/断连无限阻塞 | `recv` 加超时/超时异常判定 |
| m16 | `real_telemetry.py:375` | `LiveDeviceRegistry.query()` 对已 reconcile 但未 heartbeat 的设备 `latest()` 抛 KeyError | 缺快照设备跳过/回填 offline |
| m17 | `real_telemetry.py:437` | `DiscountEMA._ratio` 对 measured tps 无界、负值直接返负 ratio | ratio 做 `[0,上限]` 夹取并文档化 |
| m18 | `device_trajectory.py:379` | `_instance_id_of` fallback `'?'` 与 `_ordered_steps` 的 `'__single_{i}'` 两套口径，resume 去重撞 `?@step`，enumerate 顺序跨次运行不稳 | 统一稳定 id/可复现序号 fallback |
| m19 | `sample_subset.py:32` | `rng.sample(pool, min(n,len(pool)))` 记录不足静默少采，宣称 100 实际 <100 无告警 | 采样后校验总数并告警/报错 |
| m20 | `probe_wd.py:227` | 达标判据只看均值忽略 std；`238` 行 `max(0.0, medium_correct−r)` 在 NaN 时静默取 0.0 误导诊断 | 加 std/容差；空数据前置守卫 |
| m21 | `probe_wd.py:95` | `scan_wd` 空 `seeds` → `seeds[0]` IndexError | 入口校验非空 |
| m22 | `probe_lambda_contrast.py:34` | 空 answer_table 时除零 ZeroDivisionError | 空数据前置守卫 |
| m23 | `execution_agent.py:663` | `resolved = (len(f2p_passed)==len(fail_to_pass) and len(p2p_passed)==len(pass_to_pass))`；当 F2P/P2P 均空时恒 True，且 `_judge_swebench` 只校验 base_commit 不校验测试列表非空，materialize 不完整时任意能 apply 的 patch 误判 `correct=True` | 校验 F2P/P2P 至少一方非空，否则返回 `correct=None` |
| m24 | `execution_agent.py:329` | `_parse_django_log` 把「expected failure」→passed、「unexpected success」→failed 写死，与官方 `parse_log_django`（只认 ok/ERROR/FAIL/skipped）口径不符，可能把未修复实例误判 resolved | 对齐官方口径，expected failure/unexpected success 至少不计为 F2P passed |
| m25 | `execution_agent.py:509` | `Path(instance.repo).exists()` 把任意现有目录当本地仓库源，恶意 materialized record 的 repo 指向敏感目录会对其 `git init + apply`（写/覆盖面扩大） | 本地路径分支只放行显式受信标记且限定 work_dir 内，否则回归 owner/name 校验 |
| m26 | `execution_agent.py:265` | `from_row` 的 install 只用函数参数默认 `pip install -e .`，从不读 `row['install']`，需求 extras 的实例被错误安装 → 误判 failed/判不了 | 优先取 `row.get('install')`，空才回退默认并透传 |
| m27 | `execution_agent.py:1062` | `_judge_pinchbench` 只读 `record['grade_score']` 与阈值比较，真正的 skill 步骤执行从不发生，`raw_output` 未用；「复刻官方判分」外壳下实为对上游既得分数的封装，契约与实际能力不一致 | 要么真驱动 skill 执行，要么显式命名「阈值裁决器」并收紧入参 |
| m28 | `execution_agent.py:151` | `_run_cmd` 不记录实际命令/参数/cwd/耗时，无持久化审计日志，恶意 query 触发的命令不可回溯（可审计红线） | 审计日志追加式 JSONL（隐去密钥），记录调用方+record id+完整命令+exit |

---

## 4. 测试缺口

| # | 位置 | 缺口 | 建议 |
|---|---|---|---|
| T1 | `tests/test_online_update.py:107-113` | 用 `{"key_steps": [], "credits": [0.6]}` 这种 `credit_to_dict` 永不产出的输入测「credits 回退」，未覆盖「credits 非空 + citations 空 → key_steps 全 False → importance 0.0」真实跨模块场景（对应 M1 bug） | 加 `credit_steps→credit_to_dict→credit_importance_from_record` 端到端回归，断言取 `credits[0]` |
| T2 | `tests/test_scoring_pipeline.py`（仅 268 行测缺失文件） | 四处 `iter_*_records` 只测「缺失返回空」，未测「末行半写/非法 JSON → 续跑中断」（对应 M5） | 为每处 reader 加坏行跳过单测 |
| T3 | `scoring_pipeline.py:169-240`、`edge_env.py:107-153` | 真实 API 客户端 `complete()` 的 usage 双命名、tool_calls 提取、超时/异常、`_redact` 打码无假 response 单测（现有只注入 fake `ApiClient` 验管道控制流） | 用 `SimpleNamespace` 假 response 单测 token/工具解析与打码 |
| T4 | `routing_eval.py:264` | `run_route` 换机/上云兜底路径未测，`selected≠executed` 失实无断言；`route_features`/`score_models` 仅测 λ=1 | 注入 `channel.call` 抛异常触发兜底，断言最终 selected 与实际调用一致；补 λ≠1 |
| T5 | `trajectory_retrain.py:126` | 无「success 全 None → 空 queries 崩溃」「`--seeds` 空」「test 划分空致 NaN」边界测试（对应 M2/m14） | 补空/不足样本与零评测查询行为测试 |
| T6 | `device_trajectory.py:318` | 仅覆盖本地候选充足与 observe_all 正常路径，未覆盖兜底错标、`_observe_candidate` 异常、`invert_device_profiles`（对应 C1） | 补兜底错标单测，断言 recorded 与实际执行一致 |
| T7 | `real_telemetry.py:203/375/437` | `_read_wlan_signal` netsh 解析、`_percentile` n=1、`DiscountEMA` tps≤0、query 未心跳 KeyError 无覆盖 | 注入固定 stdout 验解析，补边界与回退分支 |
| T8 | `real_latency.py:495` | `summarize_rtt` 空样本、`aggregate_tps_by_tier`、RTT LOST 重开链、recv 无超时、`render_config_snippet` 缺 key 无测试 | 补空样本/链路丢失/超时/异常输入 |
| T9 | `trajectory_store.py:190` | `load()` 坏行容错与 reporter 部分上报语义未测 | 补坏行跳过与部分上报回滚单测 |
| T10 | `sample_subset.py`（无 test 文件） | 分层抽样/不足采样/种子可复现完全无单测 | 补 `test_sample_subset.py` |
| T11 | `train.py:269-283` | `listnet_loss` 的「候选数不统一」else 分支（真实数据恒 3）可能未被触达 | `test_train.py` 加候选数不一致 Query 直测 |
| T12 | `probe_wd.py:52` | `scan_wd`/`tier_baselines` 空种子、NaN 获奖者、空表、main CLI 无单测 | 补边界单测 |

---

## 5. 代码异味（重复 / 命名 / 可维护性）

### S1. JSONL 持久化样板六连复制 + judge JSON 解析三连复制

- **文件:行**：`iter_*_records`/`load_*_map`/`default_*_path`/`_*_key`：`scoring_pipeline.py:51,245,268,283`、`evaluator.py:306,314,336,351`、`wpm.py:266,274,290,305`、`self_credit.py:294,302,329,344`；judge JSON 解析：`evaluator.py:164-184`、`self_credit.py:99-121`、`wpm.py:119-141`（去代码块 → `json.loads` → `raw_decode` → 尾随文本拒绝，逐字重复）
- **维度**：代码异味
- **建议**：抽 `storage.py`（`iter_jsonl`/`latest_map`/`default_cache_path`/`parse_judge_json_object`），四模块改用共享实现。

### S2. `OpenAIApiClient.complete` 与 `LocalApiClient.complete` 大段重复

- **文件:行**：`scoring_pipeline.py:169-240` vs `edge_env.py:107-153`；`device_env.py:135-137` vs `edge_env.py:77-79`（`_ctx_to_messages`）
- **维度**：代码异味
- **建议**：提取基类/共享函数，按「是否解析 tool_calls」「是否打码」参数化差异。

### S3. 轨迹/重训模块工具函数跨文件重复 + 超参硬编码

- **文件:行**：`trajectory_store.py:42` 的 `utc_now_iso`/`default_*_path`/`_build_parser`/`_mean`/`_median` 与 `device_trajectory`/`real_latency`/`trajectory_retrain` 重复；`200`/`0.05`/`0` 训练超参在各 CLI 硬编码重复
- **维度**：代码异味
- **建议**：抽公共工具模块与超参常量。

### S4. 其他异味

| # | 文件:行 | 问题 |
|---|---|---|
| s1 | `router.py:9-10` vs `48,62-63` | docstring 说归一化「÷100」，代码实际 `÷_TPS_REF=1000`，文档与实现不一致 |
| s2 | `agent.py:219-226` | `InstanceSelector.release`/`mark_failed` 仅被 `tests/test_agent.py` 调用，产线走 `release_instance`/`mark_instance_failed`，属准死代码 |
| s3 | `ood_eval.py:442` | `record_identity` 死代码（全仓无调用） |
| s4 | `ood_eval.py:549` | `load_gsm8k_rows` 用物理 lineno 作 record_id，空行跳过致 id 非连续 |
| s5 | `routing_eval.py:127` | `score_models` 调 `model.eval()` 不记录/恢复 training 状态 |
| s6 | `device_trajectory.py:189` | `step_from_dict` 对 `total_steps` 不强制 int，而 `observation_from_dict` 却 int()，反序列化口径不一致 |
| s7 | `real_latency.py:569` | `build_backfill_payload` 把 `n_samples` 写成 float，`render_config_snippet`(613) 又 int() 读回，无用转型 |
| s8 | `real_telemetry.py:83` | 回填默认值（40 温度）与 `ThresholdCalibrator` 安全夹取（60/95）语义分散，关系仅注释里 |
| s9 | `sample_subset.py:38` | 输出路径硬编码 `~/.cache/agentrouter/subset100.json` |
| s10 | `probe_wd.py:11` | docstring 称「秒级」，实际 6 grid×5 seeds×200 epoch=30 次全量训练，CPU 远非秒级 |
| s11 | `smoke_edge_route.py:40,43` | `ranked=list(EDGE_DEVICE_PROFILES.values())` 依赖 dict 插入顺序给弱→中→强；且同款「先 select 打印再 run 重选」错标 |

---

## 6. 各模块快速体检（对照「三层分工 + 守弱红线」）

| 模块 | 契合 | 备注 |
|---|---|---|
| `router.py` / `train.py` | ✅ 只排模型、速度用 token/s、λ 条件化 | m9/m11/s1 |
| `agent.py` / `interfaces/` | ✅ 只依赖三接口、只验控制流 | m1/s2 |
| `scoring_pipeline.py` / `evaluator.py` | ✅ 真实 API 不 mock、超时即失败、断点续跑 | M5/m8/S1/S2 |
| `self_credit.py` / `wpm.py` / `online_update.py` | ⚠️ 替代信号合规，重要性消费端降级 | M1/m10 |
| `routefm.py` | ✅ 画像匿名、无标签泄漏 | m9 |
| `ood_eval.py` | ⚠️ OOD 红线合规，随机基线口径需收紧 | M6/m6/m7/s3/s4 |
| `routing_eval.py` | ⚠️ 二次选择伤可审计；口径/标准差待修 | M4/m2/m3/m4/m5/s5 |
| `device_trajectory.py` / `trajectory_store.py` / `trajectory_retrain.py` | ❌ 采集错标 + judge 未接 + 保存无退化门 + 隐私缺口 | C1/M2/M3/M7/m12/m13/m14/m18/s6/S3 |
| `mesh_env.py` / `real_env.py` / `edge_env.py` | ✅ 组网/端侧控制流清晰、不伪造达标 | S2 |
| `real_telemetry.py` / `real_latency.py` | ⚠️ 查询缺快照 KeyError / RTT 无超时 / 折扣无界 | m15/m16/m17/s7/s8 |
| `execution_agent.py` | ⚠️ 本地复刻官方判分，安全面单独复核 | 见 §7 |

---

## 7. `execution_agent.py`（执行型判分复刻 · 安全深审）

该模块复刻 SWE-bench / BFCL / PinchBench 的官方判分逻辑（真执行）。除上文的 C2 / M8 / M9 / M10 / m23–m28 外，补充下列可维护性/异味条目：

| # | 文件:行 | 问题 | 建议 |
|---|---|---|---|
| e1 | `execution_agent.py:418-428` vs `589-596` | `git_apply_check` 与 `_git_apply` 各自复制几乎相同的「写 patch 到临时文件 + 补尾换行 + `newline='\n'`」逻辑 | 抽 `_write_patch_to_temp(patch)->Path` 统一复用 |
| e2 | `execution_agent.py:153` | `_run_cmd` 用 `[-max_output:]` 截断的是**尾部**，docstring 只笼统说「截断到 max_output 字符」；默认 4000 丢弃 pytest/输出前部，`_run_django_tests` 为此调到 `8_000_000` 兜底仍非无损 | docstring 明确「保留末尾」；需要头部的场景提供 `truncate='head'` |
| e3 | `execution_agent.py:145` | `_run_cmd` 的 `env` 参数全模块无调用方传入（恒 None），形同死参数，且 `dict(env)` 拷贝语义从未行使 | 若暂不需要则删；若未来用于密钥剥离（配合 C2 修复），现在就接入并补测试 |
| e4 | `execution_agent.py:618` | 超时魔法数散落（60/120/300/1800/8_000_000），部分有注释部分无 | 提升为模块级命名常量并集中注释口径 |
| e5 | `execution_agent.py:392` | `_parse_install_command` 用 `text.split()` 按空白切分不走 shlex，无法处理带引号参数（`pip install -e '.[dev]'` 等） | 改 `shlex.split(text, posix=True)` 并补带引号解析测试 |
| e6 | `execution_agent.py:1056` | `_judge_pinchbench` 的 `raw_output` 参数函数体内从未引用，签名与实现脱节 | 删除参数，或明确 TODO 并接入实现 |

> 安全结论：`execution_agent` 的**功能性**复刻较完整、测试较密（27 个用例），但**安全性**上存在真实缺口（C2）：在无沙箱的宿主机上以全权限执行不受信 LLM 产出的 patch，且子进程可触达 `secrets.json`。这是全仓唯一、也是最高的安全红线问题，建议在真执行判分落地前优先解决。

---

## 附：验收自审

- 只读审视：未修改任何业务代码；唯一新增文件为本报告 `docs/code-review.md`。
- 基线：`pytest` 481 passed（本次运行确认）。
- 分级原则：critical = 静默破坏数据/安全、需立即修；major = 影响正确性/红线或使链路跑不通；minor = 边界/健壮性/口径一致性；nit/smell = 观感、重复与可维护性。
