"""M3-⑦ 真实设备轨迹采集（docs/M3-详细设计.md §2⑥、§5⑦）。

M1 用 TwinRouterBench 的 prefix（云侧 agent 上下文）训练，和真实端侧 agent 的轨迹分布有偏移。
本模块在**真实设备**上跑 agent 多步路由，把每一步的 :class:`StepObservation`（success + 端到端
时延）落成轨迹，供 :mod:`trajectory_retrain` 转成 M1 答案表结构后重训。

与 M2 :mod:`trajectory_store` 的区别：

- **执行后端换成真机**：打分 → 实例选择 → 执行 复用 :func:`routing_eval.score_models` +
  :class:`agent.Agent`，但 channel/executor 注入端侧实现（:class:`edge_env.EdgeModelExecutor` /
  :class:`mesh_env.MeshRemoteChannel`），落的是**真实端到端时延**；
- **多步路由**：按 ``instance_id`` 分组、``step_index`` 排序逐步跑，上一步对的 ``success``
  作为下一步的 ``prev_correct``（上下文特征「上一步对错」）；
- **落 StepObservation**：每步记录选中模型的 ``success``（judge 判定，未接 judge 则 None）
  + 端到端时延（本地推理 + 星闪传输）+ token 估算（context/output 长度，见
  :func:`estimate_tokens`，接口只回 (output, latency)，真实 usage 拿不到，故用文档化估算，
  不是伪造达标）；可选 ``--observe-all`` 再采集其余候选档，凑齐 ``answer_table[prefix][model_id]``
  （复用 M1 答案表结构、供 ranking 训练）。

- **严禁 mock**：执行走注入的真机实现（真实运行用 :func:`real_env.build_edge_mesh` +
  :func:`real_env.wire_edge_agent`），单测注入 fake 只验控制流。
- **断点续存**：JSONL 逐条追加，已落盘的 (instance@step) 跳过，不重复跑设备。

用法（operator 在设备上跑）：``python -m device_trajectory --judge --limit 1 --observe-all``。

未接 judge（缺 ``--judge``）时 CLI 显式拒绝采集：judge 为 None 会让每步 ``success`` 恒
None → :mod:`trajectory_retrain` 的 ``build_queries`` 丢弃全部样本（空正确率轨迹）。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import routing_eval
from agent import Agent, InstanceSelector
from common import default_cache_path, utc_now_iso
from interfaces import Context, ModelExecutor, RemoteChannel
from router import BUDGET_POLICY_LOG, ScoreNet
from train import DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_SEED

# 环境变量：覆盖 device_trajectories.jsonl 默认落盘路径（仓库外，不进 git）。
TRAJECTORY_ENV = "AGENTROUTER_DEVICE_TRAJECTORY_PATH"

# token 估算：真实端侧接口只回 (output, latency_ms)（InferenceResult），拿不到 usage；
# 用「~4 字符 ≈ 1 token」的文档化估算喂 V 的时延项（input_tokens/input_tps + output_tokens/output_tps，
# tps 由 M3-⑤ 回填实测值）。真实端到端时延另存 latency_ms（进答案表、仅供延迟对比）。非伪造达标。
TOKENS_PER_CHAR = 4

# 路由候选 = 三档画像（weak/medium/strong），与 M1 训练 GT 一致。
DEFAULT_CANDIDATE_IDS: tuple[str, ...] = routing_eval.TIER_MODEL_IDS


def default_trajectory_path() -> Path:
    """``device_trajectories.jsonl`` 默认路径：``AGENTROUTER_DEVICE_TRAJECTORY_PATH`` 或
    ``~/.cache/agentrouter/device_trajectories.jsonl``。"""
    return default_cache_path(TRAJECTORY_ENV, "device_trajectories.jsonl")


def estimate_tokens(text: str | None) -> int:
    """用「~4 字符 ≈ 1 token」估算 token 数（真实端侧接口不回 usage）。

    只影响 V 时延项的估算尺度；真实端到端时延另存，不混用。
    """
    return max(0, (len(text or "") + (TOKENS_PER_CHAR - 1)) // TOKENS_PER_CHAR)


def step_prefix_id(instance_id: str, step_index: int) -> str:
    """多步轨迹的 prefix 键：``instance@step``（与 M1 答案表 prefix 对齐）。"""
    return f"{instance_id}@{int(step_index)}"


# ---------------------------------------------------------------- StepObservation

@dataclass(frozen=True, slots=True)
class StepObservation:
    """单步、单模型在真实设备上的执行观测（架构方案 §7 ``StepObservation``）。

    - ``success``：该步该模型是否成功（judge 判 correct；``None`` = 未判定，不伪造）；
    - ``end_to_end_latency_ms``：端到端真实时延（本地推理 + 星闪传输）；
    - ``input_tokens`` / ``output_tokens``：token 估算（接口不回 usage，见
      :func:`estimate_tokens`）。
    """

    success: bool | None = None
    end_to_end_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def observation_to_dict(obs: StepObservation) -> dict[str, Any]:
    return {
        "success": obs.success,
        "end_to_end_latency_ms": obs.end_to_end_latency_ms,
        "input_tokens": obs.input_tokens,
        "output_tokens": obs.output_tokens,
    }


def observation_from_dict(data: Mapping[str, Any]) -> StepObservation:
    return StepObservation(
        success=data.get("success"),
        end_to_end_latency_ms=float(data.get("end_to_end_latency_ms") or 0.0),
        input_tokens=int(data.get("input_tokens") or 0),
        output_tokens=int(data.get("output_tokens") or 0),
    )


# ---------------------------------------------------------------- 轨迹 step

@dataclass(frozen=True, slots=True)
class DeviceTrajectoryStep:
    """多步 agent 在真实设备上跑出来的一步轨迹。

    - 身份：``instance_id``（多步实例）+ ``step_index``（步号）+ ``benchmark``（任务类别，
      决定上下文特征的模式）；
    - 路由：``ranked`` / ``scores``（打分步骤）+ ``selected_model_id`` /
      ``selected_device_id`` / ``is_cloud``（选模型/设备步骤）；
    - 执行：``output`` + ``context``（真实执行的上下文文本）；
    - ``observations``：``model_id → StepObservation``——至少含选中模型（执行即观测）；
      ``--observe-all`` 时再补其余候选档，凑齐训练所需的 ``answer_table[prefix][model_id]``。
    """

    instance_id: str
    step_index: int
    benchmark: str
    context: str
    ranked: tuple[str, ...]
    scores: Mapping[str, float]
    selected_model_id: str | None
    selected_device_id: str | None
    is_cloud: bool
    output: str | None
    messages: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    observations: Mapping[str, StepObservation] = field(default_factory=dict)
    total_steps: int | None = None
    collected_at: str = ""

    @property
    def prefix_id(self) -> str:
        """本步在答案表里的 prefix 键：``instance@step``。"""
        return step_prefix_id(self.instance_id, self.step_index)


def step_to_dict(step: DeviceTrajectoryStep) -> dict[str, Any]:
    return {
        "instance_id": step.instance_id,
        "step_index": step.step_index,
        "benchmark": step.benchmark,
        "context": step.context,
        "ranked": list(step.ranked),
        "scores": dict(step.scores),
        "selected_model_id": step.selected_model_id,
        "selected_device_id": step.selected_device_id,
        "is_cloud": step.is_cloud,
        "output": step.output,
        "messages": list(step.messages),
        "observations": {
            m: observation_to_dict(o) for m, o in step.observations.items()
        },
        "total_steps": step.total_steps,
        "collected_at": step.collected_at,
    }


def _int_or_none(value: Any) -> int | None:
    """把 ``value`` 强转 int（容忍 ``None``）；解析失败返回 ``None``（反序列化容错）。"""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def step_from_dict(data: Mapping[str, Any]) -> DeviceTrajectoryStep:
    scores = data.get("scores") or {}
    observations = data.get("observations") or {}
    return DeviceTrajectoryStep(
        instance_id=str(data.get("instance_id") or ""),
        step_index=int(data.get("step_index") or 0),
        benchmark=str(data.get("benchmark") or ""),
        context=str(data.get("context") or ""),
        ranked=tuple(data.get("ranked") or ()),
        scores={str(k): float(v) for k, v in scores.items()},
        selected_model_id=data.get("selected_model_id"),
        selected_device_id=data.get("selected_device_id"),
        is_cloud=bool(data.get("is_cloud", False)),
        output=data.get("output"),
        messages=tuple(data.get("messages") or []),
        observations={
            str(k): observation_from_dict(v) for k, v in observations.items()
        },
        total_steps=_int_or_none(data.get("total_steps")),
        collected_at=str(data.get("collected_at") or ""),
    )


# ---------------------------------------------------------------- judge 抽象

# judge 签名：给定一步 record 与模型输出，判 success；None = 判不了（不猜）。
Judge = Callable[[Mapping[str, Any], str | None], bool | None]


def build_judge_callback(client: Any, *, judge_model_id: str | None = None) -> Judge:
    """构造一个「本地可判」的 judge 回调，供 :class:`DeviceTrajectoryCollector` 注入。

    复用 :func:`evaluator.judge_record`：mtRAG / QMSum 走官方 open-ended LLM judge
    （需真实 client），执行型 workload（swebench / bfcl / pinchbench）走
    :mod:`execution_agent` 本地真执行；判不了返回 ``None``（不猜），如实落 success=None。
    """
    import evaluator

    model_id = judge_model_id or evaluator.DEFAULT_JUDGE_MODEL_ID

    def judge(record: Mapping[str, Any], output: str | None) -> bool | None:
        return evaluator.judge_record(
            record, output or "", client=client, judge_model_id=model_id
        ).correct

    return judge


def missing_judge_reason(judge: Judge | None) -> str | None:
    """未接 judge 时的显式拒绝原因；已接 judge 返回 ``None``。

    judge 为 None 时采集的 ``success`` 恒 None → :mod:`trajectory_retrain` 的
    ``build_queries`` 会丢弃全部样本（空正确率轨迹），故 CLI 拒绝并提示，而非产出
    无用的空轨迹。
    """
    if judge is None:
        return (
            "未接 judge：采集的 success 恒 None，会产出空正确率轨迹，"
            "trajectory_retrain 的 build_queries 将丢弃全部样本。"
            "请用 --judge 注入本地可判的 judge 回调（python -m device_trajectory --judge ...）。"
        )
    return None


# ---------------------------------------------------------------- 落盘存储

class DeviceTrajectoryStore:
    """真实设备轨迹 JSONL 追加落盘（断点续存）。

    ``append`` 一条轨迹 step 一行 JSONL（边跑边写）；``load`` 读回；``existing_prefix_ids``
    返回已落盘的 ``instance@step`` 集合（断点续存去重）。
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else default_trajectory_path()

    @property
    def path(self) -> Path:
        return self._path

    def append(self, step: DeviceTrajectoryStep) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(step_to_dict(step), ensure_ascii=False) + "\n")
            f.flush()

    def load(self) -> list[DeviceTrajectoryStep]:
        steps: list[DeviceTrajectoryStep] = []
        if not self._path.is_file():
            return steps
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    steps.append(step_from_dict(json.loads(line)))
        return steps

    def existing_prefix_ids(self) -> set[str]:
        return {s.prefix_id for s in self.load()}


# ---------------------------------------------------------------- 决策回放/解释（红线 9）

@dataclass(frozen=True, slots=True)
class DecisionReplay:
    """一步路由决策的回放/解释记录（可审计，红线 9）。

    从已落盘的 :class:`DeviceTrajectoryStep` 重建：候选排序 ``ranked``、每档 ``scores``、
    实际 ``selected_model_id`` / ``selected_device_id`` / ``is_cloud``，外加一条可读的
    ``reason``（为什么选中该模型：score 首选 / 换机兜底 / 上云兜底）。
    """

    prefix_id: str
    instance_id: str
    step_index: int
    ranked: tuple[str, ...]
    scores: Mapping[str, float]
    selected_model_id: str | None
    selected_device_id: str | None
    is_cloud: bool
    reason: str
    collected_at: str


def explain_decision(step: DeviceTrajectoryStep) -> str:
    """从一步轨迹重建「为什么选中该模型」的可读理由（确定性，不回跑设备、不猜）。

    理由分层，与 :meth:`DeviceTrajectoryCollector.collect_step` 的落盘口径一致：

    - 上云兜底：本地候选设备不可用/失败，执行 router 首选画像；
    - score 首选：选中模型 = 打分第一候选；
    - 换机兜底：首选设备失败，落到第 k 候选；
    - 无实际执行：本地候选与上云均失败（``selected_model_id`` 为 None）。
    """
    ranked = list(step.ranked)
    selected = step.selected_model_id
    if step.is_cloud:
        return f"上云兜底：本地候选设备不可用/失败，执行 router 首选画像 {selected or '（无）'}"
    if selected is None:
        return "无实际执行：本地候选与上云均失败"
    if not ranked:
        return f"无候选排序，直接执行 {selected}"
    if selected == ranked[0]:
        score = step.scores.get(selected)
        score_s = f"{score:.4f}" if score is not None else "?"
        return f"score 首选：{selected} 打分最高（score={score_s}），排序 {ranked}"
    if selected in ranked:
        k = ranked.index(selected) + 1
        return f"换机兜底：首选 {ranked[0]} 失败，落到第 {k} 候选 {selected}"
    return f"实际执行 {selected}（不在候选排序 {ranked} 中）"


def replay_step(step: DeviceTrajectoryStep) -> DecisionReplay:
    """把一步轨迹重建成可审计的回放记录（候选排序 / 分数 / 选中 / 理由）。"""
    return DecisionReplay(
        prefix_id=step.prefix_id,
        instance_id=step.instance_id,
        step_index=step.step_index,
        ranked=tuple(step.ranked),
        scores=dict(step.scores),
        selected_model_id=step.selected_model_id,
        selected_device_id=step.selected_device_id,
        is_cloud=step.is_cloud,
        reason=explain_decision(step),
        collected_at=step.collected_at,
    )


def replay_to_dict(replay: DecisionReplay) -> dict[str, Any]:
    """:class:`DecisionReplay` → JSON 可序列化字典（供 CLI/日志输出）。"""
    return {
        "prefix_id": replay.prefix_id,
        "instance_id": replay.instance_id,
        "step_index": replay.step_index,
        "ranked": list(replay.ranked),
        "scores": dict(replay.scores),
        "selected_model_id": replay.selected_model_id,
        "selected_device_id": replay.selected_device_id,
        "is_cloud": replay.is_cloud,
        "reason": replay.reason,
        "collected_at": replay.collected_at,
    }


def replay_trajectories(path: Path | str | None = None) -> list[DecisionReplay]:
    """读轨迹 JSONL（默认 :func:`default_trajectory_path`）→ 重建每一步决策回放。

    只读、幂等、不回跑设备：``ranked`` / ``scores`` / ``selected_*`` 直接来自已落盘的
    决策留痕，``reason`` 由 :func:`explain_decision` 从留痕确定性重建。
    """
    return [replay_step(s) for s in DeviceTrajectoryStore(path).load()]


# ---------------------------------------------------------------- 采集点

class DeviceTrajectoryCollector:
    """把「打分 → 选模型 → 执行」在真实设备上跑成一条多步轨迹 step。

    复用 :func:`routing_eval.score_models`（打分）+ :class:`agent.Agent`（选模型/执行），
    不新写执行逻辑；只把每步结果搬运成 :class:`DeviceTrajectoryStep` 落盘。

    - ``model`` / ``skill_profile``：路由打分（真实运行用 M1 训练出的 score 网络 + 画像）；
    - ``selector`` / ``channel`` / ``executor``：三接口真机实现（真实运行用
      :func:`real_env.wire_edge_agent` 接出来的端侧三接口）；
    - ``judge``：判 success 的回调（未接则 success 恒 None，不伪造）；
    - ``observe_all``：除选中模型外，再对 ``candidate_devices`` 里其余候选档各执行一次、
      落 ``observations``，凑齐训练所需的 ``answer_table[prefix][model_id]``。
    """

    def __init__(
        self,
        model: ScoreNet,
        skill_profile: Mapping[str, Mapping[str, float]],
        selector: InstanceSelector,
        channel: RemoteChannel,
        executor: ModelExecutor,
        store: DeviceTrajectoryStore,
        *,
        judge: Judge | None = None,
        model_ids: Sequence[str] | None = None,
        observe_all: bool = False,
        candidate_devices: Mapping[str, str] | None = None,
        forward_budget_ms: float | None = None,
        forward_budget_policy: str = BUDGET_POLICY_LOG,
    ) -> None:
        self._model = model
        self._skill_profile = skill_profile
        self._selector = selector
        self._channel = channel
        self._executor = executor
        self._store = store
        self._judge = judge
        self._model_ids = list(model_ids) if model_ids is not None else list(DEFAULT_CANDIDATE_IDS)
        self._observe_all = observe_all
        self._candidate_devices = dict(candidate_devices or {})
        # 可选时延预算（红线 10）：None = 关闭（默认不破坏）；否则透传给 score_models 做
        # 越界「记录（log）/ 拒绝（reject）」，端侧超时决策可拦截降级。
        self._forward_budget_ms = forward_budget_ms
        self._forward_budget_policy = forward_budget_policy

    @property
    def store(self) -> DeviceTrajectoryStore:
        return self._store

    def _observe(self, record: Mapping[str, Any], ctx: str, output: str | None, latency_ms: float) -> StepObservation:
        """把一次执行结果 + judge 判分落成 :class:`StepObservation`。"""
        success = self._judge(record, output) if self._judge is not None else None
        return StepObservation(
            success=success,
            end_to_end_latency_ms=float(latency_ms),
            input_tokens=estimate_tokens(ctx),
            output_tokens=estimate_tokens(output),
        )

    def _device_for(self, model_id: str) -> str | None:
        """候选档 → 其服务设备（``candidate_devices`` 显式给出：``model_id → device_id``）。"""
        return self._candidate_devices.get(model_id)

    def _observe_candidate(self, record: Mapping[str, Any], ctx: str, model_id: str, device_id: str) -> StepObservation:
        """对非选中候选档在其设备上真实执行一次（失败/断连 → success None，判定不了）。"""
        try:
            output, latency_ms = self._channel.call(device_id, model_id, ctx)
        except Exception:  # noqa: BLE001 - 设备失败如实记 success=None，不伪造
            return StepObservation(success=None, end_to_end_latency_ms=0.0)
        return self._observe(record, ctx, output, latency_ms)

    def collect_step(
        self,
        record: Mapping[str, Any],
        prev_correct: bool | None = None,
        *,
        instance_id: str | None = None,
    ) -> DeviceTrajectoryStep:
        """对一步真实设备路由跑「打分 → 选模型 → 执行」，落一条轨迹 step。

        执行走注入的 channel/executor（真实端侧）；若本地候选耗尽，:class:`agent.Agent`
        上云兜底（executor 用 router 首选画像）。执行抛异常在 agent 内部换机/上云消化；
        最终 executor/channel 也失败的异常原样上抛，本步不落盘，供上层重试。

        ``selected_model_id / selected_device_id / is_cloud`` 用 :meth:`Agent.run`
        返回的**实际执行** Selection 回填（换机/上云兜底后），不预选记录，避免
        把「实际执行的模型/设备」错记成首次候选（C1）。

        ``instance_id`` 由批量采集（:func:`collect_device_trajectories`）传入、与分组/去重
        口径一致；直接单条调用时回退到 :func:`_instance_id_of` 的默认占位。
        """
        ranked, scores = routing_eval.score_models(
            self._model,
            record,
            self._skill_profile,
            prev_correct=prev_correct,
            model_ids=self._model_ids,
            **(
                {"budget_ms": self._forward_budget_ms, "budget_policy": self._forward_budget_policy}
                if self._forward_budget_ms is not None
                else {}
            ),
        )
        ctx: Context = routing_eval.assemble_context(record)
        selection, (output, latency_ms) = Agent(self._selector, self._channel, self._executor).run(ranked, ctx)

        executable = ranked[0] if selection.is_cloud and ranked else selection.model_id
        executed_device = selection.device_id

        observations: dict[str, StepObservation] = {}
        if executable is not None:
            observations[executable] = self._observe(record, ctx, output, latency_ms)
        if self._observe_all:
            for m in self._model_ids:
                if m in observations:
                    continue
                device_id = self._device_for(m)
                if device_id is None:
                    continue
                observations[m] = self._observe_candidate(record, ctx, m, device_id)

        total_steps_i = _int_or_none(record.get("total_steps"))

        step = DeviceTrajectoryStep(
            instance_id=instance_id if instance_id is not None else _instance_id_of(record),
            step_index=_step_index(record),
            benchmark=str(record.get("benchmark") or ""),
            context=ctx,
            ranked=tuple(ranked),
            scores=dict(scores),
            selected_model_id=executable,
            selected_device_id=executed_device,
            is_cloud=selection.is_cloud,
            output=output,
            messages=tuple(record.get("messages") or []),
            observations=observations,
            total_steps=total_steps_i,
            collected_at=utc_now_iso(),
        )
        self._store.append(step)
        return step


# ---------------------------------------------------------------- 多步批量采集

@dataclass(frozen=True, slots=True)
class DeviceCollectionSummary:
    """一次 collect_device_trajectories 的统计结果。"""

    trajectories_path: str
    steps: int  # 候选步数（limit 后）
    collected: int
    skipped: int


def _step_index(record: Mapping[str, Any]) -> int:
    try:
        return int(record.get("step_index") or 0)
    except (TypeError, ValueError):
        return 0


def _instance_id_of(record: Mapping[str, Any], fallback: str = "?") -> str:
    """多步实例 id：``instance_id`` 优先，回退 ``id`` / ``prefix_id`` / ``fallback``。

    ``fallback`` 只用于**单条**记录无任何 id 的场景（调用方自行给稳定占位）；多步批量
    采集统一由 :func:`_ordered_steps` 用 ``__single_{i}`` 占位并**复用**同一个 id 到
    去重与落盘，不再各自用 ``'?'`` 造成「分组用 A、去重用 B」的口径错位（m18）。
    """
    return str(record.get("instance_id") or record.get("id") or record.get("prefix_id") or fallback)


def _ordered_steps(records: Iterable[Mapping[str, Any]]) -> list[tuple[str, Mapping[str, Any]]]:
    """按 (instance 出现顺序, step_index 升序) 摊平多步 records → 有序步列表。"""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for i, rec in enumerate(records):
        iid = _instance_id_of(rec, f"__single_{i}")
        grouped.setdefault(iid, []).append(rec)
    ordered: list[tuple[str, Mapping[str, Any]]] = []
    for iid, recs in grouped.items():
        for rec in sorted(recs, key=_step_index):
            ordered.append((iid, rec))
    return ordered


def collect_device_trajectories(
    collector: DeviceTrajectoryCollector,
    records: Iterable[Mapping[str, Any]],
    *,
    resume: bool = True,
    limit: int | None = None,
) -> DeviceCollectionSummary:
    """把多步 records 逐 (instance, step) 跑真实设备路由，落轨迹 + 断点续存。

    - 同一 instance 内按 step_index 升序，上一步选中模型的 success 作为下一步 prev_correct；
    - ``resume``：跳过 store 已落盘的 instance@step（不重复跑设备）；
    - ``limit``：只处理前 N 步（先跑一小段验证多步循环）。
    """
    done = collector.store.existing_prefix_ids() if resume else set()
    ordered = _ordered_steps(records)
    if limit is not None:
        ordered = ordered[:limit]

    collected = 0
    skipped = 0
    prev_by_instance: dict[str, bool | None] = {}
    for iid, record in ordered:
        pid = step_prefix_id(iid, _step_index(record))
        if resume and pid in done:
            skipped += 1
            continue
        step = collector.collect_step(record, prev_correct=prev_by_instance.get(iid), instance_id=iid)
        collected += 1
        done.add(pid)
        obs = step.observations.get(step.selected_model_id) if step.selected_model_id is not None else None
        prev_by_instance[iid] = obs.success if obs is not None else None

    return DeviceCollectionSummary(
        trajectories_path=str(collector.store.path),
        steps=len(ordered),
        collected=collected,
        skipped=skipped,
    )


# ---------------------------------------------------------------- 候选设备映射

def invert_device_profiles(device_profiles: Mapping[str, str]) -> dict[str, str]:
    """``device_id → 画像 id`` 反转为 ``画像 id → device_id``（observe-all 找候选设备用）。"""
    return {profile: device_id for device_id, profile in device_profiles.items()}


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m device_trajectory",
        description="M3-⑦ 真实设备轨迹采集：真实设备多步路由 → StepObservation + JSONL 落盘。",
    )
    parser.add_argument("--limit", type=int, default=None, help="只采集前 N 步（真实设备执行；先用小 N 验证）。")
    parser.add_argument("--trajectories-path", default=None, help=f"轨迹 JSONL 落盘路径（默认 {default_trajectory_path()}）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（多步 records 来源）。")
    parser.add_argument("--records-path", default=None, help="真实 agent 多步 records 的 JSONL（替代 --data-dir 的真实会话 records）。")
    parser.add_argument("--state", default=None, help="路由 score 网络 state_dict 路径（M1 训练产物；缺失则从 M1 数据训练）。")
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="路由 score 网络训练轮数（离线，秒级）。")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="score 网络学习率。")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="score 网络训练随机种子。")
    parser.add_argument("--observe-all", action="store_true", help="采集其余候选档，凑齐 answer_table[prefix][model_id]（训练数据集必需）。")
    parser.add_argument("--no-resume", action="store_true", help="无视已落盘轨迹，从头重采（会重复跑设备）。")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="注入本地可判的 judge 回调（evaluator.judge_record + 真实 API），判定每步 success；"
        "未接 judge 时拒绝采集（success 恒 None → 重训丢弃全部样本）。",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="决策回放/解释（红线 9）：读轨迹 JSONL（--trajectories-path）重建候选排序/分数/选中/理由"
        "并逐行打印 JSON，不回跑设备、不接 judge。",
    )
    parser.add_argument(
        "--forward-budget-ms",
        type=float,
        default=None,
        help="端侧 score 前向时延预算（毫秒，红线 10）：超过预算按 --forward-budget-policy 记录/拒绝，"
        "缺省关闭（不破坏）。",
    )
    parser.add_argument(
        "--forward-budget-policy",
        default=BUDGET_POLICY_LOG,
        choices=[BUDGET_POLICY_LOG, "reject"],
        help="超预算策略：log = 记录告警后继续；reject = 抛 LatencyBudgetViolation 拦截降级（默认 log）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 决策回放（红线 9）：短路在读轨迹 JSONL 上，不回跑设备，也不要求 judge。
    if args.replay:
        replays = replay_trajectories(args.trajectories_path)
        for r in replays:
            print(json.dumps(replay_to_dict(r), ensure_ascii=False))
        print(f"回放决策步数 : {len(replays)}", file=sys.stderr)
        return 0

    # judge 接线：--judge 注入本地可判的 judge 回调（真实 API 判 success）；不接则显式
    # 拒绝采集，避免 success 恒 None → trajectory_retrain 丢弃全部样本（空正确率轨迹）。
    judge: Judge | None = None
    if args.judge:
        import config as _config
        import evaluator
        from scoring_pipeline import OpenAIApiClient

        client = OpenAIApiClient(
            _config.load_secrets(), timeout=evaluator.DEFAULT_JUDGE_TIMEOUT_S
        )
        judge = build_judge_callback(client)

    reason = missing_judge_reason(judge)
    if reason is not None:
        print(reason, file=sys.stderr)
        return 1

    # 延迟 import：CLI 才需要数据加载 + 真机接线 + 训练，库/单测用法不碰这些。
    import skill_eval
    import train
    import torch
    from real_env import EDGE_DEVICE_PROFILES, EdgeProfileExecutor, build_edge_mesh, wire_edge_agent

    # 路由模型 + 画像特征：--state 只跳过训练，仍从 M1 数据重建 skill_profile——画像特征
    # 必须与训练分布对齐，空 skill_profile 会让预训练 state 用空画像特征前向、路由退化
    # （m12）。records 同时供 build_skill_profile 与后续多步采集。
    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)
    benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    skill_profile = skill_eval.build_skill_profile(answer_table, benchmark_of)

    if args.state:
        model = ScoreNet()
        model.load_state_dict(torch.load(args.state, map_location="cpu"))
    else:
        queries = train.build_queries(answer_table, records, skill_profile)
        if not queries:
            print("没有含 correct 的 prefix，无法训练路由 score 网络；请先跑 M1 ④a④b 产出 runs/verdicts。")
            return 0
        model = train.train_score_net(queries, epochs=args.epochs, lr=args.lr, seed=args.seed)

    # 真机接线：三台端侧设备组网，本地 device-strong 星闪发现邻居，复用 agent 纯逻辑。
    from mesh_env import SparkLinkMedium

    medium = SparkLinkMedium()
    node_ids = ["device-weak", "device-medium", "device-strong"]
    nodes = build_edge_mesh(node_ids, medium)
    local = nodes["device-strong"]
    local.registry.discover()
    selector, _agent = wire_edge_agent(local)
    channel = local.channel
    executor = EdgeProfileExecutor(local.device_id)

    # records 来源：真实会话 JSONL 优先，否则 TwinRouterBench 多步 records。
    if args.records_path:
        records = {
            step_prefix_id(_instance_id_of(r), _step_index(r)): r
            for r in (json.loads(l) for l in Path(args.records_path).read_text(encoding="utf-8").splitlines() if l.strip())
        }

    if not records:
        print("没有可采集的多步 records；请用 --records-path 提供真实会话 records，"
              "或提供 --data-dir（+ runs/verdicts）用 TwinRouterBench 多步 records。")
        return 0

    store = DeviceTrajectoryStore(args.trajectories_path)
    collector = DeviceTrajectoryCollector(
        model,
        skill_profile,
        selector,
        channel,
        executor,
        store,
        judge=judge,
        observe_all=args.observe_all,
        candidate_devices=invert_device_profiles(EDGE_DEVICE_PROFILES),
        forward_budget_ms=args.forward_budget_ms,
        forward_budget_policy=args.forward_budget_policy,
    )

    summary = collect_device_trajectories(
        collector,
        records.values(),
        resume=not args.no_resume,
        limit=args.limit,
    )

    print(f"trajectories_path : {summary.trajectories_path}")
    print(f"候选步数          : {summary.steps}")
    print(f"本次采集          : {summary.collected}")
    print(f"跳过（已落盘）    : {summary.skipped}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())