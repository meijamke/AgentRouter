"""⑥c 实例选择层 + agent 纯逻辑（docs/M1-详细设计.md §5/§6，架构 v26 §3/§4.2）。

实例选择层（:class:`InstanceSelector`）只依赖 ``DeviceRegistry`` 接口（查设备状态），
不 import 真机/星闪/锁库；agent（:class:`Agent`）拿选择层给的 ``(模型id, 设备id)``
后调 ``RemoteChannel`` / ``ModelExecutor``。M1 设备退化为「同一批云模型」，
可用性过滤 / 折扣排序 / 锁 / 换机 / 上云都是纯逻辑分支，M3 换真机实现时逻辑复用。

控制流（§6）::

    拿画像 id 排序 [id1, id2, ...]：
        for id in 排序:
            devices = DeviceRegistry.query() 中部署了该 id 的设备
            ① 可用性过滤（在线/内存/电量/温度/负载/部署/模型不 busy）
            ② 按「设备折扣 d 降序 + 网络时延升序」排候选
            ③ 选 (模型id, 设备id) 返回；执行失败 → 回这层要下一个（换机）
        # 本地候选都不满足
        上云：先过 cloud_policy 决策点（询问用户），获准才 ModelExecutor 云侧问询
              （router 首选画像）；未获准 → 抛 CloudNotAllowedError

关键点：

- **只依赖三接口 + 画像数据模型**：本模块只 import :mod:`interfaces`（DeviceRegistry /
  ModelExecutor / RemoteChannel / DeviceState）与 :mod:`schema`（``ModelProfile``，纯数据
  模型，供复合画像读 proposers/aggregator），不 import 设备实现（device_env）或真机/星闪/
  锁库；registry / channel / executor / profiles 全部注入，单测注入 fake、其余逻辑真跑；
- **只验控制流**：可用性过滤 / 折扣 / 锁 / 换机 / 上云的分支全真测（fake 注入），
  不验「设备选择/跨设备」语义（M3 真机才验）；
- **锁 = 占用标记 + 租约超时**（纯逻辑，用 registry 的 busy 标记抽象）：``DeviceRegistry``
  只读，选择层在本地维护 ``device_id → 租约到期时刻``；超时自动释放；
- **路由链安全（红线 8）**：注入 ``capabilities``（``device_id → DeviceCapability``，设备只接
  允许的档位 + 任务类型）与 ``query_guard``（:class:`route_security.RoutingGuard`，query 输入
  校验 + 额度）；默认均未注入 → 全放行，行为等同 M1 现状。query 被守卫拒绝时抛
  :class:`route_security.QueryRejected`，不外发到任何设备；
- **资源公平（红线 7）**：注入 ``usage_budget``（按设备/时间窗的占用用量预算）与
  ``consent``（占用他机需用户同意）两个可注入决策点，默认允许/无配额（等同现状）；
  预算耗尽或未征得同意的设备在可用性过滤阶段即被排除；
- **复合实例（工单 M3.5-②）**：注入 ``profiles``（``model_id → ModelProfile``）后，
  ``select()`` 对复合画像（``kind == "composite"``）返回一组设备——proposer 各占一台 +
  aggregator 占一台，整组全部可用且空闲才命中；选中时对整组加锁，调用失败整组标记
  失败回退下一个复合实例。单模型路径行为不变。
- **复合调用（工单 M3.5-③）**：``Agent.run`` 命中复合实例（``Selection.is_composite``）
  时并行调 k 个 proposer 设备出新回答，再用 MoA「Aggregate-and-Synthesize」提示词
  （:func:`build_aggregate_synthesize_prompt`）交给 aggregator 设备综合成 1 份回答返回；
  任一调用失败整组标记失败回退。聚合只针对纯文本回答，工具调用仍回主 agent 执行。
- **折扣 d = 本端实测速度 ÷ 标准速度**：M1 设备是同一批云模型，d 由注入的默认值提供
  （默认 1.0），真机才实采；
- **网络时延 = 注入点 ``latency``（设备↔设备 RTT）**：排序第二维（折扣并列时 RTT 小者优先，
  见 D1）；M1 默认 0.0 保持现状不变，M3 接 ``real_latency`` 的滑动平均 RTT；
- **上云决策点 = 注入点 ``cloud_policy``**：本地候选耗尽时先询问是否上云（见 D2）；M1 默认
  True 自动上云（现状不变），上层实现「通知用户是否上云」（§3.1/§8），拒绝时抛
  ``CloudNotAllowedError``、不静默上云；
- **超时即失败**：channel/executor 抛**已知调用失败**（``CallFailure`` /
  ``ConnectionError`` / ``TimeoutError``）视为「调用失败」→ 换机；本地耗尽 → 上云。
  编程缺陷（ValueError/TypeError 等）原样上抛，不吞成死循环换机。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from interfaces import (
    CallFailure,
    CloudNotAllowedError,
    Context,
    DeviceRegistry,
    DeviceState,
    InferenceResult,
    ModelExecutor,
    RemoteChannel,
)
from route_security import DeviceCapability, QueryRejected, RoutingGuard
from schema import ModelProfile

# ------------------------------------------------------------------ 默认阈值/折扣

# 可用性过滤默认阈值（M1 占位值；真机阈值 M3 按端侧实测校准）。
DEFAULT_MIN_MEMORY_GB = 4.0
DEFAULT_MIN_BATTERY_PCT = 20.0
DEFAULT_MAX_TEMPERATURE_C = 80.0
DEFAULT_MAX_LOAD = 0.9

# 设备折扣默认值（M1 设备退化为同一批云模型 → d=1.0；真机实采覆盖）。
DEFAULT_DISCOUNT = 1.0

# 锁租约默认时长（秒）。
DEFAULT_LEASE_SECONDS = 300.0

# 折扣函数签名：(device_id, model_id) -> 设备折扣 d（越大越优先）。
DiscountFn = Callable[[str, str], float]


def _default_discount(device_id: str, model_id: str) -> float:
    """M1 默认折扣：设备退化为同一批云模型，本端速度 = 标准速度 → d=1.0。"""
    return DEFAULT_DISCOUNT


# 网络时延函数签名：(device_id, model_id) -> RTT 毫秒（越小越优先）。
LatencyFn = Callable[[str, str], float]


def _default_latency(device_id: str, model_id: str) -> float:
    """M1 默认网络时延：设备退化为同一批云模型、无真实 RTT → 0.0（排序现状不变）。"""
    return 0.0


# 上云决策点签名：本地候选耗尽时是否允许上云（§3.1/§8「通知用户是否上云」）。
CloudPolicyFn = Callable[[], bool]


def _default_cloud_policy() -> bool:
    """M1 默认上云决策：库内无交互式用户，自动允许上云（保持现状）。"""
    return True


# ------------------------------------------------------------------ 资源公平（红线 7）

# 设备占用配额（红线 7）：按设备/时间窗的用量预算。选择层在授予租约**前**经此决策点
# 问「该设备在本时间窗内是否还有剩余预算」；True=可占用，False=预算耗尽、跳过。
# 签名 (device_id, model_id, now, duration) -> bool，duration = 拟占用时长（= 租约时长）。
UsageBudgetFn = Callable[[str, str, float, float], bool]

# 占用他机需用户同意（红线 7）：占用别处的设备须征得该设备用户同意。
# True=已征得同意可占用，False=无同意、跳过。签名 (device_id, model_id) -> bool。
ConsentFn = Callable[[str, str], bool]


def _default_usage_budget(device_id: str, model_id: str, now: float, duration: float) -> bool:
    """M1 默认无配额：任何设备任何时刻都允许占用（等同现状）。"""
    return True


def _default_consent(device_id: str, model_id: str) -> bool:
    """M1 默认允许：设备退化为同一批云模型，无「他机」需另行同意（等同现状）。"""
    return True


@dataclass
class WindowedUsageBudget:
    """红线 7 参考实现：按设备/时间窗的占用用量预算（可注入 :class:`InstanceSelector`）。

    语义：每台设备在长度为 ``window_seconds`` 的滑动时间窗内，累计占用时长不超过
    ``budget_seconds`` 秒。选择层授予租约前用 :meth:`__call__` 做**只读**判断（拟占用
    ``duration`` 秒后是否仍 ≤ 预算），授予租约后用 :meth:`consume` 记账；``__call__``
    本身不消耗预算，避免候选排序时误扣被丢弃候选的预算。

    只依赖单调时间参数（由选择层传入 ``now``），不 import 真机/星闪/锁库，纯逻辑可单测。
    ``budget_seconds < 0`` 表示无配额上限（等同默认允许）。
    """

    budget_seconds: float  # 每时间窗内每台设备允许的最大累计占用时长（秒）；<0 = 无上限
    window_seconds: float  # 时间窗长度（秒）
    _usage: dict[str, list[tuple[float, float]]] = field(
        default_factory=dict
    )  # device_id → [(占用开始时刻, 占用时长)]

    def __call__(self, device_id: str, model_id: str, now: float, duration: float) -> bool:
        """只读判断：时间窗内累计占用 + 拟占用 ``duration`` 是否 ≤ ``budget_seconds``。"""
        if self.budget_seconds < 0:
            return True
        self._prune(device_id, now)
        used = sum(dur for _, dur in self._usage.get(device_id, ()))
        return used + duration <= self.budget_seconds

    def consume(self, device_id: str, now: float, duration: float) -> None:
        """记一笔占用（选择层授予租约时调用）；只记不判。"""
        self._prune(device_id, now)
        self._usage.setdefault(device_id, []).append((now, duration))

    def _prune(self, device_id: str, now: float) -> None:
        """丢掉已滑出时间窗的占用（开始时刻 < now - window_seconds）。"""
        floor = now - self.window_seconds
        entries = self._usage.get(device_id)
        if entries:
            self._usage[device_id] = [(s, d) for s, d in entries if s >= floor]


# ------------------------------------------------------------------ MoA 聚合提示词


# MoA「Aggregate-and-Synthesize」聚合提示词（复用 together/MoA 原文，工单 M3.5-③）。
# 让 aggregator 评估多份回答、去偏、综合成一份高质量回复；只针对纯文本回答，
# 工具调用仍由主 agent 拿到最终回答后照常执行。
MOA_AGGREGATE_SYNTHESIZE_TEMPLATE = (
    "You have been provided with a set of responses from various open-source models to "
    "the latest user query. Your task is to synthesize these responses into a single, "
    "high-quality response. It is crucial to critically evaluate the information provided "
    "in these responses, recognizing that some of it may be biased or incorrect. Your "
    "response should not simply replicate the given answers but should offer a refined, "
    "accurate, and comprehensive reply to the instruction. Ensure your response is "
    "well-structured, coherent, and adheres to the highest standards of accuracy and "
    "reliability.\n\n"
    "User query:\n{query}\n\n"
    "Responses from models:\n{responses}"
)


def build_aggregate_synthesize_prompt(query: str, responses: Sequence[str]) -> str:
    """组装 MoA「Aggregate-and-Synthesize」聚合提示词（复用 MoA 原文）。

    把 k 份 proposer 回答按序编号嵌入 MoA 原文（评估多份、去偏、综合成高质量回复），
    供 aggregator 模型综合成 1 份回答。``responses`` 顺序稳定（与 proposer 画像顺序一致）。
    """
    numbered = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(responses))
    return MOA_AGGREGATE_SYNTHESIZE_TEMPLATE.format(query=query, responses=numbered)


# ------------------------------------------------------------------ 选择结果


@dataclass(frozen=True, slots=True)
class DeviceAssignment:
    """复合实例中一个角色（proposer / aggregator）的设备分配。

    复合画像的实例 = 一组设备：``proposers`` 每个画像占一台 + ``aggregator`` 占一台。
    """

    role: str  # "proposer" / "aggregator"
    model_id: str  # 该角色需部署的画像 id
    device_id: str  # 命中的设备 id


@dataclass(frozen=True, slots=True)
class Selection:
    """一次实例选择的结果：命中本地设备（单模型 / 复合实例），或上云。

    - 单模型本地命中：``model_id`` / ``device_id`` 均非 None，``assignments`` 为空；
    - 复合画像本地命中：``model_id`` 为复合画像 id，``device_id`` 为 None，
      ``assignments`` 描述整组设备（proposer 各一台 + aggregator 一台）；
    - 上云：``model_id`` / ``device_id`` 均 None，``assignments`` 为空。
    """

    model_id: str | None
    device_id: str | None
    assignments: tuple[DeviceAssignment, ...] = ()

    @property
    def is_cloud(self) -> bool:
        """本地候选都不满足（单模型无设备、复合无成组设备）→ 上云。"""
        return self.device_id is None and not self.assignments

    @property
    def is_composite(self) -> bool:
        """是否复合实例（一组设备，非单台、非上云）。"""
        return bool(self.assignments)

    @property
    def device_ids(self) -> tuple[str, ...]:
        """本实例占用的全部设备 id（单模型 1 台；复合 k+1 台；上云空）。"""
        if self.assignments:
            return tuple(a.device_id for a in self.assignments)
        if self.device_id is not None:
            return (self.device_id,)
        return ()

    @classmethod
    def cloud(cls) -> "Selection":
        """构造「上云」结果。"""
        return cls(None, None)


# ------------------------------------------------------------------ 实例选择层


class InstanceSelector:
    """实例选择层纯逻辑：模型 id 排序 → 设备实例（§6）。

    - 单模型画像 → 一台设备；
    - 复合画像（注入 ``profiles`` 里 ``kind == "composite"``）→ 一组设备
      （proposer 各一台 + aggregator 一台，全部可用且空闲）。

    只依赖 ``DeviceRegistry.query()``；内部本地维护两处状态：

    - ``_locks``：``device_id → 租约到期时刻``（占用标记 + 租约超时）；
    - ``_failed``：本回合执行失败的 ``device_id`` 集合（换机排除）。

    ``DeviceRegistry`` 只读；锁/失败状态都记在本地，不写回 registry（M3 真机才有
    共享锁/KV，此处用 busy 标记抽象）。

    红线 8 安全（设备能力隔离）：注入 ``capabilities``（``device_id → DeviceCapability``）
    后，候选设备在可用性过滤阶段还会按「该设备允许的档位 + 任务类型」过滤——设备只接
    允许范围内的路由请求，超出即隔离。默认 ``capabilities=None`` → 全放行，等同 M1 现状。
    红线 7 资源公平：注入 ``usage_budget``（按设备/时间窗的占用用量预算，授予租约时
    经 ``consume`` 记账）与 ``consent``（占用他机需用户同意）两个决策点；默认均为
    允许/无配额，行为等同未注入（M1 现状）。
    """

    def __init__(
        self,
        registry: DeviceRegistry,
        *,
        discount: DiscountFn | None = None,
        latency: LatencyFn | None = None,
        profiles: Mapping[str, ModelProfile] | None = None,
        capabilities: Mapping[str, DeviceCapability] | None = None,
        min_memory_gb: float = DEFAULT_MIN_MEMORY_GB,
        min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
        max_temperature_c: float = DEFAULT_MAX_TEMPERATURE_C,
        max_load: float = DEFAULT_MAX_LOAD,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        usage_budget: UsageBudgetFn | None = None,
        consent: ConsentFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._discount = discount if discount is not None else _default_discount
        self._latency = latency if latency is not None else _default_latency
        self._profiles: Mapping[str, ModelProfile] = (
            profiles if profiles is not None else {}
        )
        self._capabilities: Mapping[str, DeviceCapability] = (
            capabilities if capabilities is not None else {}
        )
        self._min_memory_gb = min_memory_gb
        self._min_battery_pct = min_battery_pct
        self._max_temperature_c = max_temperature_c
        self._max_load = max_load
        self._lease_seconds = lease_seconds
        self._usage_budget = (
            usage_budget if usage_budget is not None else _default_usage_budget
        )
        self._consent = consent if consent is not None else _default_consent
        self._clock = clock
        self._locks: dict[str, float] = {}  # device_id → 租约到期时刻（单调钟）
        self._failed: set[str] = set()  # 本回合执行失败的 device_id

    # ------------------------------------------------------------ 状态管理

    def reset(self) -> None:
        """清空锁与失败集合（每次新请求开始时调用）。"""
        self._locks.clear()
        self._failed.clear()

    def release_instance(self, selection: Selection) -> None:
        """复合实例执行成功 → 释放整组设备锁（单模型选择同样适用）。"""
        for device_id in selection.device_ids:
            self._locks.pop(device_id, None)

    def mark_instance_failed(self, selection: Selection) -> None:
        """复合实例执行失败 → 释放整组锁并标记整组设备失败，回退下一个复合实例。"""
        for device_id in selection.device_ids:
            self._locks.pop(device_id, None)
            self._failed.add(device_id)

    def _grant_lease(self, device_id: str, now: float) -> None:
        """授予租约：打锁 + 上报占用用量（预算对象支持 ``consume`` 时）。

        锁/租约见 §6；占用用量上报给注入的 ``usage_budget``（红线 7 配额）。默认预算
        是纯函数、没有 ``consume``，什么都不记（等同现状不计配额）。
        """
        self._locks[device_id] = now + self._lease_seconds
        consume = getattr(self._usage_budget, "consume", None)
        if consume is not None:
            consume(device_id, now, self._lease_seconds)

    # ------------------------------------------------------------ 选择

    def select(
        self,
        ranked_model_ids: Sequence[str],
        ctx: Context | None = None,
        *,
        task_mode: str | None = None,
    ) -> Selection:
        """按画像 id 排序选一个可用实例；本地候选都不满足 → 上云。

        单模型画像选一台设备；复合画像（``profiles`` 里 ``kind == "composite"``）
        选一组设备（proposer 各一台 + aggregator 一台），整组可用且空闲才命中。

        ``ctx`` 在 M1 不参与选择，保留给 M3 上下文相关选择（如按上下文大小估时延）。
        ``task_mode`` 为本次请求的任务类型（``context_encoder`` 的 single/multi/tool），
        注入 ``capabilities`` 后用于设备能力隔离；``None`` 表示不按任务类型过滤。
        """
        now = self._clock()
        for model_id in ranked_model_ids:
            profile = self._profiles.get(model_id)
            if profile is not None and profile.is_composite:
                selection = self._select_composite(model_id, profile, now, task_mode)
                if selection is not None:
                    return selection
                continue  # 本复合画像无成组可用设备 → 试下一个画像
            for device in self._available_candidates(model_id, now, task_mode):
                self._grant_lease(device.device_id, now)
                return Selection(model_id=model_id, device_id=device.device_id)
        return Selection.cloud()

    def _available_candidates(
        self, model_id: str, now: float, task_mode: str | None = None
    ) -> list[DeviceState]:
        """部署了 ``model_id`` 且通过可用性过滤的候选，按「折扣 d 降序 + 网络时延升序」排。"""
        deployed = [
            d for d in self._registry.query() if model_id in d.deployed_models
        ]
        candidates = [d for d in deployed if self._is_available(d, model_id, now, task_mode)]
        # 折扣 d 降序（越大越优先）；并列按网络时延升序（越小越优先）；再并列按
        # device_id 稳定排序。M1 默认 latency=0 → 退化为「折扣降序 + device_id 升序」。
        candidates.sort(
            key=lambda d: (
                -self._discount(d.device_id, model_id),
                self._latency(d.device_id, model_id),
                d.device_id,
            )
        )
        return candidates

    def _select_composite(
        self,
        model_id: str,
        profile: ModelProfile,
        now: float,
        task_mode: str | None = None,
    ) -> Selection | None:
        """复合画像 → 复合实例：proposer 各占一台 + aggregator 占一台，全可用 + 全空闲。

        每个角色从「部署该画像且可用」的候选里选一台，且整组设备互不相同（proposer
        各占一个 + aggregator 占一个 = k+1 台）。组齐第一组后对整组加锁并返回复合实例；
        任一角色无可用设备或组不齐互不相同的一组 → None（试下一个画像 / 上云）。
        """
        if profile.aggregator is None:
            return None
        roles: list[tuple[str, str]] = [
            ("proposer", p) for p in profile.proposers
        ] + [("aggregator", profile.aggregator)]
        candidates: list[list[DeviceState]] = []
        for _, role_model_id in roles:
            role_candidates = self._available_candidates(role_model_id, now, task_mode)
            if not role_candidates:
                return None
            candidates.append(role_candidates)

        assigned = self._assign_composite_devices(roles, candidates)
        if assigned is None:
            return None
        for _, _, device in assigned:
            self._grant_lease(device.device_id, now)
        return Selection(
            model_id=model_id,
            device_id=None,
            assignments=tuple(
                DeviceAssignment(role, role_model_id, device.device_id)
                for role, role_model_id, device in assigned
            ),
        )

    def _assign_composite_devices(
        self,
        roles: list[tuple[str, str]],
        candidates: list[list[DeviceState]],
    ) -> list[tuple[str, str, DeviceState]] | None:
        """为每个角色选一台互不相同的设备（回溯，返回第一组可行分配）。

        候选已按「折扣降序 + 网络时延升序 + device_id 升序」排好，回溯按角色顺序取
        字典序第一组；设备被前一个角色占用则跳过，保证「proposer 各占一个 + aggregator
        占一个」的 k+1 台互不相同。选不齐 → None。
        """
        used: set[str] = set()
        assigned: list[tuple[str, str, DeviceState]] = []

        def backtrack(index: int) -> bool:
            if index == len(roles):
                return True
            role, role_model_id = roles[index]
            for device in candidates[index]:
                if device.device_id in used:
                    continue
                used.add(device.device_id)
                assigned.append((role, role_model_id, device))
                if backtrack(index + 1):
                    return True
                assigned.pop()
                used.remove(device.device_id)
            return False

        return assigned if backtrack(0) else None

    def _is_available(
        self, device: DeviceState, model_id: str, now: float, task_mode: str | None = None
    ) -> bool:
        """可用性过滤：在线 + 内存足够 + 电量足够 + 温度不超 + 负载不高 +
        模型不 busy + 未被本层锁占用 + 本回合未被标记失败 + 设备能力隔离（红线 8）+
        占用预算未耗尽 + 已征得用户同意（红线 7）。"""
        return (
            device.online
            and device.memory_available_gb >= self._min_memory_gb
            and device.battery_pct >= self._min_battery_pct
            and device.temperature_c <= self._max_temperature_c
            and device.load <= self._max_load
            and not device.model_busy.get(model_id, False)
            and not self._is_locked(device.device_id, now)
            and device.device_id not in self._failed
            and self._capability_allows(device.device_id, model_id, task_mode)
            and self._usage_budget(device.device_id, model_id, now, self._lease_seconds)
            and self._consent(device.device_id, model_id)
        )

    def _capability_allows(
        self, device_id: str, model_id: str, task_mode: str | None
    ) -> bool:
        """设备能力隔离（红线 8）：设备只接允许的档位 + 任务类型；未声明 → 全放行。

        档位取 ``model_id`` 对应画像的 ``tier``（画像未注入时 ``None``，不按档位过滤）；
        任务类型取 ``task_mode``（``None`` 不按任务类型过滤）。
        """
        if not self._capabilities:
            return True
        capability = self._capabilities.get(device_id)
        if capability is None:
            return True
        profile = self._profiles.get(model_id)
        tier = profile.tier if profile is not None else None
        return capability.allows(tier=tier, mode=task_mode)

    def _is_locked(self, device_id: str, now: float) -> bool:
        """是否仍在本层锁的租约内（租约到期自动释放）。"""
        expiry = self._locks.get(device_id)
        return expiry is not None and expiry > now


# ------------------------------------------------------------------ agent


class Agent:
    """M1 agent：选实例 → 调 RemoteChannel；失败换机；本地耗尽 → 上云 ModelExecutor。

    只依赖注入的 :class:`InstanceSelector` / :class:`RemoteChannel` /
    :class:`ModelExecutor`（三接口的 mock 实现），不 import 真机/星闪/锁库。
    单模型走 ``channel.call``；复合画像（工单 M3.5-③）走 :meth:`_run_composite`：
    并行 proposer + aggregator 用 MoA 提示词综合。M1 真实接线示例（在入口层做，
    不在本模块）：::

        from device_env import StaticDeviceRegistry, CloudModelExecutor, CloudRemoteChannel
        selector = InstanceSelector(StaticDeviceRegistry())
        agent = Agent(selector, CloudRemoteChannel(), CloudModelExecutor())

    红线 8 安全：可选注入 ``query_guard``（:class:`route_security.RoutingGuard`，query
    输入校验+额度，见 :meth:`run`）与 ``task_mode``（透传实例选择层的设备能力隔离）。
    """

    def __init__(
        self,
        selector: InstanceSelector,
        channel: RemoteChannel,
        executor: ModelExecutor,
        *,
        query_guard: RoutingGuard | None = None,
        cloud_policy: CloudPolicyFn | None = None,
    ) -> None:
        self._selector = selector
        self._channel = channel
        self._executor = executor
        self._query_guard = query_guard
        self._cloud_policy = (
            cloud_policy if cloud_policy is not None else _default_cloud_policy
        )

    def run(
        self,
        ranked_model_ids: Sequence[str],
        ctx: Context,
        *,
        task_mode: str | None = None,
    ) -> tuple[Selection, InferenceResult]:
        """按画像 id 排序执行推理；执行失败换机，本地候选耗尽 → 上云问询。

        单模型：``channel.call(设备, 画像, ctx)``；复合画像（``Selection.is_composite``）：
        并行调 k 个 proposer 设备出新回答 → aggregator 用 Aggregate-and-Synthesize
        提示词综合成 1 份（工单 M3.5-③）。

        换机：``channel.call`` 抛已知调用失败（``CallFailure`` 表示 status != ok 或
        网络/鉴权失败，``ConnectionError``/``TimeoutError`` 表示链路/超时）→ 整组/单台
        标记失败 → 回选择层要下一个候选；本地候选耗尽（含全部失败）→ 先过 ``cloud_policy``
        决策点（§3.1/§8「通知用户是否上云」）：获准才用 ``ModelExecutor`` 上云（router
        首选画像），未获准抛 ``CloudNotAllowedError``、不静默上云。

        返回 ``(selection, (output, latency_ms))``：``selection`` 是**实际执行**的最终
        选择（换机/上云兜底后），``output`` / ``latency_ms`` 是该选择的推理结果。
        上层据此回填「选中模型/设备/is_cloud」，避免先预选再重选造成的错标（C1/M4）。

        红线 8 安全：注入 ``query_guard`` 时，先校验 ``ctx``，拒绝 → 抛
        :class:`route_security.QueryRejected`（不外发任何设备）；``task_mode`` 透传给
        实例选择层做设备能力隔离（``None`` 不按任务类型过滤）。二者默认关闭，等同 M1。
        """
        if not ranked_model_ids:
            raise ValueError("ranked_model_ids 不能为空")
        if self._query_guard is not None:
            verdict = self._query_guard.check(ctx)
            if not verdict.allowed:
                raise QueryRejected(verdict.reason)

        self._selector.reset()
        selection = self._selector.select(ranked_model_ids, ctx, task_mode=task_mode)
        while not selection.is_cloud:
            try:
                if selection.is_composite:
                    result = self._run_composite(selection, ctx)
                else:
                    model_id = selection.model_id
                    device_id = selection.device_id
                    assert model_id is not None and device_id is not None  # is_cloud=False 保证
                    result = self._channel.call(device_id, model_id, ctx)
            except (CallFailure, ConnectionError, TimeoutError):
                # 已知调用失败（超时/网络/鉴权/对端执行失败）→ 整组（复合）/单台（单模型）
                # 标记失败，回下一个候选。编程缺陷（ValueError/TypeError 等）不在此列，
                # 原样上抛，避免被吞成死循环换机。
                self._selector.mark_instance_failed(selection)
                selection = self._selector.select(ranked_model_ids, ctx, task_mode=task_mode)
                continue
            self._selector.release_instance(selection)
            return selection, result

        # 本地候选都不满足 → 上云：先过 cloud_policy 决策点（§3.1/§8「通知用户是否上云」）。
        # 未获准 → 抛明确错误、不静默上云；获准 → 用 router 首选画像云侧问询。
        if not self._cloud_policy():
            raise CloudNotAllowedError(ranked_model_ids[0])
        return selection, self._executor.execute(ranked_model_ids[0], ctx)

    def _run_composite(self, selection: Selection, ctx: Context) -> InferenceResult:
        """复合画像执行：并行 k 个 proposer 出新回答 → aggregator 用 MoA 提示词综合。

        1. 并行调 k 个 proposer 设备（``channel.call``，线程池并发；I/O 密集）；
        2. 把 k 份回答按序嵌入 Aggregate-and-Synthesize 提示词（MoA 原文）；
        3. aggregator 设备综合成 1 份回答返回。

        延迟 = max(proposer 延迟) + aggregator 延迟（proposer 并行、aggregator 串行）。
        聚合只针对纯文本回答，工具调用仍回主 agent 照常执行；任一 proposer / aggregator
        调用失败 → 异常上抛，由 :meth:`run` 整组标记失败回退下一个复合实例。
        """
        proposers = [a for a in selection.assignments if a.role == "proposer"]
        aggregators = [a for a in selection.assignments if a.role == "aggregator"]
        if not proposers or len(aggregators) != 1:
            raise ValueError("复合实例需 ≥1 个 proposer + 恰好 1 个 aggregator")
        proposer_results = self._parallel_propose(proposers, ctx)
        responses = [out for out, _ in proposer_results]
        agg = aggregators[0]
        prompt = build_aggregate_synthesize_prompt(ctx, responses)
        output, agg_latency = self._channel.call(agg.device_id, agg.model_id, prompt)
        total_latency = max((lat for _, lat in proposer_results), default=0.0) + agg_latency
        return (output, total_latency)

    def _parallel_propose(
        self, proposers: Sequence[DeviceAssignment], ctx: Context
    ) -> list[InferenceResult]:
        """并行调 k 个 proposer 设备，按 proposer 顺序返回 ``(输出, 延迟)`` 列表。"""
        with ThreadPoolExecutor(max_workers=len(proposers)) as pool:
            futures = [
                pool.submit(self._channel.call, a.device_id, a.model_id, ctx)
                for a in proposers
            ]
            return [f.result() for f in futures]
