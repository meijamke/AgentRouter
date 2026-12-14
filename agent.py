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
            ② 按设备折扣 d 降序排候选
            ③ 选 (模型id, 设备id) 返回；执行失败 → 回这层要下一个（换机）
        # 本地候选都不满足
        上云：直接 ModelExecutor 云侧问询（router 首选画像）

关键点：

- **只依赖三接口 + 画像数据模型**：本模块只 import :mod:`interfaces`（DeviceRegistry /
  ModelExecutor / RemoteChannel / DeviceState）与 :mod:`schema`（``ModelProfile``，纯数据
  模型，供复合画像读 proposers/aggregator），不 import 设备实现（device_env）或真机/星闪/
  锁库；registry / channel / executor / profiles 全部注入，单测注入 fake、其余逻辑真跑；
- **只验控制流**：可用性过滤 / 折扣 / 锁 / 换机 / 上云的分支全真测（fake 注入），
  不验「设备选择/跨设备」语义（M3 真机才验）；
- **锁 = 占用标记 + 租约超时**（纯逻辑，用 registry 的 busy 标记抽象）：``DeviceRegistry``
  只读，选择层在本地维护 ``device_id → 租约到期时刻``；超时自动释放；
- **复合实例（工单 M3.5-②）**：注入 ``profiles``（``model_id → ModelProfile``）后，
  ``select()`` 对复合画像（``kind == "composite"``）返回一组设备——proposer 各占一台 +
  aggregator 占一台，整组全部可用且空闲才命中；选中时对整组加锁，调用失败整组标记
  失败回退下一个复合实例。单模型路径行为不变。
- **折扣 d = 本端实测速度 ÷ 标准速度**：M1 设备是同一批云模型，d 由注入的默认值提供
  （默认 1.0），真机才实采；
- **超时即失败**：channel/executor 抛任意异常视为「调用失败」→ 换机；本地耗尽 → 上云。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from interfaces import (
    Context,
    DeviceRegistry,
    DeviceState,
    InferenceResult,
    ModelExecutor,
    RemoteChannel,
)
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
    """

    def __init__(
        self,
        registry: DeviceRegistry,
        *,
        discount: DiscountFn | None = None,
        profiles: Mapping[str, ModelProfile] | None = None,
        min_memory_gb: float = DEFAULT_MIN_MEMORY_GB,
        min_battery_pct: float = DEFAULT_MIN_BATTERY_PCT,
        max_temperature_c: float = DEFAULT_MAX_TEMPERATURE_C,
        max_load: float = DEFAULT_MAX_LOAD,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._discount = discount if discount is not None else _default_discount
        self._profiles: Mapping[str, ModelProfile] = (
            profiles if profiles is not None else {}
        )
        self._min_memory_gb = min_memory_gb
        self._min_battery_pct = min_battery_pct
        self._max_temperature_c = max_temperature_c
        self._max_load = max_load
        self._lease_seconds = lease_seconds
        self._clock = clock
        self._locks: dict[str, float] = {}  # device_id → 租约到期时刻（单调钟）
        self._failed: set[str] = set()  # 本回合执行失败的 device_id

    # ------------------------------------------------------------ 状态管理

    def reset(self) -> None:
        """清空锁与失败集合（每次新请求开始时调用）。"""
        self._locks.clear()
        self._failed.clear()

    def release(self, device_id: str) -> None:
        """执行成功 → 释放设备锁（不标记失败）。"""
        self._locks.pop(device_id, None)

    def mark_failed(self, device_id: str) -> None:
        """执行失败 → 释放锁并标记失败，本回合换机时排除该设备。"""
        self._locks.pop(device_id, None)
        self._failed.add(device_id)

    def release_instance(self, selection: Selection) -> None:
        """复合实例执行成功 → 释放整组设备锁（单模型选择同样适用）。"""
        for device_id in selection.device_ids:
            self._locks.pop(device_id, None)

    def mark_instance_failed(self, selection: Selection) -> None:
        """复合实例执行失败 → 释放整组锁并标记整组设备失败，回退下一个复合实例。"""
        for device_id in selection.device_ids:
            self._locks.pop(device_id, None)
            self._failed.add(device_id)

    # ------------------------------------------------------------ 选择

    def select(
        self, ranked_model_ids: Sequence[str], ctx: Context | None = None
    ) -> Selection:
        """按画像 id 排序选一个可用实例；本地候选都不满足 → 上云。

        单模型画像选一台设备；复合画像（``profiles`` 里 ``kind == "composite"``）
        选一组设备（proposer 各一台 + aggregator 一台），整组可用且空闲才命中。

        ``ctx`` 在 M1 不参与选择，保留给 M3 上下文相关选择（如按上下文大小估时延）。
        """
        now = self._clock()
        for model_id in ranked_model_ids:
            profile = self._profiles.get(model_id)
            if profile is not None and profile.is_composite:
                selection = self._select_composite(model_id, profile, now)
                if selection is not None:
                    return selection
                continue  # 本复合画像无成组可用设备 → 试下一个画像
            for device in self._available_candidates(model_id, now):
                self._locks[device.device_id] = now + self._lease_seconds
                return Selection(model_id=model_id, device_id=device.device_id)
        return Selection.cloud()

    def _available_candidates(self, model_id: str, now: float) -> list[DeviceState]:
        """部署了 ``model_id`` 且通过可用性过滤的候选，按折扣 d 降序排。"""
        deployed = [
            d for d in self._registry.query() if model_id in d.deployed_models
        ]
        candidates = [d for d in deployed if self._is_available(d, model_id, now)]
        # 折扣 d 降序；并列按 device_id 稳定排序（网络时延 tiebreak 归 M3）。
        candidates.sort(
            key=lambda d: (-self._discount(d.device_id, model_id), d.device_id)
        )
        return candidates

    def _select_composite(
        self, model_id: str, profile: ModelProfile, now: float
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
            role_candidates = self._available_candidates(role_model_id, now)
            if not role_candidates:
                return None
            candidates.append(role_candidates)

        assigned = self._assign_composite_devices(roles, candidates)
        if assigned is None:
            return None
        for _, _, device in assigned:
            self._locks[device.device_id] = now + self._lease_seconds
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

        候选已按「折扣降序 + device_id 升序」排好，回溯按角色顺序取字典序第一组；
        设备被前一个角色占用则跳过，保证「proposer 各占一个 + aggregator 占一个」
        的 k+1 台互不相同。选不齐 → None。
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

    def _is_available(self, device: DeviceState, model_id: str, now: float) -> bool:
        """可用性过滤：在线 + 内存足够 + 电量足够 + 温度不超 + 负载不高 +
        模型不 busy + 未被本层锁占用 + 本回合未被标记失败。"""
        return (
            device.online
            and device.memory_available_gb >= self._min_memory_gb
            and device.battery_pct >= self._min_battery_pct
            and device.temperature_c <= self._max_temperature_c
            and device.load <= self._max_load
            and not device.model_busy.get(model_id, False)
            and not self._is_locked(device.device_id, now)
            and device.device_id not in self._failed
        )

    def _is_locked(self, device_id: str, now: float) -> bool:
        """是否仍在本层锁的租约内（租约到期自动释放）。"""
        expiry = self._locks.get(device_id)
        return expiry is not None and expiry > now


# ------------------------------------------------------------------ agent


class Agent:
    """M1 agent：选实例 → 调 RemoteChannel；失败换机；本地耗尽 → 上云 ModelExecutor。

    只依赖注入的 :class:`InstanceSelector` / :class:`RemoteChannel` /
    :class:`ModelExecutor`（三接口的 mock 实现），不 import 真机/星闪/锁库。
    M1 真实接线示例（在入口层做，不在本模块）：::

        from device_env import StaticDeviceRegistry, CloudModelExecutor, CloudRemoteChannel
        selector = InstanceSelector(StaticDeviceRegistry())
        agent = Agent(selector, CloudRemoteChannel(), CloudModelExecutor())
    """

    def __init__(
        self,
        selector: InstanceSelector,
        channel: RemoteChannel,
        executor: ModelExecutor,
    ) -> None:
        self._selector = selector
        self._channel = channel
        self._executor = executor

    def run(self, ranked_model_ids: Sequence[str], ctx: Context) -> InferenceResult:
        """按画像 id 排序执行推理；执行失败换机，本地候选耗尽 → 上云问询。

        换机：``channel.call`` 抛任意异常（M1 模拟器里 ``ModelExecutionError`` 表示
        status != ok，或网络/鉴权异常）→ 标记失败 → 回选择层要下一个候选；
        本地候选耗尽（含全部失败）→ 上云，直接 ``ModelExecutor`` 用 router 首选画像。
        """
        if not ranked_model_ids:
            raise ValueError("ranked_model_ids 不能为空")

        self._selector.reset()
        selection = self._selector.select(ranked_model_ids, ctx)
        while not selection.is_cloud:
            model_id = selection.model_id
            device_id = selection.device_id
            assert model_id is not None and device_id is not None  # is_cloud=False 保证
            try:
                result = self._channel.call(device_id, model_id, ctx)
            except Exception:
                # 调用失败 → 换下一台候选。
                self._selector.mark_failed(device_id)
                selection = self._selector.select(ranked_model_ids, ctx)
                continue
            self._selector.release(device_id)
            return result

        # 本地候选都不满足 → 上云：用 router 首选画像云侧问询。
        return self._executor.execute(ranked_model_ids[0], ctx)
