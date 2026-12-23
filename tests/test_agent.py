"""⑥c 实例选择层 + agent 纯逻辑的单测（注入 fake registry/channel/executor，无网络无密钥）。

覆盖工单验收要求的全部分支：
排实例 / 查状态 / 可用性过滤（在线/内存/电量/温度/负载/部署/busy）/ 折扣排序 /
锁（占用 + 租约超时）/ 换机（failover）/ 上云询问。

只验控制流正确性，不验「设备选择/跨设备」语义（M1 设备退化为同一批云模型，真机语义归 M3）。
"""

from __future__ import annotations

import pytest

from agent import DEFAULT_DISCOUNT, Agent, InstanceSelector, Selection
from device_env import ModelExecutionError
from interfaces import CloudNotAllowedError, DeviceState, NetworkInfo

MODEL_WEAK = "model:qwen2.5-7b:v1"
MODEL_MEDIUM = "model:qwen2.5-32b:v1"
MODEL_STRONG = "model:deepseek-v4.1-flash:v1"


# ------------------------------------------------------------------ fake 注入


def make_device(device_id: str, model_id: str, **overrides) -> DeviceState:
    """组装一台默认健康、部署了 ``model_id`` 的设备，可覆盖任意字段。"""
    base: dict = {
        "device_id": device_id,
        "online": True,
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 40.0,
        "network": NetworkInfo("WiFi", 100.0, 0.8),
        "load": 0.3,
        "deployed_models": (model_id,),
        "model_busy": {model_id: False},
    }
    base.update(overrides)
    return DeviceState(**base)


class FakeRegistry:
    """记录 query() 调用次数，回传一份新 list（不共享可变引用）。"""

    def __init__(self, *devices: DeviceState) -> None:
        self._devices = list(devices)
        self.query_count = 0

    def query(self) -> list[DeviceState]:
        self.query_count += 1
        return list(self._devices)


class FakeChannel:
    """记录 call 调用；可按 device_id 让调用失败。"""

    def __init__(self, results=None, fail_on=None) -> None:
        self._results = results if results is not None else {}
        self._fail_on = fail_on if fail_on is not None else set()
        self.calls: list[tuple[str, str, str]] = []

    def call(self, device_id: str, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((device_id, model_id, ctx))
        if device_id in self._fail_on:
            raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")
        return self._results.get(device_id, ("ok", 1.0))


class FakeExecutor:
    """记录 execute 调用，回传预设结果。"""

    def __init__(self, result: tuple[str, float] = ("cloud", 2.0)) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        return self.result


class FakeClock:
    """可控单调钟，测试租约超时用。"""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


CTX = "assembled context"


# ------------------------------------------------------------------ 排实例 + 查状态


def test_select_picks_first_ranked_model_device():
    registry = FakeRegistry(
        make_device("device-weak", MODEL_WEAK),
        make_device("device-medium", MODEL_MEDIUM),
        make_device("device-strong", MODEL_STRONG),
    )
    selector = InstanceSelector(registry)

    selection = selector.select([MODEL_WEAK, MODEL_MEDIUM, MODEL_STRONG])

    assert selection == Selection(MODEL_WEAK, "device-weak")
    assert selection.is_cloud is False
    assert registry.query_count >= 1  # 查状态：走了 DeviceRegistry.query()


def test_select_skips_model_without_deployed_device():
    # weak 无任何设备部署 → 跳到 medium。
    registry = FakeRegistry(make_device("device-medium", MODEL_MEDIUM))
    selector = InstanceSelector(registry)

    selection = selector.select([MODEL_WEAK, MODEL_MEDIUM])

    assert selection == Selection(MODEL_MEDIUM, "device-medium")


def test_select_empty_ranked_returns_cloud():
    selector = InstanceSelector(FakeRegistry(make_device("device-weak", MODEL_WEAK)))
    assert selector.select([]) == Selection.cloud()


# ------------------------------------------------------------------ 可用性过滤


@pytest.mark.parametrize(
    "overrides",
    [
        {"online": False},
        {"memory_available_gb": 3.9},  # 低于 4.0 下限
        {"battery_pct": 19.9},  # 低于 20 下限
        {"temperature_c": 80.1},  # 高于 80 上限
        {"load": 0.91},  # 高于 0.9 上限
        {"model_busy": {MODEL_WEAK: True}},  # 模型被占用
    ],
)
def test_availability_filter_excludes_unavailable(overrides):
    device = make_device("device-weak", MODEL_WEAK, **overrides)
    selector = InstanceSelector(FakeRegistry(device))

    # 唯一候选被过滤 → 上云。
    assert selector.select([MODEL_WEAK]) == Selection.cloud()


def test_availability_filter_excludes_device_not_deploying_model():
    # device-medium 只部署 medium，不部署 weak → 对 weak 不可路由。
    selector = InstanceSelector(FakeRegistry(make_device("device-medium", MODEL_MEDIUM)))
    assert selector.select([MODEL_WEAK]) == Selection.cloud()


def test_availability_filter_accepts_healthy_device():
    selector = InstanceSelector(FakeRegistry(make_device("device-weak", MODEL_WEAK)))
    assert selector.select([MODEL_WEAK]) == Selection(MODEL_WEAK, "device-weak")


# ------------------------------------------------------------------ 折扣排序


def test_discount_sort_descending():
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    discounts = {"device-a": 0.5, "device-b": 2.0}
    selector = InstanceSelector(registry, discount=lambda d, m: discounts[d])

    selection = selector.select([MODEL_WEAK])

    assert selection.device_id == "device-b"  # 折扣高者优先


def test_discount_default_and_tiebreak_by_device_id():
    registry = FakeRegistry(
        make_device("device-b", MODEL_WEAK),
        make_device("device-a", MODEL_WEAK),
    )
    selector = InstanceSelector(registry)  # 默认折扣 1.0，并列按 device_id 升序

    selection = selector.select([MODEL_WEAK])

    assert selection.device_id == "device-a"


# ------------------------------------------------------------------ 折扣 + 网络时延排序（D1）


def test_latency_injection_changes_order_vs_default():
    # 无时延 → 默认 0.0，折扣并列按 device_id 升序 → device-a；
    # 有时延 → device-b RTT 更小，越过后置顺序 → device-b。
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )

    assert InstanceSelector(registry).select([MODEL_WEAK]).device_id == "device-a"

    selector = InstanceSelector(
        registry, latency=lambda d, m: {"device-a": 50.0, "device-b": 10.0}[d]
    )
    assert selector.select([MODEL_WEAK]).device_id == "device-b"


def test_latency_tiebreak_within_equal_discount():
    # 折扣并列（默认 1.0）→ 网络时延小者优先（第二排序维）。
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(
        registry, latency=lambda d, m: {"device-a": 120.0, "device-b": 8.0}[d]
    )

    assert selector.select([MODEL_WEAK]).device_id == "device-b"


def test_discount_primary_over_latency():
    # 折扣是第一排序维：折扣高者优先，即使其网络时延更大。
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(
        registry,
        discount=lambda d, m: {"device-a": 2.0, "device-b": 1.0}[d],
        latency=lambda d, m: {"device-a": 500.0, "device-b": 1.0}[d],
    )

    assert selector.select([MODEL_WEAK]).device_id == "device-a"


# ------------------------------------------------------------------ 锁


def test_lock_marks_busy_so_second_select_skips():
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(registry)

    first = selector.select([MODEL_WEAK])
    second = selector.select([MODEL_WEAK])

    assert first.device_id == "device-a"
    assert second.device_id == "device-b"  # a 已被锁，跳过


def test_lock_lease_timeout_releases():
    clock = FakeClock()
    selector = InstanceSelector(
        FakeRegistry(make_device("device-a", MODEL_WEAK)),
        lease_seconds=300.0,
        clock=clock,
    )

    assert selector.select([MODEL_WEAK]).device_id == "device-a"
    assert selector.select([MODEL_WEAK]).is_cloud  # 仍在租约内

    clock.t += 301.0  # 租约超时
    assert selector.select([MODEL_WEAK]).device_id == "device-a"


def test_release_unlocks_without_marking_failed():
    selector = InstanceSelector(FakeRegistry(make_device("device-a", MODEL_WEAK)))
    selector.select([MODEL_WEAK])  # 锁住
    selector.release_instance(Selection(MODEL_WEAK, "device-a"))

    assert selector.select([MODEL_WEAK]).device_id == "device-a"


def test_mark_failed_excludes_device_this_round():
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(registry)
    selector.select([MODEL_WEAK])  # 锁住 device-a
    selector.mark_instance_failed(Selection(MODEL_WEAK, "device-a"))

    assert selector.select([MODEL_WEAK]).device_id == "device-b"


def test_reset_clears_failed_and_locks():
    selector = InstanceSelector(FakeRegistry(make_device("device-a", MODEL_WEAK)))
    selector.select([MODEL_WEAK])
    selector.mark_instance_failed(Selection(MODEL_WEAK, "device-a"))
    assert selector.select([MODEL_WEAK]).is_cloud  # 失败后被排除

    selector.reset()
    assert selector.select([MODEL_WEAK]).device_id == "device-a"


# ------------------------------------------------------------------ 换机（failover）


def test_agent_failover_to_next_model_device():
    registry = FakeRegistry(
        make_device("device-weak", MODEL_WEAK),
        make_device("device-medium", MODEL_MEDIUM),
    )
    channel = FakeChannel(
        results={"device-medium": ("medium-out", 5.0)},
        fail_on={"device-weak"},
    )
    selector = InstanceSelector(registry)
    agent = Agent(selector, channel, FakeExecutor())

    selection, (output, latency) = agent.run([MODEL_WEAK, MODEL_MEDIUM], CTX)

    # 换机后返回的实际选择 = 第二候选（medium），而非首次命中的 weak。
    assert selection == Selection(MODEL_MEDIUM, "device-medium")
    assert (output, latency) == ("medium-out", 5.0)
    assert channel.calls == [
        ("device-weak", MODEL_WEAK, CTX),
        ("device-medium", MODEL_MEDIUM, CTX),
    ]


def test_agent_failover_within_same_model_to_second_device():
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    channel = FakeChannel(
        results={"device-b": ("weak-out", 7.0)},
        fail_on={"device-a"},
    )
    selector = InstanceSelector(registry)
    agent = Agent(selector, channel, FakeExecutor())

    selection, (output, _) = agent.run([MODEL_WEAK], CTX)

    assert selection == Selection(MODEL_WEAK, "device-b")
    assert output == "weak-out"
    assert [d for d, _, _ in channel.calls] == ["device-a", "device-b"]


def test_agent_failover_on_connection_error():
    class _Boom:
        def call(self, device_id, model_id, ctx):
            raise ConnectionError("network down")

    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    executor = FakeExecutor(result=("cloud-out", 3.0))
    agent = Agent(InstanceSelector(registry), _Boom(), executor)

    selection, (output, _) = agent.run([MODEL_WEAK], CTX)

    # 唯一本地候选失败（已知链接错误）→ 上云；返回的实际选择 = cloud。
    assert selection.is_cloud is True
    assert selection.model_id is None and selection.device_id is None
    assert output == "cloud-out"
    assert executor.calls == [(MODEL_WEAK, CTX)]


def test_agent_does_not_swallow_programming_errors():
    # 编程缺陷（ValueError/TypeError 等）不是调用失败，应原样上抛（m1），
    # 而不是被 except 吞掉当「换机兜底」掩盖 bug。
    class _Boom:
        def call(self, device_id, model_id, ctx):
            raise ValueError("bug in channel impl")

    agent = Agent(
        InstanceSelector(FakeRegistry(make_device("device-a", MODEL_WEAK))),
        _Boom(),
        FakeExecutor(),
    )

    with pytest.raises(ValueError, match="bug in channel impl"):
        agent.run([MODEL_WEAK], CTX)


# ------------------------------------------------------------------ 上云询问


def test_agent_cloud_fallback_when_no_local_candidates():
    executor = FakeExecutor(result=("cloud-out", 3.0))
    agent = Agent(InstanceSelector(FakeRegistry()), FakeChannel(), executor)

    selection, (output, latency) = agent.run([MODEL_WEAK], CTX)

    assert selection.is_cloud is True
    assert (output, latency) == ("cloud-out", 3.0)
    assert executor.calls == [(MODEL_WEAK, CTX)]  # 直接云侧问询


def test_agent_cloud_uses_router_first_choice():
    executor = FakeExecutor(result=("cloud-out", 3.0))
    agent = Agent(InstanceSelector(FakeRegistry()), FakeChannel(), executor)

    agent.run([MODEL_STRONG, MODEL_WEAK], CTX)

    # 上云用 router 首选画像（ranked 第一位）。
    assert executor.calls == [(MODEL_STRONG, CTX)]


# ------------------------------------------------------------------ 上云决策点（D2）


def test_agent_cloud_policy_allowed_explicitly_executes_cloud():
    executor = FakeExecutor(result=("cloud-out", 3.0))
    agent = Agent(
        InstanceSelector(FakeRegistry()),
        FakeChannel(),
        executor,
        cloud_policy=lambda: True,
    )

    selection, (output, _) = agent.run([MODEL_WEAK], CTX)

    assert selection.is_cloud is True
    assert output == "cloud-out"
    assert executor.calls == [(MODEL_WEAK, CTX)]


def test_agent_cloud_policy_denied_raises_without_executing():
    executor = FakeExecutor(result=("cloud-out", 3.0))
    agent = Agent(
        InstanceSelector(FakeRegistry()),
        FakeChannel(),
        executor,
        cloud_policy=lambda: False,
    )

    with pytest.raises(CloudNotAllowedError):
        agent.run([MODEL_WEAK], CTX)

    assert executor.calls == []  # 未获准 → 不静默上云


def test_agent_cloud_policy_not_consulted_when_local_succeeds():
    registry = FakeRegistry(make_device("device-weak", MODEL_WEAK))
    channel = FakeChannel(results={"device-weak": ("out", 1.0)})
    consulted: list[bool] = []
    agent = Agent(
        InstanceSelector(registry),
        channel,
        FakeExecutor(),
        cloud_policy=lambda: consulted.append(True) or False,
    )

    selection, (output, _) = agent.run([MODEL_WEAK], CTX)

    assert selection == Selection(MODEL_WEAK, "device-weak")
    assert output == "out"
    assert consulted == []  # 本地命中，未询问上云


def test_agent_releases_lock_on_success():
    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(registry)
    channel = FakeChannel(results={"device-a": ("out", 1.0)})
    agent = Agent(selector, channel, FakeExecutor())

    agent.run([MODEL_WEAK], CTX)

    # 成功后锁已释放：再选仍命中同一台。
    assert selector.select([MODEL_WEAK]).device_id == "device-a"


def test_agent_raises_on_empty_ranked():
    agent = Agent(InstanceSelector(FakeRegistry()), FakeChannel(), FakeExecutor())
    with pytest.raises(ValueError):
        agent.run([], CTX)


def test_agent_passes_ctx_through_to_channel_and_executor():
    registry = FakeRegistry(make_device("device-weak", MODEL_WEAK))
    channel = FakeChannel(results={"device-weak": ("out", 1.0)})
    executor = FakeExecutor()
    agent = Agent(InstanceSelector(registry), channel, executor)

    agent.run([MODEL_WEAK], CTX)

    assert channel.calls == [("device-weak", MODEL_WEAK, CTX)]
    assert executor.calls == []  # 本地命中，未上云
