"""红线 7 资源公平单测：设备占用配额（按设备/时间窗用量预算）+ 占用他机需用户同意。

覆盖工单验收：
- 注入 ``usage_budget`` / ``consent`` 后，预算耗尽或未征得同意的设备在可用性过滤阶段
  即被排除（单模型路径；复合路径复用同一 ``_available_candidates`` 分支）；
- ``WindowedUsageBudget`` 按设备/时间窗累计占用、超预算拒绝、窗口滑出后恢复；
- 默认（不注入配额/同意）行为等同现状：允许一切、无配额时不破坏 M1 选择。

只验控制流 + 纯逻辑，注入 fake registry/预算/同意，无网络无密钥。
"""

from __future__ import annotations

from agent import InstanceSelector, Selection, WindowedUsageBudget
from interfaces import DeviceState, NetworkInfo

MODEL_WEAK = "model:qwen2.5-7b:v1"
MODEL_MEDIUM = "model:qwen2.5-32b:v1"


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
    """回传一份新 list（不共享可变引用）。"""

    def __init__(self, *devices: DeviceState) -> None:
        self._devices = list(devices)

    def query(self) -> list[DeviceState]:
        return list(self._devices)


class FakeClock:
    """可控单调钟，测预算时间窗滑动用。"""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ------------------------------------------------------------------ 默认行为不破坏


def test_default_no_quota_no_consent_behaves_as_current():
    # 不注入任何配额/同意 → 默认允许，选第一台设备（等同现状）。
    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(registry)

    assert selector.select([MODEL_WEAK]) == Selection(MODEL_WEAK, "device-a")


# ------------------------------------------------------------------ 占用配额（用量预算）


def test_usage_budget_blocks_over_budget_device():
    # device-a 预算耗尽（返回 False）→ 跳过，落到 device-b。
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(
        registry,
        usage_budget=lambda d, m, now, dur: d != "device-a",
    )

    assert selector.select([MODEL_WEAK]).device_id == "device-b"


def test_usage_budget_blocks_only_candidate_to_cloud():
    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(
        registry,
        usage_budget=lambda d, m, now, dur: False,  # 全部超预算
    )

    assert selector.select([MODEL_WEAK]) == Selection.cloud()


def test_usage_budget_receives_model_and_prospective_lease():
    seen: list[tuple[str, str, float, float]] = []

    def budget(device_id, model_id, now, duration):
        seen.append((device_id, model_id, now, duration))
        return True

    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(
        registry, usage_budget=budget, lease_seconds=42.0, clock=FakeClock(123.0)
    )

    selector.select([MODEL_WEAK])

    # 拟占用时长 = 选择层租约时长；now 来自注入时钟。
    assert seen == [("device-a", MODEL_WEAK, 123.0, 42.0)]


def test_windowed_usage_budget_enforces_per_device_window():
    budget = WindowedUsageBudget(budget_seconds=300.0, window_seconds=1000.0)
    budget.consume("a", 0.0, 250.0)

    # 拟再占 100s 会超预算（250 + 100 > 300）。
    assert budget("a", "m", 100.0, 100.0) is False
    # 拟再占 50s 恰好 ≤ 预算。
    assert budget("a", "m", 100.0, 50.0) is True
    # 其它设备预算独立。
    assert budget("b", "m", 100.0, 300.0) is True

    # 时间窗滑出旧占用后恢复预算（now=1100，floor=100，旧占用开始时刻 0 被丢弃）。
    budget.consume("a", 100.0, 50.0)
    assert budget("a", "m", 1100.0, 100.0) is True


def test_windowed_usage_budget_negative_budget_means_unlimited():
    budget = WindowedUsageBudget(budget_seconds=-1.0, window_seconds=1.0)
    assert budget("a", "m", 0.0, 9999.0) is True


def test_selector_consumes_budget_on_lease_and_recovers_after_window():
    # 租约 10s、预算 10s、窗口 100s：预算与锁相互独立地限制占用。
    clock = FakeClock(0.0)
    budget = WindowedUsageBudget(budget_seconds=10.0, window_seconds=100.0)
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_WEAK),
            make_device("device-b", MODEL_WEAK),
        ),
        lease_seconds=10.0,
        usage_budget=budget,
        clock=clock,
    )

    first = selector.select([MODEL_WEAK])  # 占用 a：consume(a, 0, 10)
    assert first.device_id == "device-a"

    clock.t = 50.0  # a 锁已释放（50 > 10），但预算窗口内仍计入占用 → 落到 b
    second = selector.select([MODEL_WEAK])
    assert second.device_id == "device-b"

    clock.t = 101.0  # 窗口滑出 a 的旧占用（floor=1），b 锁也早已释放 → 恢复选 a
    third = selector.select([MODEL_WEAK])
    assert third.device_id == "device-a"


# ------------------------------------------------------------------ 占用他机需用户同意


def test_consent_blocks_device_without_consent():
    registry = FakeRegistry(
        make_device("device-a", MODEL_WEAK),
        make_device("device-b", MODEL_WEAK),
    )
    selector = InstanceSelector(
        registry,
        consent=lambda d, m: d != "device-a",  # 未征得 device-a 用户同意
    )

    assert selector.select([MODEL_WEAK]).device_id == "device-b"


def test_consent_blocks_only_candidate_to_cloud():
    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(registry, consent=lambda d, m: False)

    assert selector.select([MODEL_WEAK]) == Selection.cloud()


def test_consent_receives_device_and_model():
    seen: list[tuple[str, str]] = []

    def consent(device_id, model_id):
        seen.append((device_id, model_id))
        return True

    registry = FakeRegistry(make_device("device-a", MODEL_WEAK))
    selector = InstanceSelector(registry, consent=consent)

    selector.select([MODEL_WEAK])

    assert seen == [("device-a", MODEL_WEAK)]
