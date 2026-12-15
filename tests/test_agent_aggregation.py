"""agent 聚合分支（工单 M3.5-③）单测：复合调用拆分 + Aggregate-and-Synthesize 提示词组装。

覆盖：MoA 原文提示词组装（编号/去偏原文/query 嵌入）；``Agent.run`` 命中复合实例时
并行调 k 个 proposer 出新回答 → aggregator 用提示词综合成 1 份返回；延迟 = max(proposer)
+ aggregator；任一调用失败整组标记失败回退下一个复合实例；成功后整组锁释放。

只验控制流（fake registry/channel/executor 注入，无网络无密钥）；不验设备选择语义。
"""

from __future__ import annotations

from agent import Agent, InstanceSelector, build_aggregate_synthesize_prompt
from device_env import ModelExecutionError
from interfaces import DeviceState, NetworkInfo
from schema import KIND_COMPOSITE, ModelProfile

MODEL_A = "model:a:v1"
MODEL_B = "model:b:v1"
MODEL_C = "model:c:v1"
COMPOSITE = "moa:a+b+c"
CTX = "assembled user query context"


# ------------------------------------------------------------------ fake 注入


def make_device(device_id: str, *model_ids: str, **overrides) -> DeviceState:
    """组装一台默认健康、部署了 ``model_ids`` 的设备，可覆盖任意字段。"""
    base: dict = {
        "device_id": device_id,
        "online": True,
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 40.0,
        "network": NetworkInfo("WiFi", 100.0, 0.8),
        "load": 0.3,
        "deployed_models": tuple(model_ids),
        "model_busy": {m: False for m in model_ids},
    }
    base.update(overrides)
    return DeviceState(**base)


def make_composite_profile(
    composite_id: str = COMPOSITE,
    proposers: tuple[str, ...] = (MODEL_A, MODEL_B),
    aggregator: str = MODEL_C,
) -> ModelProfile:
    """构造一个复合画像（虚拟画像，无单模型 API/endpoint）。"""
    return ModelProfile(
        id=composite_id,
        tier="composite",
        api_model="",
        endpoint="",
        input_tps=60.0,
        output_tps=60.0,
        param_b=0.0,
        kind=KIND_COMPOSITE,
        proposers=proposers,
        aggregator=aggregator,
    )


class FakeRegistry:
    """记录 query() 调用次数，回传一份新 list（不共享可变引用）。"""

    def __init__(self, *devices: DeviceState) -> None:
        self._devices = list(devices)
        self.query_count = 0

    def query(self) -> list[DeviceState]:
        self.query_count += 1
        return list(self._devices)


class FakeChannel:
    """记录 call 调用；可按 device_id 让调用失败；``results`` 给 device_id 预设输出。"""

    def __init__(self, results, fail_on=()) -> None:
        self._results = dict(results)
        self._fail_on = set(fail_on)
        self.calls: list[tuple[str, str, str]] = []

    def call(self, device_id: str, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((device_id, model_id, ctx))
        if device_id in self._fail_on:
            raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")
        return self._results[device_id]

    def proposer_calls(self) -> set[str]:
        """proposer 调用（ctx 为原始上下文；aggregator 的 ctx 是聚合提示词，排除）。"""
        return {d for d, _, ctx in self.calls if ctx == CTX}

    def aggregator_call(self) -> tuple[str, str, str] | None:
        """找到唯一一条 aggregator 调用（ctx 含 MoA 聚合提示词标记）。"""
        agg = [(d, m, ctx) for d, m, ctx in self.calls if "Responses from models:" in ctx]
        return agg[0] if len(agg) == 1 else None


class FakeExecutor:
    """记录 execute 调用，回传预设结果。"""

    def __init__(self, result: tuple[str, float] = ("cloud", 2.0)) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        return self.result


# ------------------------------------------------------------------ 聚合提示词组装


def test_build_prompt_embeds_query_and_numbers_responses_in_order():
    prompt = build_aggregate_synthesize_prompt("我的问题", ["回答一", "回答二", "回答三"])

    assert "我的问题" in prompt
    assert "1. 回答一" in prompt
    assert "2. 回答二" in prompt
    assert "3. 回答三" in prompt
    # 编号顺序稳定：1 在 2 在 3 之前。
    assert prompt.index("1. 回答一") < prompt.index("2. 回答二") < prompt.index("3. 回答三")


def test_build_prompt_reuses_moa_original_text():
    prompt = build_aggregate_synthesize_prompt("q", ["r1", "r2"])

    # MoA「Aggregate-and-Synthesize」原文关键句：评估多份 / 去偏 / 综合成高质量回复。
    assert "synthesize these responses into a single, high-quality response" in prompt
    assert "critically evaluate the information" in prompt
    assert "biased or incorrect" in prompt
    assert "well-structured, coherent" in prompt
    assert prompt.startswith(
        "You have been provided with a set of responses from various open-source models"
    )


def test_build_prompt_empty_responses_yields_none_numbered():
    prompt = build_aggregate_synthesize_prompt("q", [])

    assert "Responses from models:\n" in prompt  # 无编号条目。


# ------------------------------------------------------------------ 复合调用拆分


def test_composite_run_splits_parallel_proposers_then_aggregator():
    profile = make_composite_profile()
    registry = FakeRegistry(
        make_device("device-a", MODEL_A),
        make_device("device-b", MODEL_B),
        make_device("device-c", MODEL_C),
    )
    channel = FakeChannel(
        {
            "device-a": ("answer-A", 100.0),
            "device-b": ("answer-B", 50.0),
            "device-c": ("synthesized", 30.0),
        }
    )
    selector = InstanceSelector(registry, profiles={COMPOSITE: profile})
    agent = Agent(selector, channel, FakeExecutor())

    selection, (output, latency) = agent.run([COMPOSITE], CTX)

    # k 个 proposer 都被调（并行），返回 aggregator 综合结果。
    assert selection.is_composite is True
    assert output == "synthesized"
    assert channel.proposer_calls() == {"device-a", "device-b"}
    # aggregator 只调一次，拿到嵌入 k 份回答的 MoA 提示词。
    agg = channel.aggregator_call()
    assert agg is not None
    agg_device, agg_model, agg_ctx = agg
    assert agg_device == "device-c"
    assert agg_model == MODEL_C
    assert "1. answer-A" in agg_ctx
    assert "2. answer-B" in agg_ctx
    assert CTX in agg_ctx  # 原始 query 嵌入聚合提示词。
    # 延迟 = max(proposer 延迟) + aggregator 延迟（并行 proposer + 串行 aggregator）。
    assert latency == 130.0  # max(100, 50) + 30


def test_composite_run_failover_when_proposer_fails():
    profile = make_composite_profile()
    registry = FakeRegistry(
        make_device("a1", MODEL_A), make_device("a2", MODEL_A),
        make_device("b1", MODEL_B), make_device("b2", MODEL_B),
        make_device("c1", MODEL_C), make_device("c2", MODEL_C),
    )
    channel = FakeChannel(
        {
            "a1": ("answer-A1", 10.0),
            "a2": ("answer-A2", 100.0),
            "b1": ("answer-B1", 5.0),
            "b2": ("answer-B2", 50.0),
            "c1": ("synth-1", 1.0),
            "c2": ("synth-2", 20.0),
        },
        fail_on={"a1"},  # 第一组 proposer a1 失败 → 整组回退第二组。
    )
    selector = InstanceSelector(registry, profiles={COMPOSITE: profile})
    agent = Agent(selector, channel, FakeExecutor())

    _, (output, _) = agent.run([COMPOSITE], CTX)

    assert output == "synth-2"
    # 第一组 a1 被尝试过（失败）；两组的 proposer 都被调过。
    assert channel.proposer_calls() == {"a1", "b1", "a2", "b2"}
    agg = channel.aggregator_call()
    assert agg is not None and agg[0] == "c2"
    # 第二组聚合提示词嵌入的是第二组 proposer 的回答。
    assert "answer-A2" in agg[2] and "answer-B2" in agg[2]


def test_composite_run_failover_when_aggregator_fails():
    profile = make_composite_profile()
    registry = FakeRegistry(
        make_device("a1", MODEL_A), make_device("a2", MODEL_A),
        make_device("b1", MODEL_B), make_device("b2", MODEL_B),
        make_device("c1", MODEL_C), make_device("c2", MODEL_C),
    )
    channel = FakeChannel(
        {
            "a1": ("answer-A1", 1.0),
            "a2": ("answer-A2", 2.0),
            "b1": ("answer-B1", 3.0),
            "b2": ("answer-B2", 4.0),
            "c1": ("synth-1", 5.0),
            "c2": ("synth-2", 6.0),
        },
        fail_on={"c1"},  # 第一组 aggregator 失败 → 整组回退第二组。
    )
    selector = InstanceSelector(registry, profiles={COMPOSITE: profile})
    agent = Agent(selector, channel, FakeExecutor())

    _, (output, _) = agent.run([COMPOSITE], CTX)

    assert output == "synth-2"
    # 第一组 aggregator c1 被尝试过（失败）→ 整组回退 → 第二组 aggregator c2 成功。
    agg_devices = [d for d, _, ctx in channel.calls if "Responses from models:" in ctx]
    assert agg_devices == ["c1", "c2"]


def test_composite_run_releases_group_locks_on_success():
    profile = make_composite_profile()
    registry = FakeRegistry(
        make_device("device-a", MODEL_A),
        make_device("device-b", MODEL_B),
        make_device("device-c", MODEL_C),
    )
    channel = FakeChannel(
        {
            "device-a": ("answer-A", 1.0),
            "device-b": ("answer-B", 2.0),
            "device-c": ("synth", 3.0),
        }
    )
    selector = InstanceSelector(registry, profiles={COMPOSITE: profile})
    agent = Agent(selector, channel, FakeExecutor())

    agent.run([COMPOSITE], CTX)

    # 成功后整组锁释放：再选仍命中同一组。
    again = selector.select([COMPOSITE])
    assert again.is_composite is True
    assert {a.device_id for a in again.assignments} == {"device-a", "device-b", "device-c"}


def test_composite_run_aggregator_output_passthrough_as_text():
    # 聚合只针对纯文本回答：aggregator 返回的文本原样作为最终回答（不执行、不改造）。
    profile = make_composite_profile()
    registry = FakeRegistry(
        make_device("device-a", MODEL_A),
        make_device("device-b", MODEL_B),
        make_device("device-c", MODEL_C),
    )
    channel = FakeChannel(
        {
            "device-a": ("proposer text", 1.0),
            "device-b": ("proposer text", 2.0),
            "device-c": ("最终纯文本回答", 3.0),
        }
    )
    agent = Agent(InstanceSelector(registry, profiles={COMPOSITE: profile}), channel, FakeExecutor())

    _, (output, _) = agent.run([COMPOSITE], CTX)

    assert output == "最终纯文本回答"