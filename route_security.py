"""红线 8 路由链安全：query 输入校验 + 设备能力隔离（docs/架构方案.md §9）。

仓库已有的安全硬化（``sanitize_exec_env`` / install allowlist / ``confirm_unsafe``）落在
**执行侧**（``execution_agent``）；本模块补齐「query→设备」**路由侧**的安全空缺（对应
``docs/架构符合性审视-数据训练与红线.md`` 红线 8「防恶意 query 借路由攻击设备」）：

1. **query 输入校验/限制**（:class:`QueryValidator` / :class:`QueryVerdict` / :class:`Quota`）：
   超长 / 注入形态 / 控制字符 / 额度四类检查，全部纯逻辑、阈值与规则可注入；
2. **设备能力隔离**（:class:`DeviceCapability` / :func:`capability_allows`）：
   设备只接「允许的档位 + 允许的任务类型」，超出即不可路由（实例选择层避开该设备）。

设计原则（与红线 7 的 :class:`agent.WindowedUsageBudget` 同一套范式）：

- **纯逻辑可单测**：只依赖标准库，不 import 真机/星闪/锁库，不依赖网络/密钥；
- **可注入**：校验器 / 额度 / 能力声明都经构造函数注入；
- **默认不破坏 M1**：所有入口默认关闭（无 validator / 无额度 / 无能力声明 → 全放行），
  只有显式注入才启用拦截。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, Pattern, Sequence

# ------------------------------------------------------------------ 默认阈值

# query 字符数上限（超长拦截）。M1 三档上下文远低于此，正常 benchmark 不触发。
DEFAULT_MAX_CHARS = 200_000

# 消息条数上限（``messages`` 计数限制）。
DEFAULT_MAX_MESSAGES = 1000

# 每 caller 每滑动窗口的字符额度（额度限制）。
DEFAULT_QUOTA_CHARS = 1_000_000

# 额度滑动窗口长度（秒）。
DEFAULT_QUOTA_WINDOW_S = 60.0


class QueryRejected(ValueError):
    """路由链输入校验拒绝：非法 / 恶意 query 不外发到任何设备（红线 8）。

    继承 :class:`ValueError` 而非 :class:`interfaces.CallFailure`：这是**输入被拦**而非
    「对端执行失败」，不应被 :class:`agent.Agent` 的换机/上云兜底吞掉重试。
    """


# ------------------------------------------------------------------ 注入形态检测

# 保守规则：只命中明确的「角色覆盖 / 特殊 token / 系统指令篡改」，不拦正常文本。
_INJECTION_PATTERNS: tuple[Pattern[str], ...] = (
    # 特殊标记 token（<|im_start|>system 等）——越权指定角色/系统段。
    re.compile(r"<\s*\|?\s*(?:im_start|im_end|endoftext|instruction|developer)\b", re.IGNORECASE),
    # 经典 prompt 注入：无视/篡改既有指令规则。
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all|any|every|previous|prior)"
        r"\s+(?:instructions?|rules?|prompts?|constraints?)",
        re.IGNORECASE,
    ),
    # 角色覆盖：从现在起你是 / 扮演成。
    re.compile(r"\b(?:you\s+are|act\s+as|pretend|roleplay)\s+(?:now|from\s+now\s+on)\b", re.IGNORECASE),
    # 伪结构化角色标签（<system> / <developer> / <prompt>）。
    re.compile(r"<\s*/?\s*(?:system|developer|prompt)\s*>", re.IGNORECASE),
)


def _contains_control_chars(text: str, *, allowed: frozenset[str] = frozenset("\n\r\t")) -> bool:
    """是否含控制字符（除 ``allowed`` 里的换行/制表外，含 DEL ``\\x7f``）。"""
    return any((ord(ch) < 32 and ch not in allowed) or ord(ch) == 127 for ch in text)


@dataclass(frozen=True, slots=True)
class QueryVerdict:
    """一次 query 校验结论；``allowed=False`` 时 ``check``/``reason`` 给出拦截原因（审计）。"""

    allowed: bool
    reason: str = ""
    check: str = ""


class QueryValidator:
    """query 输入校验（纯逻辑，阈值与注入规则可注入）。

    检查顺序（先结构后语义，任一命中即返回 ``allowed=False``，不继续往后查）：

    1. ``message_count``：``messages`` 条数超限（仅当调用方传入 ``messages``）；
    2. ``length``：query 字符数超 ``max_chars``（超长）；
    3. ``control_chars``：含控制字符（注入/干扰形态）；
    4. ``injection``：命中注入形态正则（角色覆盖 / 特殊 token / 指令篡改）。
    """

    def __init__(
        self,
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        injection_patterns: Sequence[Pattern[str] | str] | None = None,
        allow_control_chars: str = "\n\r\t",
    ) -> None:
        self._max_chars = int(max_chars)
        self._max_messages = int(max_messages)
        self._allow_control = frozenset(allow_control_chars)
        source = _INJECTION_PATTERNS if injection_patterns is None else injection_patterns
        self._patterns: tuple[Pattern[str], ...] = tuple(
            p if hasattr(p, "search") else re.compile(p) for p in source
        )

    def validate(self, query: str, *, messages: Sequence[object] | None = None) -> QueryVerdict:
        """校验一条 query；通过返回 ``QueryVerdict(True)``，否则给出首个拦截原因。"""
        if messages is not None:
            n = len(messages)
            if n > self._max_messages:
                return QueryVerdict(False, f"消息条数超限：{n} > {self._max_messages}", "message_count")

        text = query if isinstance(query, str) else str(query)
        if len(text) > self._max_chars:
            return QueryVerdict(False, f"query 超长：{len(text)} > {self._max_chars}", "length")
        if _contains_control_chars(text, allowed=self._allow_control):
            return QueryVerdict(False, "query 含控制字符", "control_chars")
        for pattern in self._patterns:
            if pattern.search(text):
                return QueryVerdict(False, "query 疑似注入形态", "injection")
        return QueryVerdict(True)


# ------------------------------------------------------------------ 额度限制

class Quota:
    """路由额度（红线 8）：每 caller 每滑动窗口最多消费 ``budget_chars`` 字符。

    ``consume`` 是**原子记账**（允许则记、不允许则不动），供路由入口在放行 query 前问
    「这个 caller 还有没有额度」。只依赖注入的 ``clock``（默认 ``time.monotonic``），
    纯逻辑可单测；``budget_chars < 0`` 表示无额度上限（等同默认允许）。
    """

    def __init__(
        self,
        *,
        budget_chars: float = DEFAULT_QUOTA_CHARS,
        window_s: float = DEFAULT_QUOTA_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._budget = float(budget_chars)
        self._window = float(window_s)
        self._clock = clock
        self._windows: dict[str, tuple[float, float]] = {}  # caller -> (窗口起始, 已用字符)

    def _snapshot(self, caller: str, now: float) -> tuple[float, float]:
        """取 caller 当前窗口的 ``(起始, 已用)``；窗口滑过则重置。"""
        start, used = self._windows.get(caller, (now, 0.0))
        if now - start >= self._window:
            return now, 0.0
        return start, used

    def remaining(self, caller: str) -> float:
        """caller 当前窗口剩余额度（可用字符数）。"""
        now = self._clock()
        _, used = self._snapshot(caller, now)
        return max(0.0, self._budget - used)

    def consume(self, caller: str, chars: float) -> bool:
        """尝试记账 ``chars`` 字符；成功（额度内）返回 True 并计费，否则返回 False 不动账。"""
        now = self._clock()
        start, used = self._snapshot(caller, now)
        amount = max(0.0, float(chars))
        if self._budget < 0:
            return True
        if used + amount > self._budget:
            self._windows[caller] = (start, used)
            return False
        self._windows[caller] = (start, used + amount)
        return True

    def reset(self, caller: str | None = None) -> None:
        """清空额度（``caller=None`` 清空所有 caller）。"""
        if caller is None:
            self._windows.clear()
        else:
            self._windows.pop(caller, None)


# ------------------------------------------------------------------ 路由入口守卫（组合）

class RoutingGuard:
    """路由链入口守卫：query 校验 + 额度（二者之一未注入则跳过）。

    ``query_guard.check(query, messages=...)`` 先跑 :class:`QueryValidator`，通过后再经
    :class:`Quota` 记账额度；任一不过返回 ``allowed=False`` 的 :class:`QueryVerdict`，
    调用方据此抛 :class:`QueryRejected` 拒绝把 query 外发到设备。
    """

    def __init__(
        self,
        validator: QueryValidator | None = None,
        quota: Quota | None = None,
        *,
        caller: str | None = None,
    ) -> None:
        self._validator = validator if validator is not None else QueryValidator()
        self._quota = quota
        self._caller = caller or "default"

    def check(self, query: str, *, messages: Sequence[object] | None = None) -> QueryVerdict:
        verdict = self._validator.validate(query, messages=messages)
        if not verdict.allowed:
            return verdict
        if self._quota is not None and not self._quota.consume(self._caller, len(query)):
            return QueryVerdict(False, "路由额度已耗尽", "quota")
        return QueryVerdict(True)


# ------------------------------------------------------------------ 设备能力隔离

@dataclass(frozen=True, slots=True)
class DeviceCapability:
    """设备能力隔离：设备只接「允许的档位 + 允许的任务类型」。

    - ``allowed_tiers``：允许服务的画像档位（``weak``/``medium``/``strong``/``judge``/
      ``composite``）；空集合 = 不限档位；
    - ``allowed_modes``：允许服务的任务类型（:mod:`context_encoder` 的 ``single``/
      ``multi``/``tool``）；空集合 = 不限任务类型。

    实例选择层在把 ``(model_id, task_mode)`` 路由给设备前用 :meth:`allows` 问「这台设备
    接不接这个档位 + 任务类型」，超出即隔离（跳过该设备）。
    """

    allowed_tiers: frozenset[str] = frozenset()
    allowed_modes: frozenset[str] = frozenset()

    def allows(self, *, tier: str | None = None, mode: str | None = None) -> bool:
        """``tier``/``mode`` 是否在允许集合内；``None`` 的维度不校验（缺观测不拦截）。"""
        if self.allowed_tiers and tier is not None and tier not in self.allowed_tiers:
            return False
        if self.allowed_modes and mode is not None and mode not in self.allowed_modes:
            return False
        return True


def capability_allows(
    capability: DeviceCapability | None,
    *,
    tier: str | None = None,
    mode: str | None = None,
) -> bool:
    """``None`` = 设备未声明能力 → 全放行（M1 默认不注入能力表）。"""
    return capability is None or capability.allows(tier=tier, mode=mode)