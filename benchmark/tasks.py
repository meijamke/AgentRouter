"""自建 benchmark 的任务模型与生成器（工单①）。

设计要点（对应 docs/M1-详细设计.md §1）：

1. 2 模式 × 3 难度：
   - ``single``：1 个子问题，有独立 GT；
   - ``multi`` ：3 个子问题依赖链，每个子问题有独立 GT。
2. 题目自建（算术 + 推理），每道题拆子步骤，每个子步骤有独立 GT。
3. **GT 必须脚本可验**：每个 step 的答案都由本模块从 ``Task`` 内保存的
   参数程序化计算得出（``verify_ground_truth`` 会用同一套规则重算校验），
   不依赖任何人工标注。

题目类型（全部参数化、可程序出题 + 可程序判题）：

- ``add_sub``         两数加减（数字规模随难度增长）。
- ``multiply``        两数乘法。
- ``digit_sum``       数字和（推理/数论类）。
- ``trailing_zeros``  n! 末位零个数（∫_5 计数，避免大整数开销）。
- ``modular_pow``     a^b (mod m)（用 pow 内置快速幂，中等模数）。

multi 模式的依赖链：step 1 的数值结果作为 step 2 的输入之一，step 2 的结果
又进入 step 3，后一步的题干把前序步骤的 GT 数值显式写进题意，保证"依赖链"
语义成立，同时每个 step 仍是独立可判的算术/推理题。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

MODES = ("single", "multi")
DIFFICULTIES = ("easy", "medium", "hard")

# 每种 (mode, difficulty) 组合的任务数；6 × 17 = 102 道任务。
_TASKS_PER_CELL = 17

# 固定随机种子，保证任务集可复现、GT 可被脚本独立重算验证。
_DEFAULT_SEED = 20261117

_FACT_OPS = ("+", "-", "×")


@dataclass(frozen=True)
class Step:
    """一个子问题：题干、参数与程序化算出的 GT。"""

    index: int  # 0-based 子步骤序号
    kind: str  # 题目类型，见模块 docstring
    prompt: str  # 完整题干（含作答要求）
    cliff: str  # 难度指示：easy / medium / hard
    mode: str  # single / multi
    threshold: int  # 数字规模指示：参与运算的最大数量级（10^n）
    parameters: tuple = field(default=())  # 程序化参数，供重算 GT 使用
    answer: int = 0  # GT：由参数程序化计算，见 compute_step_answer()


@dataclass(frozen=True)
class Task:
    """一道任务 = 若干依赖子步骤。

    ``steps`` 长度：single 恒为 1；multi 恒为 3。
    ``steps[0]`` 的直接 GT 决定后续 step 的参数（multi 模式下）。
    """

    task_id: str
    mode: str
    cliff: str
    steps: tuple = field(default=())

    @property
    def num_steps(self) -> int:
        return len(self.steps)


def _digits(cliff: str) -> tuple[int, int]:
    """各难度档位使用的数字位数区间（用于控制算术规模）。"""
    return {
        "easy": (1, 2),
        "medium": (3, 4),
        "hard": (5, 7),
    }[cliff]


def _rand_int(rng: random.Random, lo: int, hi: int) -> int:
    return rng.randint(lo, hi)


def _factorial_trailing_zeros(n: int) -> int:
    """计算 n! 十进制表示末尾零的个数（只累加 5 的因子，无大整数开销）。"""
    count = 0
    divisor = 5
    while divisor <= n:
        count += n // divisor
        divisor *= 5
    return count


def _digit_sum(value: int) -> int:
    return sum(int(ch) for ch in str(abs(value)))


def compute_step_answer(kind: str, parameters: tuple) -> int:
    """由 ``kind`` 与 ``parameters`` 程序化计算 GT。

    「GT 必须脚本可验」的核心入口：任何持有 parameters 的人都能独立重算，
    与人工标注无关。
    """
    if kind == "add_sub":
        a, b, op = parameters
        return a + b if op == "+" else a - b
    if kind == "multiply":
        a, b = parameters
        return a * b
    if kind == "digit_sum":
        (value,) = parameters
        return _digit_sum(value)
    if kind == "trailing_zeros":
        (n,) = parameters
        return _factorial_trailing_zeros(n)
    if kind == "modular_pow":
        a, b, m = parameters
        return pow(a, b, m)
    raise ValueError(f"未知题目类型: {kind!r}")


def _prompt_for(kind: str, parameters: tuple, prev_steps: tuple) -> str:
    """生成题干，要求只输出最终整数，便于脚本可靠抽取与判分。"""
    suffix = "只输出最终的整数结果，不要任何解释。"
    if kind == "add_sub":
        a, b, op = parameters
        body = f"计算 {a} {op} {b}"
    elif kind == "multiply":
        a, b = parameters
        body = f"计算 {a} × {b}"
    elif kind == "digit_sum":
        (value,) = parameters
        body = f"{value} 的各位数字之和是多少"
    elif kind == "trailing_zeros":
        (n,) = parameters
        body = f"{n}! 的十进制表示末尾有多少个连续的 0"
    elif kind == "modular_pow":
        a, b, m = parameters
        body = f"计算 {a}^{b} 除以 {m} 的余数"
    else:
        raise ValueError(f"未知题目类型: {kind!r}")

    if prev_steps:
        chain = "；".join(f"第{i + 1}步结果为 {p.answer}" for i, p in enumerate(prev_steps))
        return f"第 {len(prev_steps) + 1} 步（已知 {chain}）：{body}。{suffix}"
    return f"{body}。{suffix}"


def _build_step(
    kind: str,
    parameters: tuple,
    cliff: str,
    mode: str,
    index: int,
    threshold: int,
    prev_steps: tuple = (),
) -> Step:
    answer = compute_step_answer(kind, parameters)
    return Step(
        index=index,
        kind=kind,
        prompt=_prompt_for(kind, parameters, prev_steps),
        cliff=cliff,
        mode=mode,
        threshold=threshold,
        parameters=parameters,
        answer=answer,
    )


def _gen_single(rng: random.Random, cliff: str) -> Task:
    lo_digits, hi_digits = _digits(cliff)
    n_digits = rng.randint(lo_digits, hi_digits)
    threshold = 10 ** n_digits

    # easy 以加减为主；medium 加乘法；hard 加推理（数字和/末位零/模幂）。
    pool = ["add_sub"] if cliff == "easy" else (
        ["add_sub", "multiply", "digit_sum", "trailing_zeros"] if cliff == "medium"
        else ["multiply", "digit_sum", "trailing_zeros", "modular_pow"]
    )
    kind = rng.choice(pool)

    if kind == "add_sub":
        lo = max(1, threshold // 10)
        a = _rand_int(rng, lo, max(lo, threshold - 1))
        op = rng.choice(_FACT_OPS)
        if op == "-":
            # 保证 b 与 a 同量级、结果为正：b = a - k，其中 k 在 [lo, a) 区间。
            k = _rand_int(rng, lo, max(lo, a - 1))
            b = a - k
        else:
            b = _rand_int(rng, lo, max(lo, threshold - 1))
        parameters = (a, b, op)
    elif kind == "multiply":
        a = _rand_int(rng, threshold // 10, threshold - 1)
        b = _rand_int(rng, 2, 99 if cliff == "medium" else 999)
        parameters = (a, b)
    elif kind == "digit_sum":
        value = _rand_int(rng, threshold // 10, threshold - 1)
        parameters = (value,)
    elif kind == "trailing_zeros":
        n = rng.randint(10 ** n_digits, 10 ** n_digits + 999)
        parameters = (n,)
    elif kind == "modular_pow":
        a = _rand_int(rng, 2, 50)
        b = rng.randint(20, 60)
        m = rng.choice([97, 101, 103, 107, 109, 113, 997])
        parameters = (a, b, m)
    else:  # pragma: no cover - 防御
        raise ValueError(kind)

    step = _build_step(kind, parameters, cliff, "single", 0, threshold)
    return Task(task_id="", mode="single", cliff=cliff, steps=(step,))


def _gen_multi(rng: random.Random, cliff: str) -> Task:
    """生成 3 步依赖链：step1 加/减 → step2 乘法 → step3 数字/模幂推理。

    后一步的题干显式携带前一步 GT 数值，因此链语义成立、每步仍可独立判分。
    """
    lo_digits, hi_digits = _digits(cliff)
    n_digits = rng.randint(lo_digits, hi_digits)
    threshold = 10 ** n_digits

    lo = max(1, threshold // 10)
    a0 = _rand_int(rng, lo, max(lo, threshold - 1))
    op0 = rng.choice(("+", "-"))
    if op0 == "-":
        k0 = _rand_int(rng, lo, max(lo, a0 - 1))
        b0 = a0 - k0
    else:
        b0 = _rand_int(rng, lo, max(lo, threshold - 1))
    step0_val = compute_step_answer("add_sub", (a0, b0, op0))

    mult = rng.randint(3, 9 if cliff == "easy" else 99)
    step1_val = compute_step_answer("multiply", (step0_val, mult))

    final_kind = "multiply" if cliff == "easy" else (
        "digit_sum" if cliff == "medium" else rng.choice(["digit_sum", "modular_pow"])
    )
    if final_kind == "digit_sum":
        step2_val = _digit_sum(step1_val)
        final_params = (step1_val,)
    elif final_kind == "modular_pow":
        m = rng.choice([97, 101, 103, 107, 109, 113, 997])
        exp = rng.randint(20, 60)
        step2_val = pow(step1_val % m, exp, m)
        final_params = (step1_val, exp, m)
    else:
        b2 = rng.randint(2, 9)
        step2_val = step1_val * b2
        final_params = (step1_val, b2)

    prev = ()
    steps = []
    s0 = _build_step("add_sub", (a0, b0, op0), cliff, "multi", 0, threshold, prev)
    steps.append(s0)
    prev = (s0,)
    s1 = _build_step(
        "multiply", (s0.answer, mult), cliff, "multi", 1, threshold, prev
    )
    steps.append(s1)
    prev = (s0, s1)
    s2 = _build_step(final_kind, final_params, cliff, "multi", 2, threshold, prev)
    steps.append(s2)
    # 防御性确认：链计算结果与生成器一致。
    assert steps[2].answer == step2_val
    return Task(task_id="", mode="multi", cliff=cliff, steps=tuple(steps))


def _fill_task_ids(tasks: list[Task]) -> list[Task]:
    """以 (mode, difficulty, 序号) 形式分配稳定 task_id。"""
    out = []
    counter: dict[tuple, int] = {}
    for t in tasks:
        key = (t.mode, t.cliff)
        idx = counter.get(key, 0)
        counter[key] = idx + 1
        out.append(
            Task(
                task_id=f"{t.mode}_{t.cliff}_{idx:02d}",
                mode=t.mode,
                cliff=t.cliff,
                steps=t.steps,
            )
        )
    return out


def load_tasks(seed: int = _DEFAULT_SEED) -> list[Task]:
    """确定性生成并返回完整 benchmark 任务集。

    生成器只依赖 seed，GT 全部由 ``compute_step_answer`` 从参数算出，
    因此同一 seed 必定复现同一份数据集。
    """
    rng = random.Random(seed)
    tasks: list[Task] = []
    for mode in MODES:
        for cliff in DIFFICULTIES:
            for _ in range(_TASKS_PER_CELL):
                tasks.append(_gen_single(rng, cliff) if mode == "single" else _gen_multi(rng, cliff))
    return _fill_task_ids(tasks)


def verify_ground_truth(task: Task) -> tuple[bool, str]:
    """校验一道任务每个 step 的 GT 都是程序化、可复算的。

    返回 ``(ok, detail)``：对每个 step 用其参数独立重算，与存储的
    ``answer`` 比对；任何不一致都判为校验失败（说明有人工标注混入）。
    """
    for step in task.steps:
        recomputed = compute_step_answer(step.kind, step.parameters)
        if recomputed != step.answer:
            return False, (
                f"{task.task_id} 第 {step.index} 步 GT 与参数重算不符："
                f"存储 {step.answer} != 重算 {recomputed}（kind={step.kind}, "
                f"parameters={step.parameters}）"
            )
    return True, "ok"