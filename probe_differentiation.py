"""试跑脚本：输出「2 模式 × 3 难度」分化统计（工单①）。

与 AGENTS.md 约定一致：
- 冒烟/探测脚本用 ``probe_`` 前缀，不纳入 pytest 单测；
- 密钥一律从环境变量读取（SILICONFLOW_API_KEY / ORIGINAL_API_KEY），
  绝不硬编码；本地 ``.env`` 已被 .gitignore 忽略。

用法：
    # 无密钥时：用确定性本地 mock 跑通统计口径
    python probe_differentiation.py

    # 真实 API 试跑（默认各模式 × 难度 4 道，控制调用量）
    python probe_differentiation.py --api --max-tasks 4

验收口径（docs/M1-详细设计.md §1）：
    分化任务 = 弱模型(Qwen3-8B)正确率 < 0.6 且 强模型(DeepSeek-V4-Pro)
    正确率 ≥ 0.9；分化任务占比 ≥ 30% 才达标。
"""

from __future__ import annotations

import argparse
import os
import sys

from benchmark.differentiation import (
    MockModel,
    differentiation_stats,
    evaluate_model,
)
from benchmark.tasks import DIFFICULTIES, MODES, load_tasks

# 模型档位常量，只读；真实 API 细节见 AGENTS.md（key 走环境变量）。
_WEAK_MODEL = "Qwen/Qwen3-8B"
_STRONG_MODEL = "DeepSeek-V4-Pro"
_WEAK_BASE_URL = "https://api.siliconflow.cn/v1"
_STRONG_BASE_URL = "http://113.46.219.251/v1"
_WEAK_KEY_ENV = "SILICONFLOW_API_KEY"
_STRONG_KEY_ENV = "ORIGINAL_API_KEY"


class RealApiModel:
    """用 openai SDK 调真实 API 作答（超时判失败，对应 AGENTS.md 超时即失败）。"""

    def __init__(self, base_url: str, model: str, key: str, timeout: float = 45.0):
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=key, timeout=timeout)
        self._model = model

    def answer(self, step) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": step.prompt}],
                temperature=0,
            )
            return resp.choices[0].message.content or ""
        except Exception:  # 超时/网络异常等，一律判失败
            return ""


def _sample_tasks(tasks, max_tasks: int | None):
    """按 (mode, difficulty) 等量抽样，控制真实 API 调用量。"""
    if max_tasks is None:
        return tasks
    buckets: dict[tuple, list] = {k: [] for k in [(m, d) for m in MODES for d in DIFFICULTIES]}
    for t in tasks:
        buckets[(t.mode, t.cliff)].append(t)
    sampled = []
    for key in [(m, d) for m in MODES for d in DIFFICULTIES]:
        sampled.extend(buckets[key][:max_tasks])
    return sampled


def _print_stats(stats: dict) -> None:
    print("=" * 66)
    print("分化统计：弱 < 0.6 且 强 ≥ 0.9 的任务占比")
    print("-" * 66)
    print(f"{'单元':<16}{'任务数':>8}{'分化数':>8}{'占比':>10}")
    for key in [(m, d) for m in MODES for d in DIFFICULTIES]:
        cell = stats["cells"][f"{key[0]}/{key[1]}"]
        print(
            f"{key[0]}/{key[1]:<10}{cell['total']:>8}{cell['diff']:>8}"
            f"{cell['ratio']:>10.1%}"
        )
    print("-" * 66)
    print(
        f"{'总体':<16}{stats['total_tasks']:>8}{stats['diff_tasks']:>8}"
        f"{stats['diff_ratio']:>10.1%}"
    )
    verdict = "达标（≥ 30%）" if stats["diff_ratio"] >= 0.30 else "未达标（< 30%）"
    print(f"结果：{verdict}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="自建 benchmark 分化试跑")
    parser.add_argument("--api", action="store_true", help="调真实 API（默认用本地 mock）")
    parser.add_argument(
        "--max-tasks", type=int, default=None,
        help="每个 (mode, difficulty) 单元最多跑多少道（仅 --api 有效）",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks()

    if args.api:
        weak_key = os.environ.get(_WEAK_KEY_ENV)
        strong_key = os.environ.get(_STRONG_KEY_ENV)
        if not weak_key or not strong_key:
            print(
                f"缺少环境变量 {_WEAK_KEY_ENV} / {_STRONG_KEY_ENV}，"
                "无法调真实 API。请设置后重试，或去掉 --api 用 mock 跑通口径。",
                file=sys.stderr,
            )
            return 2
        sampled = _sample_tasks(tasks, args.max_tasks)
        weak = RealApiModel(_WEAK_BASE_URL, _WEAK_MODEL, weak_key)
        strong = RealApiModel(_STRONG_BASE_URL, _STRONG_MODEL, strong_key)
        weak_results = evaluate_model(sampled, weak.answer)
        strong_results = evaluate_model(sampled, strong.answer)
        header = f"真实 API 试跑（weak={_WEAK_MODEL!r}, strong={_STRONG_MODEL!r}）"
        stats = differentiation_stats(sampled, weak_results, strong_results)
    else:
        weak_results = evaluate_model(tasks, MockModel("weak").answer)
        strong_results = evaluate_model(tasks, MockModel("strong").answer)
        header = "本地 mock 试跑（验证统计口径，不含模型语义）"
        stats = differentiation_stats(tasks, weak_results, strong_results)

    print(header)
    _print_stats(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())