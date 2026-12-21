"""M3-⑧c：PinchBench 执行数据 materialize —— skill GT（grade_score + grading_type）loader。

把 TwinRouterBench ``question_bank.jsonl`` 里的 pinchbench 记录（只有 ``instance_id`` /
``messages`` / ``target_tier`` 等 router-visible 字段）补上 :func:`execution_agent._judge_pinchbench`
判分所需的 materialized 字段：

- ``grading_type``：来自官方 PinchBench skill checkout 的任务文件 YAML 前导块
  （``automated`` / ``llm_judge`` / ``hybrid``，与官方 ``lib_tasks.load_task`` 的
  ``grading_type`` 口径一致，属 skill 任务定义里的**静态**字段）；
- ``grade_score``：官方 grader 对参考执行打出的 0~1 分（``lib_grading.grade_task`` 的
  ``grade.score``），是**运行时产物**，不在任务文件里，故从 env 可注入的参考评分文件读。

**诚实口径（红线）**：

- skill checkout 未提供/任务文件缺失/评分文件缺失 → 抛对应异常，**绝不降级成猜测**；
- ``grade_score`` 需要真实 OpenClaw 执行 + judge 打分才能得到，离线无法复现；本模块只
  读「参考执行的官方评分」这一侧事实，不伪造 1.0 或阈值充数。

**与 M3-⑧a 编排的契约**：

本模块只负责「源 → 统一 record dict」：:meth:`PinchbenchMaterializer.fields_for` 返回
``{"grade_score": float, "grading_type": str}``，:func:`load_pinchbench_fields` 把它接成
M3-⑧a ``materialize_exec.LOADERS`` 的 loader 签名（``(instance_ids, opts) -> {iid: 字段 dict}``，
由 ⑧a 的 ``materialize_benchmark`` 合并进统一 JSONL、断点续跑、限流）。为便于 ⑧c 独立验收，
本模块附带 ``python -m materialize_pinchbench`` 的独立批量入口（只 materialize pinchbench）。

数据源/路径环境变量可注入（不硬编码本机路径 / HF 路径）：

- ``AGENTROUTER_PINCHBENCH_SKILL_DIR``：PinchBench skill 目录（含 ``tasks/<instance_id>.md``）;
- ``AGENTROUTER_PINCHBENCH_GRADE_SCORES``：参考评分 JSON 文件（``{task_id: grade_score}``）;
- ``AGENTROUTER_MATERIALIZE_DIR``：独立批量入口的默认输出目录。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from common import default_cache_path

# ---------------------------------------------------------------- 环境变量与默认路径

SKILL_DIR_ENV = "AGENTROUTER_PINCHBENCH_SKILL_DIR"
GRADE_SCORES_ENV = "AGENTROUTER_PINCHBENCH_GRADE_SCORES"
OUT_DIR_ENV = "AGENTROUTER_MATERIALIZE_DIR"

# 官方 grader 阈值口径（与 execution_agent.PINCHBENCH_THRESHOLDS 一致，本模块只做数据不判分）。
VALID_GRADING_TYPES: frozenset[str] = frozenset({"automated", "llm_judge", "hybrid"})


def default_skill_dir() -> Path:
    """PinchBench skill 目录默认路径（仓库外缓存，可被 env 覆盖）。"""
    return default_cache_path(SKILL_DIR_ENV, "pinchbench-skill")


def default_grade_scores_path() -> Path:
    """参考评分 JSON 文件的默认路径（仓库外缓存，可被 env 覆盖）。"""
    return default_cache_path(GRADE_SCORES_ENV, "pinchbench-grade-scores.json")


def default_output_path() -> Path:
    """pinchbench materialize JSONL 缺省路径（``AGENTROUTER_MATERIALIZE_DIR`` 或仓库外缓存）。"""
    base = os.environ.get(OUT_DIR_ENV)
    if base:
        return Path(base).expanduser() / "pinchbench.jsonl"
    return Path.home() / ".cache" / "agentrouter" / "materialized" / "pinchbench.jsonl"


# ---------------------------------------------------------------- 异常（诚实区分缺数据/缺源）

class MaterializeError(Exception):
    """materialize 失败基类（缺依赖 / 缺数据）。"""


class PinchbenchDependencyMissing(MaterializeError):
    """skill checkout 目录缺 tasks/，无法 materialize。"""


class PinchbenchTaskMissing(MaterializeError):
    """instance_id 在 skill checkout 里找不到任务文件。"""


class PinchbenchGradingTypeMissing(MaterializeError):
    """任务文件前导块缺 grading_type（或不是 automated/llm_judge/hybrid）。"""


class PinchbenchGradeScoreMissing(MaterializeError):
    """参考评分缺失（评分文件缺，或该任务的 grade_score 不在其中）。"""


# ---------------------------------------------------------------- 前导块解析（零依赖，不 import yaml）

def _unquote(value: str) -> str:
    """去掉标量值首尾成对的引号，并剥掉 YAML 行内注释（``# ...`` 前需有空白）。"""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    value = re.sub(r"\s+#.*$", "", value).rstrip()
    return value


def parse_frontmatter(text: str) -> dict[str, str]:
    """解析 markdown 任务文件顶部的 YAML 前导块，只取顶层标量键（跳过嵌套 YAML）。

    任务文件形如::

        ---
        id: task_weather
        name: Weather Script Creation
        category: coding
        grading_type: automated
        timeout_seconds: 180
        workspace_files: []
        ---
        ## Prompt ...

    本函数只需要 ``id`` / ``grading_type`` 这类顶层标量，不依赖 PyYAML；YAML 集合值
    （``[]`` / ``{}``）、行内注释（`` # ...``）与嵌套（缩进）键都会跳过，防误收。
    """
    fm: dict[str, str] = {}
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return fm
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if not stripped or line[:1].isspace():
            continue  # 空行/嵌套 YAML（缩进）不是顶层标量键
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if match:
            key, raw = match.group(1), match.group(2).strip()
            # 只收非空、非 YAML 集合（[]/{}）的标量值；集合/多行值不是本 loader 需要的字段。
            if raw and raw[0] not in "[{":
                fm[key] = _unquote(raw)
    return fm


# ---------------------------------------------------------------- materializer

def load_grade_scores(path: Path | str | None = None) -> dict[str, float]:
    """读参考评分 JSON 文件（``{task_id: grade_score}``）→ ``{task_id: float}``。

    文件不存在 / 不是对象时抛 :class:`PinchbenchGradeScoreMissing`（不伪造 1.0）。
    """
    target = Path(path) if path else default_grade_scores_path()
    if not target.is_file():
        raise PinchbenchGradeScoreMissing(
            f"缺参考评分文件：{target}（skill grade_score 需真实 OpenClaw 执行 + judge 打分，"
            f"请先按官方运行结果落成 {target}，或用 {GRADE_SCORES_ENV} 指向其它路径）"
        )
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PinchbenchGradeScoreMissing(f"参考评分文件不是合法 JSON：{target}") from exc
    if not isinstance(data, dict):
        raise PinchbenchGradeScoreMissing(
            f"参考评分文件需为 JSON 对象 {{task_id: grade_score}}：{target}"
        )
    return {str(k): float(v) for k, v in data.items()}


class PinchbenchMaterializer:
    """PinchBench skill GT materializer：question_bank pinchbench 记录 → 合并字段的 record dict。

    ``skill_dir`` / ``grade_scores`` / ``load_task`` 可注入（单测用 fake），缺省分别从
    env / 默认缓存路径解析；``load_task`` 返回任务文件全文，缺省读 ``tasks/<instance_id>.md``。
    """

    def __init__(
        self,
        skill_dir: Path | str | None = None,
        grade_scores: Mapping[str, float] | Path | str | None = None,
        load_task: Any = None,
    ) -> None:
        self._skill_dir = skill_dir
        self._grade_scores = grade_scores
        self._load_task = load_task
        self._task_text_cache: dict[str, str] = {}
        self._grade_scores_resolved: dict[str, float] | None = None

    # ---- 源解析

    def _skill_root(self) -> Path:
        root = Path(self._skill_dir) if self._skill_dir else default_skill_dir()
        if not (root / "tasks").is_dir():
            raise PinchbenchDependencyMissing(
                f"缺 PinchBench skill 目录：{root / 'tasks'}（用 {SKILL_DIR_ENV} 指向 "
                "pinchbench/skill checkout，或传入 skill_dir）"
            )
        return root

    def _task_text(self, instance_id: str) -> str:
        if instance_id not in self._task_text_cache:
            if self._load_task is not None:
                text = str(self._load_task(instance_id))
            else:
                root = self._skill_root()
                task_path = root / "tasks" / f"{instance_id}.md"
                if not task_path.is_file():
                    raise PinchbenchTaskMissing(f"skill 目录无任务文件：{task_path}")
                text = task_path.read_text(encoding="utf-8")
            self._task_text_cache[instance_id] = text
        return self._task_text_cache[instance_id]

    def _resolved_grade_scores(self) -> dict[str, float]:
        if self._grade_scores_resolved is None:
            source = self._grade_scores
            if source is None:
                self._grade_scores_resolved = load_grade_scores()
            elif isinstance(source, (str, Path)):
                self._grade_scores_resolved = load_grade_scores(Path(source))
            else:
                self._grade_scores_resolved = {str(k): float(v) for k, v in source.items()}
        return self._grade_scores_resolved

    # ---- 字段提取

    def fields_for(self, instance_id: str) -> dict[str, Any]:
        """返回一条记录的 materialized 字段 ``{"grade_score": float, "grading_type": str}``。

        缺任务文件 / 缺 grading_type / 缺参考评分时抛对应异常，绝不猜测。
        """
        iid = str(instance_id)
        frontmatter = parse_frontmatter(self._task_text(iid))

        grading_type = (frontmatter.get("grading_type") or "").strip().lower()
        if grading_type not in VALID_GRADING_TYPES:
            raise PinchbenchGradingTypeMissing(
                f"任务 {iid!r} 的 grading_type 缺失/未知：{grading_type!r}"
                f"（应为 {sorted(VALID_GRADING_TYPES)}）"
            )

        scores = self._resolved_grade_scores()
        if iid not in scores:
            raise PinchbenchGradeScoreMissing(
                f"参考评分无 {iid!r}（需真实 OpenClaw 执行 + 官方 judge 打分，不伪造）"
            )
        return {"grade_score": float(scores[iid]), "grading_type": grading_type}

    def materialize(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """合并 skill GT 字段到一条 question_bank 记录（保留原始字段），供独立批量入口。"""
        instance_id = record.get("instance_id")
        if not instance_id:
            raise PinchbenchTaskMissing("question_bank 行缺 instance_id，无法定位 skill 任务")
        merged = dict(record)
        merged.update(self.fields_for(str(instance_id)))
        return merged


# ---------------------------------------------------------------- M3-⑧a loader 签名

def load_pinchbench_fields(
    instance_ids: Sequence[str],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """M3-⑧a ``materialize_exec.LOADERS`` 的 loader：``(instance_ids, opts) -> {iid: 字段 dict}``。

    ``opts`` 可带 ``skill_dir`` / ``grade_scores`` 覆盖（单测与 CLI 用）；缺省走 env。
    任一条缺任务/缺评分时抛对应 :class:`MaterializeError` 子类（由 ⑧a 记 failed，续跑补跑）。
    """
    opts = opts or {}
    mat = PinchbenchMaterializer(
        skill_dir=opts.get("skill_dir"),
        grade_scores=opts.get("grade_scores"),
    )
    return {iid: mat.fields_for(iid) for iid in instance_ids}


# ---------------------------------------------------------------- 批量 + 报告

@dataclass
class MaterializeReport:
    """批量 materialize 结果：``ok`` 是合并后的记录，``failed`` 是缺依赖/缺数据明细。"""

    ok: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.ok) + len(self.failed)


def materialize_pinchbench_records(
    records: Iterable[Mapping[str, Any]],
    materializer: PinchbenchMaterializer | None = None,
) -> MaterializeReport:
    """批量 materialize 一批 pinchbench 记录；逐条隔离，单条失败不影响其余。

    ``failed`` 项为 ``{"record_id", "instance_id", "error"}``，供如实记录缺失。
    """
    mat = materializer or PinchbenchMaterializer()
    report = MaterializeReport()
    for record in records:
        try:
            report.ok.append(mat.materialize(record))
        except MaterializeError as exc:
            report.failed.append(
                {
                    "record_id": record.get("id"),
                    "instance_id": record.get("instance_id"),
                    "error": str(exc),
                }
            )
    return report


def write_jsonl(path: Path | str, records: Sequence[Mapping[str, Any]]) -> None:
    """把合并后的记录写为 JSONL（UTF-8，``ensure_ascii=False``，一行一条）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- CLI（pinchbench 独立批量入口）

def _load_pinchbench_records(data_dir: str | None) -> list[dict[str, Any]]:
    from twinrouterbench.loader import iter_question_bank

    return list(iter_question_bank(benchmark="pinchbench", data_dir=data_dir))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m materialize_pinchbench",
        description="M3-⑧c：pinchbench 执行数据 materialize（skill GT grade_score+grading_type → JSONL）。",
    )
    parser.add_argument("--limit", type=int, default=None, help="只 materialize 前 N 条（调试小批）。")
    parser.add_argument("--out", default=None, help=f"输出 JSONL 路径（默认 {default_output_path()}）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（默认走 twinrouterbench.paths）。")
    parser.add_argument("--skill-dir", default=None, help=f"PinchBench skill 目录（默认 {SKILL_DIR_ENV} 或缓存）。")
    parser.add_argument("--grade-scores", default=None, help=f"参考评分 JSON 文件（默认 {GRADE_SCORES_ENV} 或缓存）。")
    args = parser.parse_args(argv)

    try:
        records = _load_pinchbench_records(args.data_dir)
    except FileNotFoundError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1

    if args.limit is not None:
        records = records[: args.limit]

    mat = PinchbenchMaterializer(skill_dir=args.skill_dir, grade_scores=args.grade_scores)
    report = materialize_pinchbench_records(records, mat)
    out = Path(args.out) if args.out else default_output_path()
    write_jsonl(out, report.ok)

    print(f"=== pinchbench materialize：{len(report.ok)}/{report.total} 条落盘 {out} ===")
    if report.failed:
        print(f"[warn] {len(report.failed)} 条未 materialize（如实记缺失）：")
        for item in report.failed:
            print(f"  - {item['record_id']!r}（{item['instance_id']!r}）：{item['error']}")
        # 有缺失时仍退出 0 是「部分成功」；缺依赖/全量失败用非 0 提示 operator 补齐。
        return 0 if report.ok else 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main(sys.argv[1:]))