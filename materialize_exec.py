"""执行数据 materialize 框架（M3-⑧a）：统一 JSONL schema + 断点续跑 + swebench loader。

对应 docs/M3缺口审视报告与工单拆分.md §4 的缺口 ③。TwinRouterBench 632 条执行型样本
（swebench 336 / bfcl 248 / pinchbench 48）在 ``question_bank.jsonl`` 里只有
``instance_id`` + ``messages``（prefix）+ ``gold tier``，缺判分所需的 materialized
字段。本模块把「源 → 统一 record dict」这一层补齐：

- 从 :mod:`twinrouterbench.loader` 读 632 条执行型记录（按 benchmark 过滤、保序）；
- 按 benchmark 分派到对应 loader，把 materialized 字段**合并回** question_bank 记录
  （保留 ``instance_id`` / ``messages`` / ``target_tier(target_tier_id)`` 等全部原始字段）；
- 落成统一 JSONL，供 :mod:`edge_exec_probe`（⑧ 摸底 ``--samples``）与
  :mod:`ood_eval`（⑨）消费；
- **断点续跑**：以「该 ``instance_id`` 的全部 step 行都已写满」判完成，已完成的跳过、
  未完成/失败的补跑；写盘只补缺失的行，不重复写（历史中断留下半写 instance 也能续完整）。

统一 JSONL schema（一行一条，字段 = question_bank 原始行 + 各 benchmark 专属字段）：

    swebench:  + ``repo`` / ``base_commit`` / ``FAIL_TO_PASS`` / ``PASS_TO_PASS`` / ``test_patch``
    bfcl:      + ``function`` / ``question`` / ``initial_config`` / ``involved_classes`` / ``ground_truth``
    pinchbench:+ ``grade_score`` / ``grading_type``

其中 swebench 的字段名对齐 :meth:`execution_agent.SwebenchInstance.from_row` 的消费口径
（判分器按这些字段就绪判 ``correct=None``，本模块不改判分）。

数据源/路径环境变量可注入（不硬编码）：

- ``TWINROUTER_BENCH_DIR``：question_bank 源数据目录（复用 twinrouterbench.paths）；
- ``AGENTROUTER_MATERIALIZE_OUT``：输出 JSONL 文件（单 benchmark）或目录（``all``）；
- ``AGENTROUTER_SWEBENCH_DATASET``：SWE-bench 数据集 id（默认 ``princeton-nlp/SWE-bench_Verified``）；
- ``AGENTROUTER_SWEBENCH_SPLIT``：SWE-bench split（默认 ``test``）；
- ``AGENTROUTER_PINCHBENCH_SKILL_DIR`` / ``AGENTROUTER_PINCHBENCH_GRADE_SCORES``：pinchbench
  skill 目录 / 参考评分文件（⑧c，见 :mod:`materialize_pinchbench`）；
- ``HF_ENDPOINT``：Hugging Face 镜像（如 ``https://hf-mirror.com``），由 datasets 库和图
  下载脚本共同遵循。

用法：:

    python -m materialize_exec --benchmark swebench --limit 2   # 真实 materialize 一小段
    python -m materialize_exec --benchmark swebench             # 全量（operator 批量跑）
    python -m materialize_exec --benchmark all                  # 三套 loader 各跑各的（互不影响）

长批 materialize 由 operator 在后台执行（AGENTS.md §7），worker 只跑一小段验证断点续跑。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from common import MATERIALIZE_OUT_ENV, materialize_out_path
from execution_agent import ExecutionError, SwebenchInstance, materialize_swebench_instances
from materialize_bfcl import load_bfcl_fields
from materialize_pinchbench import load_pinchbench_fields
from ood_eval import EXECUTION_BENCHMARKS
from twinrouterbench.loader import iter_question_bank

# ---------------------------------------------------------------- 常量与环境变量

# 输出 JSONL 路径环境变量（单 benchmark 视为文件；``--benchmark all`` 视为目录）。
OUT_ENV = MATERIALIZE_OUT_ENV
# swebench 数据源环境变量。
DATASET_ENV = "AGENTROUTER_SWEBENCH_DATASET"
SPLIT_ENV = "AGENTROUTER_SWEBENCH_SPLIT"

DEFAULT_SWEBENCH_DATASET = "princeton-nlp/SWE-bench_Verified"
DEFAULT_SWEBENCH_SPLIT = "test"

# 默认落在仓库外缓存目录（同 twinrouterbench 惯例）；与 common.materialize_out_path 的默认目录一致。
_DEFAULT_OUT_DIR = Path.home() / ".cache" / "agentrouter" / "materialize"


class MaterializeError(RuntimeError):
    """materialize 失败（源缺实例/依赖缺失/网络等），带可读原因。"""


class MaterializeUnavailable(MaterializeError):
    """该 benchmark 的 loader 尚未实现（未来新增执行型 benchmark 时），如实记缺失、不伪造。"""


# ---------------------------------------------------------------- 统一 schema


def unified_record(
    question_bank_row: Mapping[str, Any],
    materialized_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """统一 JSONL 的一行：question_bank 原始记录 + materialized 字段合并。

    question_bank 行的 ``instance_id`` / ``messages`` / ``gold tier``（``target_tier`` +
    ``target_tier_id``）等全部原始字段保留；materialized 字段同名时覆盖。
    """
    merged = dict(question_bank_row)
    merged.update(dict(materialized_fields))
    return merged


# ---------------------------------------------------------------- swebench loader


def swebench_dataset() -> str:
    """SWE-bench 数据集 id（环境变量 ``AGENTROUTER_SWEBENCH_DATASET`` 可注入）。"""
    return os.environ.get(DATASET_ENV) or DEFAULT_SWEBENCH_DATASET


def swebench_split() -> str:
    """SWE-bench split（环境变量 ``AGENTROUTER_SWEBENCH_SPLIT`` 可注入）。"""
    return os.environ.get(SPLIT_ENV) or DEFAULT_SWEBENCH_SPLIT


def swebench_fields(instance: SwebenchInstance) -> dict[str, Any]:
    """``SwebenchInstance`` → materialized 字段 dict（字段名对齐 ``from_row`` 消费口径）。"""
    return {
        "repo": instance.repo,
        "base_commit": instance.base_commit,
        "FAIL_TO_PASS": list(instance.fail_to_pass),
        "PASS_TO_PASS": list(instance.pass_to_pass),
        "test_patch": instance.test_patch,
    }


def load_swebench_fields(
    instance_ids: Sequence[str],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """复用 :func:`execution_agent.materialize_swebench_instances` 拉一批实例。

    返回 ``{instance_id: materialized 字段 dict}``。缺 ``datasets`` / 数据集缺实例 /
    网络失败时抛 :class:`MaterializeError`（透出 ExecutionError 的原文），不伪造字段。
    """
    opts = opts or {}
    dataset = opts.get("dataset") or swebench_dataset()
    split = opts.get("split") or swebench_split()
    try:
        instances = materialize_swebench_instances(list(instance_ids), dataset=dataset, split=split)
    except ExecutionError as exc:
        raise MaterializeError(str(exc)) from exc
    return {i.instance_id: swebench_fields(i) for i in instances}


# benchmark -> loader：函数(instance_ids, opts) -> {instance_id: 字段 dict}。
# swebench / bfcl（⑧b）/ pinchbench（⑧c）三套 loader 均已注册，不动编排/schema/续跑层。
LOADERS: dict[str, Callable[[Sequence[str], Mapping[str, Any] | None], dict[str, dict[str, Any]]]] = {
    "swebench": load_swebench_fields,
    "bfcl": load_bfcl_fields,
    "pinchbench": load_pinchbench_fields,
}


def materialize_fields(
    benchmark: str,
    instance_ids: Sequence[str],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """按 benchmark 分派到对应 loader，返回 ``{instance_id: materialized 字段 dict}``。

    执行型 benchmark（swebench / bfcl / pinchbench）的 loader 缺依赖/缺数据时由各自 loader
    抛 :class:`MaterializeError` 子类；loader 尚未实现时抛 :class:`MaterializeUnavailable`。
    """
    loader = LOADERS.get(benchmark)
    if loader is None:
        if benchmark in EXECUTION_BENCHMARKS:
            raise MaterializeUnavailable(
                f"benchmark {benchmark!r} 的 materialize loader 尚未实现"
            )
        raise ValueError(f"未知 benchmark：{benchmark!r}；可选 {EXECUTION_BENCHMARKS}")
    return loader(instance_ids, opts)


# ---------------------------------------------------------------- 断点续跑编排


def row_identity(record: Mapping[str, Any], instance_id: str | None = None) -> str:
    """question_bank 行的稳定标识（续跑去重用）。

    优先 ``id``（如 ``swebench_django__django-11163_step_1``），缺失时回退
    ``instance_id:step_index``。同一 instance_id 的多 step 行据此彼此区分。
    """
    rid = record.get("id")
    if rid:
        return str(rid)
    iid = instance_id or str(record.get("instance_id") or "")
    return f"{iid}:{record.get('step_index', '?')}"


def group_by_instance_id(records: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按 ``instance_id`` 分组（保序；空 instance_id 的记录跳过）。"""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        iid = str(record.get("instance_id") or "").strip()
        if not iid:
            continue
        grouped.setdefault(iid, []).append(dict(record))
    return grouped


def read_done_row_ids(out_path: Path) -> set[str]:
    """读回输出里已写入的行标识集合（续跑跳过依据）。

    容忍脏行/半行（历史中断留下的截断行）：解析失败的行跳过，不打断续跑。
    """
    done: set[str] = set()
    if not out_path.is_file():
        return done
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                done.add(row_identity(row))
    return done


@dataclass
class BenchmarkResult:
    """单 benchmark 一次 materialize 的汇总（供 CLI 报告/自审）。"""

    benchmark: str
    total_rows: int = 0          # question_bank 该 benchmark 行数
    unique_ids: int = 0          # 去重后的 instance_id 数
    already_done: int = 0        # 已在输出里、本次跳过的 instance_id 数
    selected: int = 0            # 本次要 materialize 的 instance_id 数
    materialized: int = 0        # 成功 materialize 的 instance_id 数
    written_rows: int = 0        # 实际写入输出的行数
    missing: list[str] = None    # loader 没 materialize 出来的 instance_id（来源缺实例）
    failed: str = ""             # 运行失败原因（空=无失败），续跑会补跑
    unavailable: str = ""        # loader 未实现原因（空=可用），不视为失败

    def __post_init__(self) -> None:
        if self.missing is None:
            self.missing = []


def materialize_benchmark(
    benchmark: str,
    records: Sequence[Mapping[str, Any]],
    *,
    limit: int | None,
    out_path: Path,
    opts: Mapping[str, Any] | None = None,
) -> BenchmarkResult:
    """对单 benchmark 跑一次 materialize（幂等：已完成 instance_id 跳过，失败补跑）。

    续跑粒度按 instance_id，但以「该 instance_id 的全部 step 行都已写入输出」判完成：
    避免上次运行在某个 instance_id 的多行写到一半被中断时，续跑误判整个 instance 完成、
    丢剩余行。写入只补缺的行，不重复写。
    """
    result = BenchmarkResult(benchmark=benchmark, total_rows=len(records))
    if not records:
        return result

    grouped = group_by_instance_id(records)
    unique_ids = list(grouped)
    result.unique_ids = len(unique_ids)

    done = read_done_row_ids(out_path)

    def instance_done(iid: str) -> bool:
        return all(row_identity(r, iid) in done for r in grouped[iid])

    result.already_done = sum(1 for iid in unique_ids if instance_done(iid))

    remaining = [iid for iid in unique_ids if not instance_done(iid)]
    if limit is not None:
        remaining = remaining[: max(0, limit)]
    result.selected = len(remaining)
    if not remaining:
        return result

    try:
        fields_by_id = materialize_fields(benchmark, remaining, opts)
    except MaterializeUnavailable as exc:
        result.unavailable = str(exc)
        return result
    except Exception as exc:  # noqa: BLE001 - 网络/依赖失败如实记，留待续跑补跑，不伪造
        result.failed = str(exc)
        return result

    got = set(fields_by_id)
    result.missing = sorted(i for i in remaining if i not in got)
    result.materialized = len(got & set(remaining))

    # 只补写「已 materialize 且尚未在输出里」的行，避免续跑重复写。
    rows_to_write: list[dict[str, Any]] = []
    for iid in remaining:
        fields = fields_by_id.get(iid)
        if fields is None:
            continue
        for record in grouped[iid]:
            if row_identity(record, iid) not in done:
                rows_to_write.append(unified_record(record, fields))
    result.written_rows = len(rows_to_write)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for row in rows_to_write:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if result.missing:
        result.failed = f"素材缺实例：{result.missing}"
    return result


# ---------------------------------------------------------------- 输出路径


def output_file_for(benchmark: str, args_out: str | None) -> Path:
    """单 benchmark 的输出 JSONL 路径。

    显式 ``args_out`` 或环境变量 ``AGENTROUTER_MATERIALIZE_OUT`` 存在时：带 ``.jsonl``/
    ``.json`` 后缀视为文件，否则视为目录（``all`` 模式下每 benchmark 一个
    ``<benchmark>.jsonl``）。否则落默认缓存目录（统一约定见 :func:`common.materialize_out_path`）。
    """
    return materialize_out_path(benchmark, args_out)


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m materialize_exec",
        description="执行数据 materialize（统一 JSONL schema + 断点续跑），M3-⑧a 先接 swebench。",
    )
    parser.add_argument(
        "--benchmark",
        choices=("swebench", "bfcl", "pinchbench", "all"),
        default="swebench",
        help="要 materialize 的 benchmark（默认 swebench；all=三套 loader 各跑各的）。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="本次最多 materialize 的 instance_id 数（去重、跳过已完成之后），用于小段验证。",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="TwinRouterBench 数据目录（默认 TWINROUTER_BENCH_DIR，再回落缓存目录）。",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="输出路径：单 benchmark 为 JSONL 文件；--benchmark all 为目录（每 benchmark 一个文件）。",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help=f"SWE-bench 数据集 id（默认 AGENTROUTER_SWEBENCH_DATASET 或 {DEFAULT_SWEBENCH_DATASET}）。",
    )
    parser.add_argument(
        "--split",
        default=None,
        help=f"SWE-bench split（默认 AGENTROUTER_SWEBENCH_SPLIT 或 {DEFAULT_SWEBENCH_SPLIT}）。",
    )
    return parser


def _print_summary(results: Sequence[BenchmarkResult]) -> None:
    for r in results:
        if r.unavailable:
            print(f"[跳过] {r.benchmark}: {r.unavailable}")
            continue
        status = "失败" if r.failed else ("已完成" if r.materialized else "无新实例")
        line = (
            f"[{status}] {r.benchmark}: 行数={r.total_rows} 去重instance_id={r.unique_ids} "
            f"已跳过={r.already_done} 本次选中={r.selected} 新增={r.materialized} 写入行={r.written_rows}"
        )
        if r.failed:
            line += f"  失败原因: {r.failed}"
        print(line)


def _main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    opts: dict[str, Any] = {}
    if args.dataset:
        opts["dataset"] = args.dataset
    if args.split:
        opts["split"] = args.split

    benchmarks: tuple[str, ...] = (
        EXECUTION_BENCHMARKS if args.benchmark == "all" else (args.benchmark,)
    )
    results: list[BenchmarkResult] = []
    for benchmark in benchmarks:
        try:
            records = list(iter_question_bank(benchmark=benchmark, data_dir=args.data_dir))
        except FileNotFoundError as exc:
            print(f"[失败] {benchmark}: {exc}", file=sys.stderr)
            return 1
        results.append(
            materialize_benchmark(
                benchmark,
                records,
                limit=args.limit,
                out_path=output_file_for(benchmark, args.out),
                opts=opts,
            )
        )
    _print_summary(results)
    return 0 if all(r.failed == "" for r in results) else 1


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(_main())