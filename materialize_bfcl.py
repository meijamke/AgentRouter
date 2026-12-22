"""M3-⑧b：BFCL 执行数据 materialize —— bfcl-eval entry + ground_truth loader。

把 TwinRouterBench ``question_bank.jsonl`` 里的 bfcl 记录（只有 ``id`` / ``instance_id`` /
``messages`` / ``target_tier`` 等 router-visible 字段）补上判分所需的 materialized 字段：

- ``function`` / ``question`` / ``initial_config`` / ``involved_classes``：来自
  ``bfcl_eval.utils.load_dataset_entry`` 的官方 entry；
- ``ground_truth``：来自 ``bfcl_eval.utils.load_ground_truth_entry`` 的官方可能答案。

**诚实口径（红线）**：

- ``bfcl-eval`` 未安装 → 抛 :class:`BfclDependencyMissing`，绝不降级成猜测；
- ``instance_id`` 在 bfcl-eval 里找不到 entry → 抛 :class:`BfclEntryMissing`；
- entry 存在但 ground_truth 缺失（非 irrelevance 类别）→ 抛
  :class:`BfclGroundTruthMissing`；
- ``irrelevance`` / ``live_irrelevance`` 类别官方**没有** ground_truth 文件（见
  ``bfcl_eval.eval_checker.eval_runner`` 的 ``relevance_file_runner``：irrelevance =
  「模型应输出空」），故其 ``ground_truth`` 如实编码为单轮空 ``[[]]``（由
  ``multi_turn_irrelevance_checker`` 校验模型输出为空），**不是伪造答案**。

**与 M3-⑧a 编排的契约**：

本模块只负责「源 → 统一 record dict」：:meth:`BfclMaterializer.fields_for` 返回一条记录
的 5 个 materialized 字段（``function``/``question``/``initial_config``/``involved_classes``/
``ground_truth``，纯字段 dict），:meth:`BfclMaterializer.materialize` 把它合并回一条
question_bank bfcl 记录（保留原始字段），:func:`load_bfcl_fields` 则接成
``materialize_exec.LOADERS`` 的 loader 签名（``(instance_ids, opts) -> {iid: 字段 dict}``）。
三者在缺依赖/缺数据时抛上述具体异常。M3-⑧a 的 ``materialize_exec`` 编排按 ``benchmark``
分派到本 loader，把返回 dict 写入统一 JSONL（断点续跑、限流、全 632 条编排都在 ⑧a 侧，不在
本模块）。为便于 ⑧b 独立验收，本模块附带 ``python -m materialize_bfcl`` 的 bfcl 批量
入口（只 materialize bfcl，落 JSONL）。

bfcl-eval 的数据随包内置（``site-packages/bfcl_eval/data``），故无外部数据目录可注入；
「数据源」即「是否安装 bfcl-eval」，缺了就如实报缺失。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from common import materialize_out_path

# ---------------------------------------------------------------- 异常（诚实区分缺依赖/缺数据）


class MaterializeError(Exception):
    """materialize 失败基类（缺依赖 / 缺数据）。"""


class BfclDependencyMissing(MaterializeError):
    """bfcl-eval 未安装，无法 materialize。"""


class BfclEntryMissing(MaterializeError):
    """instance_id 在 bfcl-eval 里找不到官方 entry。"""


class BfclGroundTruthMissing(MaterializeError):
    """entry 存在但 ground_truth 缺失（非 irrelevance 类别）。"""


# ---------------------------------------------------------------- 类别推导（纯字符串，不依赖 bfcl_eval）


def extract_bfcl_category(test_entry_id: str) -> str:
    """从 bfcl entry id 推导 test category（镜像 ``bfcl_eval.utils`` 的 ``extract_test_category_from_id``）。

    entry id 形如 ``live_simple_19-3-15``（``<category>_<index>-<func>-<prompt>``）或
    ``multi_turn_base_97``，category 本身可含下划线；只切掉末尾 ``_<index>``。
    """
    if ":" in test_entry_id:
        test_entry_id = test_entry_id.split(":", 1)[0]
    return test_entry_id.rsplit("_", 1)[0]


# irrelevance 类别：官方无 ground_truth 文件，语义为「模型应输出空（不调任何函数）」。
IRRELEVANCE_CATEGORIES: frozenset[str] = frozenset({"irrelevance", "live_irrelevance"})


# ---------------------------------------------------------------- materializer


class BfclMaterializer:
    """BFCL 执行数据 materializer：question_bank bfcl 记录 → 合并 materialized 字段的 record dict。

    ``load_dataset_entry`` / ``load_ground_truth_entry`` 可注入（单测用 fake），缺省惰性
    导入 ``bfcl_eval.utils``；按 category 缓存，批量 248 条只各加载一次类别文件。
    """

    def __init__(
        self,
        load_dataset_entry: Callable[[str], Sequence[Mapping[str, Any]]] | None = None,
        load_ground_truth_entry: Callable[[str], Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self._load_dataset_entry = load_dataset_entry
        self._load_ground_truth_entry = load_ground_truth_entry
        self._entries_cache: dict[str, dict[str, Mapping[str, Any]]] = {}
        self._gt_cache: dict[str, dict[str, Mapping[str, Any]]] = {}

    def _ensure_loaders(self) -> None:
        if self._load_dataset_entry is None or self._load_ground_truth_entry is None:
            try:
                from bfcl_eval.utils import (  # local import: 缺依赖时抛 ImportError
                    load_dataset_entry,
                    load_ground_truth_entry,
                )
            except ImportError as exc:
                raise BfclDependencyMissing(
                    "BFCL materialize 需要 pip install bfcl-eval"
                ) from exc
            self._load_dataset_entry = load_dataset_entry
            self._load_ground_truth_entry = load_ground_truth_entry

    def _entries_for(self, category: str) -> dict[str, Mapping[str, Any]]:
        if category not in self._entries_cache:
            self._ensure_loaders()
            self._entries_cache[category] = {
                str(entry["id"]): entry for entry in self._load_dataset_entry(category)
            }
        return self._entries_cache[category]

    def _ground_truth_for(self, category: str) -> dict[str, Mapping[str, Any]]:
        if category not in self._gt_cache:
            self._ensure_loaders()
            self._gt_cache[category] = {
                str(gt["id"]): gt for gt in self._load_ground_truth_entry(category)
            }
        return self._gt_cache[category]

    def materialize(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """合并 bfcl entry + ground_truth 到一条 question_bank 记录，返回统一 record dict。

        保留原始字段（``id`` / ``instance_id`` / ``messages`` / ``target_tier`` 等），
        新增 :meth:`fields_for` 的 5 个 materialized 字段。缺依赖/缺数据抛对应
        :class:`MaterializeError` 子类，绝不伪造。
        """
        instance_id = record.get("instance_id")
        if not instance_id:
            raise BfclEntryMissing("question_bank 行缺 instance_id，无法定位 bfcl entry")
        merged = dict(record)
        merged.update(self.fields_for(str(instance_id)))
        return merged

    def fields_for(self, instance_id: str) -> dict[str, Any]:
        """返回一条记录的 5 个 materialized 字段（纯字段 dict，不含 question_bank 原始字段）。

        返回 ``{"function", "question", "initial_config", "involved_classes", "ground_truth"}``，
        对齐 :data:`edge_exec_probe.required_materialized_fields("bfcl")` 的
        ``ground_truth`` + ``initial_config`` 与判分消费的其余字段。缺依赖/缺数据抛对应
        :class:`MaterializeError` 子类，绝不伪造。
        """
        iid = str(instance_id)
        if not iid:
            raise BfclEntryMissing("缺 instance_id，无法定位 bfcl entry")
        category = extract_bfcl_category(iid)

        entry = self._entries_for(category).get(iid)
        if entry is None:
            raise BfclEntryMissing(
                f"bfcl-eval 无 entry：{iid!r}（category={category}）"
            )

        if category in IRRELEVANCE_CATEGORIES:
            # 官方 irrelevance 无 ground_truth 文件：语义为「不调任何函数」，编码为单轮空。
            ground_truth: list[list[str]] = [[]]
        else:
            gt = self._ground_truth_for(category).get(iid)
            if gt is None or "ground_truth" not in gt:
                raise BfclGroundTruthMissing(
                    f"bfcl-eval 无 ground_truth：{iid!r}（category={category}）"
                )
            ground_truth = gt["ground_truth"]

        return {
            "function": entry["function"],
            "question": entry["question"],
            "initial_config": entry.get("initial_config", {}),
            "involved_classes": entry.get("involved_classes", []),
            "ground_truth": ground_truth,
        }


# ---------------------------------------------------------------- M3-⑧a loader 签名

def load_bfcl_fields(
    instance_ids: Sequence[str],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """M3-⑧a ``materialize_exec.LOADERS`` 的 loader：``(instance_ids, opts) -> {iid: 字段 dict}``。

    ``opts`` 可带 ``load_dataset_entry`` / ``load_ground_truth_entry`` 注入（单测用），缺省走
    bfcl-eval 惰性导入。任一条缺 entry/缺 ground_truth 时抛对应 :class:`MaterializeError`
    子类（由 ⑧a 记 failed，续跑补跑），绝不伪造。
    """
    opts = opts or {}
    mat = BfclMaterializer(
        load_dataset_entry=opts.get("load_dataset_entry"),
        load_ground_truth_entry=opts.get("load_ground_truth_entry"),
    )
    return {str(iid): mat.fields_for(iid) for iid in instance_ids}


# ---------------------------------------------------------------- 批量 + 报告


@dataclass
class MaterializeReport:
    """批量 materialize 结果：``ok`` 是合并后的记录，``failed`` 是缺依赖/缺数据明细。"""

    ok: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.ok) + len(self.failed)


def materialize_bfcl_records(
    records: Iterable[Mapping[str, Any]],
    materializer: BfclMaterializer | None = None,
) -> MaterializeReport:
    """批量 materialize 一批 bfcl 记录；逐条隔离，单条失败不影响其余（⑧a 三套 loader 彼此独立）。

    ``failed`` 项为 ``{"record_id", "instance_id", "error"}``，供如实记录缺失。
    """
    mat = materializer or BfclMaterializer()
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


# ---------------------------------------------------------------- CLI（bfcl 独立批量入口）

def default_output_path() -> Path:
    """bfcl materialize JSONL 缺省路径（与 materialize_exec 统一：``AGENTROUTER_MATERIALIZE_OUT``
    或 ``~/.cache/agentrouter/materialize/bfcl.jsonl``，仓库外，不进 git）。"""
    return materialize_out_path("bfcl")


def _load_bfcl_records(data_dir: str | None) -> list[dict[str, Any]]:
    from twinrouterbench.loader import iter_question_bank

    return list(iter_question_bank(benchmark="bfcl", data_dir=data_dir))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m materialize_bfcl",
        description="M3-⑧b：bfcl 执行数据 materialize（bfcl-eval entry + ground_truth → JSONL）。",
    )
    parser.add_argument("--limit", type=int, default=None, help="只 materialize 前 N 条（调试小批）。")
    parser.add_argument("--out", default=None, help=f"输出 JSONL 路径（默认 {default_output_path()}）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（默认走 twinrouterbench.paths）。")
    args = parser.parse_args(argv)

    try:
        records = _load_bfcl_records(args.data_dir)
    except FileNotFoundError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1

    if args.limit is not None:
        records = records[: args.limit]

    report = materialize_bfcl_records(records)
    out = Path(args.out) if args.out else default_output_path()
    write_jsonl(out, report.ok)

    print(f"=== bfcl materialize：{len(report.ok)}/{report.total} 条落盘 {out} ===")
    if report.failed:
        print(f"[warn] {len(report.failed)} 条未 materialize（如实记缺失）：")
        for item in report.failed:
            print(f"  - {item['record_id']!r}（{item['instance_id']!r}）：{item['error']}")
        # 有缺失时仍退出 0 是「部分成功」；缺依赖/全量失败用非 0 提示 operator 补齐。
        return 0 if report.ok else 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main(sys.argv[1:]))
