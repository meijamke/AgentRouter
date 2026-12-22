"""M3-⑧b materialize_bfcl.py 单测（fake loader + 真实 bfcl-eval 集成，无网络）。

覆盖：
- ``extract_bfcl_category``：entry id → test category 的纯推导（含下划线类别、格式敏感冒号）；
- ``BfclMaterializer.materialize``：单轮/多轮合并、``initial_config``/``involved_classes``
  缺省补空、irrelevance 官方无 ground_truth 文件 → ``[[]]``、缺 entry/缺 ground_truth/
  缺依赖（bfcl-eval 不可导入）时抛对应异常，绝不伪造；
- ``materialize_bfcl_records``：批量逐条隔离（单条失败不影响其余）+ 失败明细如实记；
- ``write_jsonl``：JSONL 落盘可解析、字段保留；
- 真实 ``bfcl-eval`` 集成（装不上则 skip）：单轮/多轮/irrelevance 三类各验一条，字段形态
  与 :func:`execution_agent._judge_bfcl` 的消费口径一致。
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from materialize_bfcl import (
    BfclDependencyMissing,
    BfclEntryMissing,
    BfclGroundTruthMissing,
    BfclMaterializer,
    extract_bfcl_category,
    load_bfcl_fields,
    materialize_bfcl_records,
    write_jsonl,
)


# ---------------------------------------------------------------- 工具：fake loader

def _fake_entry(iid: str, *, turns: int = 1, involved: list[str] | None = None) -> dict:
    entry: dict[str, object] = {
        "id": iid,
        "function": [{"name": "get_weather"}],
        "question": [[{"role": "user", "content": f"q{t}"}] for t in range(turns)],
    }
    if involved:
        entry["involved_classes"] = involved
        entry["initial_config"] = {involved[0]: {"seed": 1}}
    return entry


def _fake_gt(iid: str, ground_truth) -> dict:
    return {"id": iid, "ground_truth": ground_truth}


def _fake_loaders(entries_by_cat: dict[str, list[dict]], gt_by_cat: dict[str, list[dict]]):
    def load_dataset_entry(category: str):
        return entries_by_cat.get(category, [])

    def load_ground_truth_entry(category: str):
        return gt_by_cat.get(category, [])

    return load_dataset_entry, load_ground_truth_entry


def _mat(entries_by_cat, gt_by_cat) -> BfclMaterializer:
    ld, lg = _fake_loaders(entries_by_cat, gt_by_cat)
    return BfclMaterializer(load_dataset_entry=ld, load_ground_truth_entry=lg)


def _record(iid: str, **extra) -> dict:
    record = {
        "id": f"bfcl_{iid}_step_1",
        "instance_id": iid,
        "benchmark": "bfcl",
        "messages": [{"role": "user", "content": "hello"}],
        "target_tier": "low",
        "target_tier_id": 0,
    }
    record.update(extra)
    return record


# ---------------------------------------------------------------- extract_bfcl_category

def test_extract_category_simple_index():
    assert extract_bfcl_category("multiple_0") == "multiple"


def test_extract_category_live_with_underscore():
    assert extract_bfcl_category("live_irrelevance_747-258-0") == "live_irrelevance"


def test_extract_category_multi_turn_with_underscore():
    assert extract_bfcl_category("multi_turn_base_97") == "multi_turn_base"


def test_extract_category_format_sensitivity_colon():
    # 镜像 bfcl_eval：先按 ":" 切掉 config，再 rsplit("_",1) 切掉末尾 index。
    assert extract_bfcl_category("format_sensitivity_0:plaintext:live_simple_0") == "format_sensitivity"


# ---------------------------------------------------------------- materialize（fake loader）

def test_materialize_single_turn_merges_and_defaults_empty():
    mat = _mat(
        {"live_simple": [_fake_entry("live_simple_0")]},
        {"live_simple": [_fake_gt("live_simple_0", [{"get_weather": {"day": ["x"]}}])]},
    )
    merged = mat.materialize(_record("live_simple_0"))
    # 原始字段保留
    assert merged["id"] == "bfcl_live_simple_0_step_1"
    assert merged["instance_id"] == "live_simple_0"
    assert merged["target_tier"] == "low"
    # materialized 字段
    assert merged["function"] == [{"name": "get_weather"}]
    assert merged["question"] == [[{"role": "user", "content": "q0"}]]
    assert merged["initial_config"] == {}      # 单轮无 initial_config → 补空（键存在）
    assert merged["involved_classes"] == []    # 单轮无 involved_classes → 补空（键存在）
    assert merged["ground_truth"] == [{"get_weather": {"day": ["x"]}}]


def test_materialize_multi_turn_preserves_config():
    mat = _mat(
        {"multi_turn_base": [_fake_entry("multi_turn_base_1", turns=3, involved=["VehicleControlAPI"])]},
        {"multi_turn_base": [_fake_gt("multi_turn_base_1", [["cd()"], ["ls()"], ["rm()"]])]},
    )
    merged = mat.materialize(_record("multi_turn_base_1"))
    assert merged["initial_config"] == {"VehicleControlAPI": {"seed": 1}}
    assert merged["involved_classes"] == ["VehicleControlAPI"]
    assert merged["ground_truth"] == [["cd()"], ["ls()"], ["rm()"]]
    assert len(merged["question"]) == 3


def test_materialize_irrelevance_ground_truth_is_empty_turn():
    mat = _mat(
        {"live_irrelevance": [_fake_entry("live_irrelevance_0")]},
        {},  # 官方 irrelevance 无 ground_truth 文件
    )
    merged = mat.materialize(_record("live_irrelevance_0"))
    assert merged["ground_truth"] == [[]]      # 单轮空：模型应输出空（不伪造答案）


def test_materialize_missing_entry_raises():
    mat = _mat({"live_simple": [_fake_entry("live_simple_0")]}, {})
    with pytest.raises(BfclEntryMissing):
        mat.materialize(_record("live_simple_999"))


def test_materialize_missing_instance_id_raises():
    mat = _mat({}, {})
    with pytest.raises(BfclEntryMissing):
        mat.materialize({"id": "bfcl_x_step_1", "benchmark": "bfcl"})


def test_materialize_missing_ground_truth_raises():
    mat = _mat(
        {"live_simple": [_fake_entry("live_simple_0")]},
        {},  # 非 irrelevance 类别缺 ground_truth → 如实抛缺失
    )
    with pytest.raises(BfclGroundTruthMissing):
        mat.materialize(_record("live_simple_0"))


def test_materialize_missing_dependency_raises(monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "bfcl_eval" or name.startswith("bfcl_eval."):
            raise ImportError("No module named bfcl_eval")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    mat = BfclMaterializer()  # 未注入 loader，走惰性导入 → 缺依赖
    with pytest.raises(BfclDependencyMissing):
        mat.materialize(_record("live_simple_0"))


def test_materialize_caches_category_loads():
    calls: list[str] = []
    entries = {"live_simple": [_fake_entry("live_simple_0")]}
    gts = {"live_simple": [_fake_gt("live_simple_0", [{"f": {"p": ["v"]}}])]}

    def load_dataset_entry(category):
        calls.append(f"entry:{category}")
        return entries.get(category, [])

    def load_ground_truth_entry(category):
        calls.append(f"gt:{category}")
        return gts.get(category, [])

    mat = BfclMaterializer(load_dataset_entry=load_dataset_entry, load_ground_truth_entry=load_ground_truth_entry)
    mat.materialize(_record("live_simple_0"))
    mat.materialize(_record("live_simple_0"))  # 第二次不重复加载
    assert calls.count("entry:live_simple") == 1
    assert calls.count("gt:live_simple") == 1


# ---------------------------------------------------------------- fields_for（⑧a 纯字段 dict）

def test_fields_for_single_turn_only_materialized_fields():
    mat = _mat(
        {"live_simple": [_fake_entry("live_simple_0")]},
        {"live_simple": [_fake_gt("live_simple_0", [{"get_weather": {"day": ["x"]}}])]},
    )
    assert mat.fields_for("live_simple_0") == {
        "function": [{"name": "get_weather"}],
        "question": [[{"role": "user", "content": "q0"}]],
        "initial_config": {},
        "involved_classes": [],
        "ground_truth": [{"get_weather": {"day": ["x"]}}],
    }


def test_fields_for_multi_turn_preserves_config():
    mat = _mat(
        {"multi_turn_base": [_fake_entry("multi_turn_base_1", turns=3, involved=["VehicleControlAPI"])]},
        {"multi_turn_base": [_fake_gt("multi_turn_base_1", [["cd()"], ["ls()"], ["rm()"]])]},
    )
    fields = mat.fields_for("multi_turn_base_1")
    assert set(fields) == {"function", "question", "initial_config", "involved_classes", "ground_truth"}
    assert fields["initial_config"] == {"VehicleControlAPI": {"seed": 1}}
    assert fields["involved_classes"] == ["VehicleControlAPI"]


def test_fields_for_missing_entry_raises():
    mat = _mat({"live_simple": [_fake_entry("live_simple_0")]}, {})
    with pytest.raises(BfclEntryMissing):
        mat.fields_for("live_simple_999")


# ---------------------------------------------------------------- load_bfcl_fields（⑧a LOADERS 签名）

def test_load_bfcl_fields_signature():
    ld, lg = _fake_loaders(
        {
            "live_simple": [_fake_entry("live_simple_0"), _fake_entry("live_simple_1")],
        },
        {
            "live_simple": [
                _fake_gt("live_simple_0", [{"f": {"p": ["v"]}}]),
                _fake_gt("live_simple_1", [{"g": {"p": ["w"]}}]),
            ],
        },
    )
    fields = load_bfcl_fields(
        ["live_simple_0", "live_simple_1"],
        opts={"load_dataset_entry": ld, "load_ground_truth_entry": lg},
    )
    assert set(fields) == {"live_simple_0", "live_simple_1"}
    assert set(fields["live_simple_0"]) == {
        "function", "question", "initial_config", "involved_classes", "ground_truth",
    }
    assert fields["live_simple_0"]["ground_truth"] == [{"f": {"p": ["v"]}}]
    assert fields["live_simple_1"]["ground_truth"] == [{"g": {"p": ["w"]}}]


def test_load_bfcl_fields_raises_on_missing_ground_truth():
    ld, lg = _fake_loaders(
        {"live_simple": [_fake_entry("live_simple_0")]},
        {},  # 非 irrelevance 类别缺 ground_truth → 如实抛缺失
    )
    with pytest.raises(BfclGroundTruthMissing):
        load_bfcl_fields(["live_simple_0"], opts={"load_dataset_entry": ld, "load_ground_truth_entry": lg})


# ---------------------------------------------------------------- 批量 + 落盘

def test_materialize_bfcl_records_isolates_failures():
    mat = _mat(
        {
            "live_simple": [_fake_entry("live_simple_0"), _fake_entry("live_simple_1")],
        },
        {"live_simple": [_fake_gt("live_simple_0", [{"f": {"p": ["v"]}}])]},
    )
    records = [
        _record("live_simple_0"),
        _record("live_simple_1"),      # ground_truth 缺失 → 失败
        _record("live_simple_999"),    # entry 缺失 → 失败
    ]
    report = materialize_bfcl_records(records, materializer=mat)
    assert report.total == 3
    assert len(report.ok) == 1
    assert report.ok[0]["instance_id"] == "live_simple_0"
    assert len(report.failed) == 2
    assert report.failed[0]["record_id"] == "bfcl_live_simple_1_step_1"
    assert report.failed[0]["instance_id"] == "live_simple_1"
    assert "ground_truth" in report.failed[0]["error"]


def test_write_jsonl_roundtrip(tmp_path: Path):
    out = tmp_path / "bfcl.jsonl"
    write_jsonl(out, [{"id": "a", "ground_truth": [["x()"]], "中文": "值"}])
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines == [{"id": "a", "ground_truth": [["x()"]], "中文": "值"}]


# ---------------------------------------------------------------- 真实 bfcl-eval 集成

def test_materialize_real_bfcl_single_turn():
    bfcl_utils = pytest.importorskip("bfcl_eval.utils")
    mat = BfclMaterializer()
    iid = bfcl_utils.load_dataset_entry("live_multiple")[0]["id"]
    merged = mat.materialize(_record(iid))
    assert merged["function"] and merged["question"]
    assert merged["initial_config"] == {}
    assert merged["involved_classes"] == []
    assert merged["ground_truth"]  # 单轮官方 ground_truth 非空


def test_materialize_real_bfcl_multi_turn():
    bfcl_utils = pytest.importorskip("bfcl_eval.utils")
    mat = BfclMaterializer()
    iid = bfcl_utils.load_dataset_entry("multi_turn_base")[0]["id"]
    merged = mat.materialize(_record(iid))
    assert merged["involved_classes"]  # 多轮有 involved_classes / initial_config
    assert merged["initial_config"]
    assert len(merged["ground_truth"]) == len(merged["question"])


def test_materialize_real_bfcl_irrelevance():
    bfcl_utils = pytest.importorskip("bfcl_eval.utils")
    mat = BfclMaterializer()
    iid = bfcl_utils.load_dataset_entry("live_irrelevance")[0]["id"]
    merged = mat.materialize(_record(iid))
    assert merged["ground_truth"] == [[]]  # irrelevance 官方语义：模型应输出空
    assert merged["initial_config"] == {}
    assert merged["involved_classes"] == []
