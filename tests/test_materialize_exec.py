"""materialize_exec（M3-⑧a 执行数据 materialize 框架 + swebench loader）单测。

全部走内存/临时目录 + 注入 fake loader，不碰真实 HF / 真实数据；真实 materialize 一小段
由 operator/worker 用 ``python -m materialize_exec --limit N --benchmark swebench`` 另跑
（AGENTS.md 红线：真实 API/数据验收不 mock）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from execution_agent import ExecutionError, SwebenchInstance

import materialize_exec
from materialize_exec import (
    DATASET_ENV,
    LOADERS,
    OUT_ENV,
    SPLIT_ENV,
    BenchmarkResult,
    MaterializeUnavailable,
    _DEFAULT_OUT_DIR,
    group_by_instance_id,
    load_swebench_fields,
    materialize_benchmark,
    materialize_fields,
    output_file_for,
    read_done_row_ids,
    row_identity,
    swebench_dataset,
    swebench_fields,
    swebench_split,
    unified_record,
)


# ---------------------------------------------------------------- 工具


def _row(
    benchmark: str,
    iid: str,
    step_index: int,
    *,
    tier: str = "low",
    tier_id: int = 0,
) -> dict:
    return {
        "id": f"{benchmark}_{iid}_step_{step_index}",
        "benchmark": benchmark,
        "instance_id": iid,
        "step_index": step_index,
        "total_steps": 2,
        "messages": [{"role": "user", "content": f"prefix {iid} #{step_index}"}],
        "target_tier": tier,
        "target_tier_id": tier_id,
    }


def _fake_loader(instance_ids, opts=None):
    """注入用 loader：每个 instance_id 回一个含 base_commit 的字段 dict。"""
    return {iid: {"repo": "x/y", "base_commit": "b" * 40} for iid in instance_ids}


# ---------------------------------------------------------------- 统一 schema


def test_unified_record_merges_and_preserves():
    row = {
        "instance_id": "i",
        "messages": [{"role": "user", "content": "hi"}],
        "target_tier": "low",
        "target_tier_id": 0,
        "extra": "keep",
    }
    merged = unified_record(row, {"base_commit": "c" * 40})
    assert merged["instance_id"] == "i"
    assert merged["messages"] == [{"role": "user", "content": "hi"}]
    assert merged["target_tier"] == "low" and merged["target_tier_id"] == 0
    assert merged["extra"] == "keep"
    assert merged["base_commit"] == "c" * 40
    # materialized 字段同名时覆盖原始字段。
    assert unified_record({"a": 1}, {"a": 2})["a"] == 2


def test_swebench_fields():
    inst = SwebenchInstance(
        instance_id="x",
        repo="django/django",
        base_commit="a" * 40,
        fail_to_pass=("t1", "t2"),
        pass_to_pass=("t3",),
        test_patch="diff",
    )
    assert swebench_fields(inst) == {
        "repo": "django/django",
        "base_commit": "a" * 40,
        "FAIL_TO_PASS": ["t1", "t2"],
        "PASS_TO_PASS": ["t3"],
        "test_patch": "diff",
    }


# ---------------------------------------------------------------- swebench loader


def test_swebench_dataset_and_split_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(DATASET_ENV, raising=False)
    monkeypatch.delenv(SPLIT_ENV, raising=False)
    assert swebench_dataset() == materialize_exec.DEFAULT_SWEBENCH_DATASET
    assert swebench_split() == materialize_exec.DEFAULT_SWEBENCH_SPLIT

    monkeypatch.setenv(DATASET_ENV, "my/dataset")
    monkeypatch.setenv(SPLIT_ENV, "train")
    assert swebench_dataset() == "my/dataset"
    assert swebench_split() == "train"


def test_load_swebench_fields_delegates(monkeypatch: pytest.MonkeyPatch):
    calls: dict = {}

    def fake_materialize(instance_ids, *, dataset, split, install="python -m pip install -e ."):
        calls.update(ids=list(instance_ids), dataset=dataset, split=split)
        return [
            SwebenchInstance(
                instance_id="a",
                repo="r/a",
                base_commit="c" * 40,
                fail_to_pass=("t1", "t2"),
                pass_to_pass=("t3",),
                test_patch="patch",
            )
        ]

    monkeypatch.setattr(materialize_exec, "materialize_swebench_instances", fake_materialize)
    fields = load_swebench_fields(["a"], {"dataset": "D", "split": "S"})
    assert calls == {"ids": ["a"], "dataset": "D", "split": "S"}
    assert fields["a"]["base_commit"] == "c" * 40
    assert fields["a"]["FAIL_TO_PASS"] == ["t1", "t2"]
    assert fields["a"]["PASS_TO_PASS"] == ["t3"]


def test_load_swebench_fields_raises_on_execution_error(monkeypatch: pytest.MonkeyPatch):
    def fake_materialize(instance_ids, *, dataset, split, install="python -m pip install -e ."):
        raise ExecutionError("materialize SWE-bench 需要 pip install datasets")

    monkeypatch.setattr(materialize_exec, "materialize_swebench_instances", fake_materialize)
    with pytest.raises(materialize_exec.MaterializeError, match="datasets"):
        load_swebench_fields(["a"], {})


# ---------------------------------------------------------------- 分派


def test_materialize_fields_bfcl_registered():
    # ⑧b 已把 bfcl 注册进 LOADERS（真实 loader 是 materialize_bfcl.load_bfcl_fields）。
    from materialize_bfcl import load_bfcl_fields

    assert LOADERS["bfcl"] is load_bfcl_fields


def test_materialize_fields_dispatches_bfcl(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(LOADERS, "bfcl", _fake_loader)
    assert materialize_fields("bfcl", ["x"]) == {"x": {"repo": "x/y", "base_commit": "b" * 40}}


def test_materialize_fields_unavailable_when_loader_missing(monkeypatch: pytest.MonkeyPatch):
    # 三套执行型 loader 均已注册；模拟未来某 benchmark 的 loader 缺失仍如实报 unavailable。
    monkeypatch.delitem(LOADERS, "bfcl")
    with pytest.raises(MaterializeUnavailable, match="尚未实现"):
        materialize_fields("bfcl", ["x"])


def test_materialize_fields_unknown_benchmark():
    with pytest.raises(ValueError, match="未知 benchmark"):
        materialize_fields("qmsum", ["x"])


# ---------------------------------------------------------------- 续跑辅助


def test_row_identity_prefers_id():
    assert row_identity({"id": "x_1", "instance_id": "x", "step_index": 1}) == "x_1"
    assert row_identity({"instance_id": "x", "step_index": 2}) == "x:2"


def test_group_by_instance_id_ordered_and_skips_empty():
    records = [
        _row("swebench", "a", 1),
        _row("swebench", "a", 2),
        _row("swebench", "b", 1),
        {"id": "no_iid"},  # 无 instance_id，跳过
    ]
    grouped = group_by_instance_id(records)
    assert list(grouped) == ["a", "b"]
    assert len(grouped["a"]) == 2 and len(grouped["b"]) == 1


def test_read_done_row_ids_tolerates_dirty_lines(tmp_path: Path):
    out = tmp_path / "o.jsonl"
    out.write_text(
        '{"id":"a_1"}\n{"id":"a_2"}\nnot json\n'
        '{"instance_id":"x","step_index":3}\n',
        encoding="utf-8",
    )
    assert read_done_row_ids(out) == {"a_1", "a_2", "x:3"}


def test_read_done_row_ids_missing_file(tmp_path: Path):
    assert read_done_row_ids(tmp_path / "nope.jsonl") == set()


# ---------------------------------------------------------------- 输出路径


def test_output_file_for_env_and_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv(OUT_ENV, raising=False)
    assert output_file_for("swebench", None) == _DEFAULT_OUT_DIR / "swebench.jsonl"

    f = tmp_path / "custom.jsonl"
    monkeypatch.setenv(OUT_ENV, str(f))
    assert output_file_for("swebench", None) == f

    d = tmp_path / "outdir"
    monkeypatch.setenv(OUT_ENV, str(d))
    assert output_file_for("swebench", None) == d / "swebench.jsonl"

    # --out 显式参数覆盖环境变量。
    f2 = tmp_path / "arg.jsonl"
    assert output_file_for("swebench", str(f2)) == f2


def test_output_paths_unified_across_loaders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """三套 loader 默认落盘目录/en var 一致（item 2 代码侧）。"""
    from materialize_bfcl import default_output_path as bfcl_default
    from materialize_pinchbench import default_output_path as pinch_default

    monkeypatch.delenv(OUT_ENV, raising=False)
    assert output_file_for("bfcl", None) == _DEFAULT_OUT_DIR / "bfcl.jsonl"
    assert bfcl_default() == _DEFAULT_OUT_DIR / "bfcl.jsonl"
    assert pinch_default() == _DEFAULT_OUT_DIR / "pinchbench.jsonl"

    d = tmp_path / "outdir"
    monkeypatch.setenv(OUT_ENV, str(d))
    assert bfcl_default() == d / "bfcl.jsonl"
    assert pinch_default() == d / "pinchbench.jsonl"


# ---------------------------------------------------------------- 编排（注入 fake loader）


def test_materialize_benchmark_writes_and_merges(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    records = [_row("swebench", "a", 1), _row("swebench", "a", 2), _row("swebench", "b", 1)]
    out = tmp_path / "swebench.jsonl"
    r = materialize_benchmark("swebench", records, limit=None, out_path=out)

    assert isinstance(r, BenchmarkResult)
    assert r.materialized == 2 and r.written_rows == 3
    assert r.failed == "" and r.unavailable == ""

    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert all("base_commit" in row for row in lines)  # materialized 字段合并
    assert all("target_tier" in row and "messages" in row for row in lines)  # gold tier/messages 保留
    assert {row["instance_id"] for row in lines} == {"a", "b"}


def test_materialize_benchmark_resume_skips_done(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    records = [_row("swebench", "a", 1), _row("swebench", "a", 2), _row("swebench", "b", 1)]
    out = tmp_path / "swebench.jsonl"

    materialize_benchmark("swebench", records, limit=None, out_path=out)
    r2 = materialize_benchmark("swebench", records, limit=None, out_path=out)

    assert r2.already_done == 2 and r2.selected == 0 and r2.written_rows == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3  # 无重复行


def test_materialize_benchmark_limit_resumes_next(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    records = [
        _row("swebench", "a", 1),
        _row("swebench", "a", 2),
        _row("swebench", "b", 1),
        _row("swebench", "c", 1),
    ]
    out = tmp_path / "swebench.jsonl"

    r1 = materialize_benchmark("swebench", records, limit=1, out_path=out)
    assert r1.materialized == 1 and r1.written_rows == 2  # 选中 a（2 行）

    r2 = materialize_benchmark("swebench", records, limit=1, out_path=out)
    assert r2.already_done == 1  # 跳过 a
    assert r2.selected == 1 and r2.materialized == 1 and r2.written_rows == 1  # 选 b（1 行）

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert {row["instance_id"] for row in rows} == {"a", "b"}


def test_materialize_benchmark_partial_resume_completes_missing_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    records = [_row("swebench", "a", 1), _row("swebench", "a", 2), _row("swebench", "a", 3)]
    out = tmp_path / "swebench.jsonl"
    # 模拟上次运行写到 a 的 step_1 就中断（step_2/3 未写）。
    partial = unified_record(_row("swebench", "a", 1), {"base_commit": "b" * 40})
    out.write_text(json.dumps(partial, ensure_ascii=False) + "\n", encoding="utf-8")

    r = materialize_benchmark("swebench", records, limit=1, out_path=out)
    assert r.selected == 1 and r.materialized == 1
    assert r.written_rows == 2  # 只补写缺失的 step_2/3，不重写 step_1

    ids = [json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()]
    assert ids == ["swebench_a_step_1", "swebench_a_step_2", "swebench_a_step_3"]


def test_materialize_benchmark_loader_failure_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    def failing(instance_ids, opts=None):
        raise RuntimeError("network down")

    monkeypatch.setitem(LOADERS, "swebench", failing)
    out = tmp_path / "swebench.jsonl"
    r = materialize_benchmark("swebench", [_row("swebench", "a", 1)], limit=None, out_path=out)

    assert r.failed == "network down"
    assert r.written_rows == 0
    assert not out.exists()  # 失败不落任何伪造行


def test_materialize_benchmark_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # 模拟某执行型 benchmark 的 loader 未注册：如实记 unavailable，不视为失败、不落盘。
    monkeypatch.delitem(LOADERS, "bfcl")
    out = tmp_path / "bfcl.jsonl"
    r = materialize_benchmark("bfcl", [_row("bfcl", "a", 1)], limit=None, out_path=out)
    assert r.unavailable != "" and r.failed == ""
    assert not out.exists()


def test_materialize_benchmark_missing_instance_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    def partial(instance_ids, opts=None):
        return {iid: {"base_commit": "b" * 40} for iid in instance_ids if iid != "b"}

    monkeypatch.setitem(LOADERS, "swebench", partial)
    records = [_row("swebench", "a", 1), _row("swebench", "b", 1)]
    out = tmp_path / "swebench.jsonl"
    r = materialize_benchmark("swebench", records, limit=None, out_path=out)

    assert r.missing == ["b"]
    assert r.failed != "" and "缺实例" in r.failed
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [row["instance_id"] for row in rows] == ["a"]


# ---------------------------------------------------------------- CLI


def test_main_swebench_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    monkeypatch.setattr(
        materialize_exec,
        "iter_question_bank",
        lambda benchmark=None, data_dir=None: iter(
            [_row("swebench", "a", 1), _row("swebench", "a", 2), _row("swebench", "b", 1)]
        ),
    )
    out = tmp_path / "o.jsonl"
    rc = materialize_exec._main(["--benchmark", "swebench", "--limit", "1", "--out", str(out)])
    assert rc == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2  # a 的 2 行


def test_main_returns_1_on_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def failing(instance_ids, opts=None):
        raise RuntimeError("boom")

    monkeypatch.setitem(LOADERS, "swebench", failing)
    monkeypatch.setattr(
        materialize_exec,
        "iter_question_bank",
        lambda benchmark=None, data_dir=None: iter([_row("swebench", "a", 1)]),
    )
    rc = materialize_exec._main(["--benchmark", "swebench", "--out", str(tmp_path / "o.jsonl")])
    assert rc == 1


def test_main_all_runs_each_independently(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(LOADERS, "swebench", _fake_loader)
    monkeypatch.setitem(LOADERS, "bfcl", _fake_loader)  # ⑧b 已注册
    monkeypatch.setitem(LOADERS, "pinchbench", _fake_loader)  # ⑧c 已注册
    monkeypatch.setattr(
        materialize_exec,
        "iter_question_bank",
        lambda benchmark=None, data_dir=None: iter([_row(benchmark, "a", 1)]),
    )
    outdir = tmp_path / "outdir"
    rc = materialize_exec._main(["--benchmark", "all", "--limit", "1", "--out", str(outdir)])
    assert rc == 0  # 三套 loader 各自成功
    for expected in ("swebench.jsonl", "bfcl.jsonl", "pinchbench.jsonl"):
        assert (outdir / expected).is_file()
        assert len((outdir / expected).read_text(encoding="utf-8").splitlines()) == 1
