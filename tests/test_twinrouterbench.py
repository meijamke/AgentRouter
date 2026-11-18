"""TwinRouterBench 下载脚本与加载器的单测（无网络，使用临时数据目录）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from twinrouterbench import (
    EXPECTED_DYNAMIC_CASES,
    EXPECTED_TOTAL_PREFIX,
    WORKLOADS,
    default_data_dir,
    get_gold_tier,
    get_prefix,
    list_dynamic_cases,
    list_workloads,
    load_dynamic_case_ids,
    load_question_bank,
    records_by_workload,
    total_prefix_count,
    workload_display_name,
)
from twinrouterbench.download import verify_file
from twinrouterbench.paths import dynamic_ids_path, question_bank_path


def _row(workload: str, idx: int, tier: str, tier_id: int) -> dict:
    return {
        "id": f"{workload}_case_{idx}",
        "benchmark": workload,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"prefix {idx}"},
        ],
        "target_tier": tier,
        "target_tier_id": tier_id,
        "step_index": 1,
        "total_steps": 1,
    }


# 模拟真实分布的缩小版：每 workload 条数不定，但加总逻辑要正确。
_SYNTHETIC_COUNTS = {"swebench": 3, "bfcl": 2, "mtrag": 2, "qmsum": 1, "pinchbench": 1}


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    static = tmp_path / "static"
    dynamic = tmp_path / "dynamic"
    static.mkdir()
    dynamic.mkdir()

    rows: list[dict] = []
    for workload, n in _SYNTHETIC_COUNTS.items():
        for i in range(n):
            rows.append(_row(workload, i, "low", 0))
    # 给 swebench 换一个 high tier，覆盖 tier 读取路径。
    rows[-1]["target_tier"] = "high"
    rows[-1]["target_tier_id"] = 3

    with (static / "question_bank.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ids = [
        "astropy__astropy-13236",
        "astropy__astropy-7166",
        "django__django-11095",
        "django__django-11138",
        "django__django-11141",
    ]
    (dynamic / "dynamic_heldout100_ids.txt").write_text(
        "\n".join(ids) + "\n", encoding="utf-8"
    )
    return tmp_path


def test_default_data_dir_env_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TWINROUTER_BENCH_DIR", "/custom/data")
    assert default_data_dir() == Path("/custom/data")


def test_default_data_dir_falls_back_to_home_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TWINROUTER_BENCH_DIR", raising=False)
    assert default_data_dir() == Path.home() / ".cache" / "agentrouter" / "twinrouterbench"


def test_verify_file_checksum_and_lines(tmp_path: Path):
    path = tmp_path / "sample.txt"
    # 用字节写入，避免 Windows 文本模式把 \n 转成 \r\n 导致哈希对不上。
    path.write_bytes(b"a\nb\nc\n")
    sha = hashlib.sha256(b"a\nb\nc\n").hexdigest()

    ok, detail = verify_file(path, sha256=sha, lines=3)
    assert (ok, detail) == (True, "ok")

    ok, detail = verify_file(path, sha256=sha, lines=4)
    assert not ok and "行数不匹配" in detail

    ok, detail = verify_file(path, sha256="0" * 64, lines=3)
    assert not ok and "SHA-256 不匹配" in detail

    ok, detail = verify_file(tmp_path / "missing.txt", sha256=sha, lines=3)
    assert not ok and "不存在" in detail


def test_load_question_bank_and_workloads(data_dir: Path):
    rows = load_question_bank(data_dir=data_dir)
    assert len(rows) == sum(_SYNTHETIC_COUNTS.values())

    counts = list_workloads(data_dir=data_dir)
    assert set(counts) == set(WORKLOADS)
    assert counts == _SYNTHETIC_COUNTS
    # 各 workload prefix 加总口径（真实数据应为 970）。
    assert total_prefix_count(data_dir=data_dir) == sum(_SYNTHETIC_COUNTS.values())
    assert EXPECTED_TOTAL_PREFIX == 970


def test_get_prefix_and_gold_tier(data_dir: Path):
    rows = load_question_bank(data_dir=data_dir)
    first = rows[0]
    assert get_prefix(first) == [{"role": "system", "content": "sys"},
                                 {"role": "user", "content": "prefix 0"}]
    label, tier_id = get_gold_tier(first)
    assert label == "low" and tier_id == 0

    # 最后一条 swebench 被替换为 high / 3。
    assert get_gold_tier(rows[-1]) == ("high", 3)


def test_records_by_workload(data_dir: Path):
    swe = records_by_workload("swebench", data_dir=data_dir)
    assert len(swe) == _SYNTHETIC_COUNTS["swebench"]
    assert all(r["benchmark"] == "swebench" for r in swe)

    with pytest.raises(ValueError):
        records_by_workload("nope", data_dir=data_dir)


def test_workload_display_name():
    assert workload_display_name("swebench") == "SWE-bench"
    assert workload_display_name("mtrag") == "mtRAG"
    with pytest.raises(ValueError):
        workload_display_name("unknown")


def test_dynamic_cases_listable(data_dir: Path):
    ids = load_dynamic_case_ids(data_dir=data_dir)
    assert len(ids) == 5

    grouped = list_dynamic_cases(data_dir=data_dir)
    assert list(grouped) == ["astropy", "django"]
    assert len(grouped["astropy"]) == 2
    assert len(grouped["django"]) == 3
    assert EXPECTED_DYNAMIC_CASES == 100


def test_missing_data_hint(tmp_path: Path):
    # 空目录下没有数据文件，应抛带提示的 FileNotFoundError。
    with pytest.raises(FileNotFoundError, match="python -m twinrouterbench"):
        load_question_bank(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m twinrouterbench"):
        load_dynamic_case_ids(data_dir=tmp_path)