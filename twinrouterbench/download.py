"""TwinRouterBench 数据下载与校验（幂等）。

数据源：
- 静态轨道 ``question_bank.jsonl``（970 条 prefix + gold tier）：
  Hugging Face ``Amorph/TwinRouterBench``。
- 动态轨道 ``dynamic_heldout100_ids.txt``（100 SWE-bench case：18 astropy + 82 django）：
  GitHub ``CommonstackAI/TwinRouterBench``，固定到指定 commit 以保证可复现。

数据落在仓库外缓存目录（见 :mod:`twinrouterbench.paths`），不进 git。

幂等语义：目标文件已存在且 SHA-256 与行数双重校验通过时直接跳过；
否则下载到临时文件、校验通过后原子替换，失败即删除临时文件，绝不留下损坏文件。

用法：``python -m twinrouterbench [--data-dir 路径]``（等价于
``python -m twinrouterbench.download``）。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .paths import (
    DYNAMIC_IDS_NAME,
    EXPECTED_DYNAMIC_CASES,
    EXPECTED_TOTAL_PREFIX,
    QUESTION_BANK_NAME,
    default_data_dir,
    dynamic_ids_path,
    question_bank_path,
)

# ---- 静态轨道（Hugging Face）----

HF_REPO = "Amorph/TwinRouterBench"
HF_ENDPOINT_DEFAULT = "https://huggingface.co"
# question_bank.jsonl 内容的 SHA-256（Hugging Face LFS oid），970 行。
QUESTION_BANK_SHA256 = "7e2870b5e2e5c801f6444c05a4311c9c9010e965016f6938f0bb5abc226252d0"

# ---- 动态轨道（GitHub 固定 commit）----

DYNAMIC_REPO = "CommonstackAI/TwinRouterBench"
DYNAMIC_COMMIT = "78321f68e4cd1d23640a10fafcc9fd195fa4ac73"
# dynamic_heldout100_ids.txt 内容的 SHA-256，100 行（18 astropy + 82 django）。
DYNAMIC_SHA256 = "d6f221b4cfaad9a42bc04cedcf75ec58e5dbb9bb809cdb11b0033bc95dba5463"

_USER_AGENT = "agentrouter-twinrouterbench-download"


def _question_bank_url() -> str:
    """静态 question_bank.jsonl 的下载地址。

    网络受限环境可设 ``HF_ENDPOINT=https://hf-mirror.com`` 走镜像。
    """
    endpoint = os.environ.get("HF_ENDPOINT", HF_ENDPOINT_DEFAULT).rstrip("/")
    return f"{endpoint}/datasets/{HF_REPO}/resolve/main/{QUESTION_BANK_NAME}"


def _dynamic_url() -> str:
    """动态 100 case 清单的下载地址（固定 commit）。"""
    return (
        f"https://raw.githubusercontent.com/{DYNAMIC_REPO}/{DYNAMIC_COMMIT}"
        f"/data/dynamic/{DYNAMIC_IDS_NAME}"
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nonblank_line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def verify_file(path: Path, *, sha256: str, lines: int) -> tuple[bool, str]:
    """校验单个文件：存在性 + SHA-256 + 非空行数。

    返回 ``(ok, detail)``；``detail`` 为 "ok" 或失败原因。
    """
    if not path.is_file():
        return False, f"{path} 不存在"
    actual_sha = _sha256(path)
    if actual_sha != sha256:
        return False, (
            f"{path} SHA-256 不匹配：期望 {sha256[:16]}…，实际 {actual_sha[:16]}…"
        )
    actual_lines = _nonblank_line_count(path)
    if actual_lines != lines:
        return False, f"{path} 行数不匹配：期望 {lines}，实际 {actual_lines}"
    return True, "ok"


def _download_to_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
    except urllib.error.URLError as exc:  # 网络/HTTP 错误，保留清晰原因
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"下载失败：{url}\n原因：{exc}") from exc
    os.replace(tmp, dest)


def _download_one(
    url: str,
    dest: Path,
    *,
    sha256: str,
    lines: int,
    label: str,
) -> str:
    """下载并校验单个文件；已存在且校验通过则跳过。

    返回 ``"downloaded"`` 或 ``"skipped"``。
    """
    if dest.is_file():
        ok, _ = verify_file(dest, sha256=sha256, lines=lines)
        if ok:
            return "skipped"
    _download_to_file(url, dest)
    ok, detail = verify_file(dest, sha256=sha256, lines=lines)
    if not ok:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"{label} 校验失败：{detail}")
    return "downloaded"


def download_all(data_dir: Path | str | None = None) -> dict:
    """下载静态 + 动态数据并校验，幂等。

    返回摘要字典，含 ``data_dir`` 与每个文件的下载结果（downloaded/skipped）。
    """
    root = Path(data_dir) if data_dir else default_data_dir()
    results = {
        "data_dir": str(root),
        "question_bank": _download_one(
            _question_bank_url(),
            question_bank_path(root),
            sha256=QUESTION_BANK_SHA256,
            lines=EXPECTED_TOTAL_PREFIX,
            label="question_bank.jsonl",
        ),
        "dynamic_ids": _download_one(
            _dynamic_url(),
            dynamic_ids_path(root),
            sha256=DYNAMIC_SHA256,
            lines=EXPECTED_DYNAMIC_CASES,
            label="dynamic_heldout100_ids.txt",
        ),
    }
    return results


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m twinrouterbench",
        description="下载 TwinRouterBench 静态 + 动态数据到仓库外缓存目录（幂等）。",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=f"数据目录（默认 {default_data_dir()}，或环境变量 TWINROUTER_BENCH_DIR）。",
    )
    args = parser.parse_args(argv)

    try:
        results = download_all(args.data_dir)
    except (RuntimeError, OSError) as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        return 1

    print(f"数据目录：{results['data_dir']}")
    for key, label in (
        ("question_bank", "静态 question_bank.jsonl（970 条 prefix + gold tier）"),
        ("dynamic_ids", "动态 100 SWE-bench case（18 astropy + 82 django）"),
    ):
        state = results[key]
        print(f"  - {label}：{'已是最新，跳过' if state == 'skipped' else '已下载并校验通过'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(_main())