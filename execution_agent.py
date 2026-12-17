"""执行型 workload 的本地「真执行」判分（docs/M1-详细设计.md §10 工单④b）。

用本机 Python 复刻官方 evaluator 的执行与判定逻辑，替代 Docker / OpenClaw：

=========================  ========================================================  ==================
workload                  官方口径复刻                                                       依赖
=========================  ========================================================  ==================
SWE-bench Verified         官方 resolved 谓词（FAIL_TO_PASS 全过 且 PASS_TO_PASS 无回归），      git + venv + pytest
                           本地 git clone@base_commit → git apply candidate patch → per-repo   （无 Docker）
                           venv 装依赖 → pytest 跑 FAIL_TO_PASS/PASS_TO_PASS
BFCL                       bfcl-eval 官方状态机执行 + multi_turn_checker /                       bfcl-eval（纯 Python）
                           multi_turn_irrelevance_checker 比对 tool_calls
PinchBench                 Python 复刻 skill 步骤执行 + 官方 grader 阈值                          judge 模型 + skill GT
=========================  ========================================================  ==================

与 ``evaluator.py`` 的分工：``evaluator.py`` 按 workload 分派，mtRAG/QMSum 走
open-ended LLM judge（已实现），三个执行型 workload 转交本模块。本模块**只做真执行**，
跑不动的明确返回 ``correct=None`` + 原因（缺数据 / 缺 bfcl-eval / 缺判分模型），
**严禁 mock / 伪造 correct**（AGENTS.md 红线）。

安全边界（本工单约定，对应 docs/code-review.md C2）：
- 所有外部命令用 ``subprocess`` + **参数列表**执行，绝不 ``shell=True``；
- git 只 clone/checkout **已知 pin 的 base commit**，拒绝对非完整 commit 哈希操作；
- install 命令走严格 allowlist 解析（只认 ``python -m pip install ...`` 等已知形态），不执行任意 shell；
- 每个 subprocess 都带 ``timeout``；测试命令失败/超时如实落结果；
- **密钥剥离**：venv/install/pytest 子进程环境剥掉 ``*API_KEY*``/``*SECRET*``/``*TOKEN*`` 等凭据键；
- **禁网（尽力而为）**：venv/pytest 子进程把代理指向不可达本地地址，阻断走代理的外发
  （非代理直连 socket 仍可穿透，完整隔离需容器/受限账号，本工单不追求完整容器化）；
- **可执行入口拦截**：不受信 candidate patch 若触碰 ``setup.py``/``pyproject.toml``/
  ``conftest.py``/``pytest.ini``/``tox.ini``/``sitecustomize.py``/``.pth`` 等入口，默认拒绝自动
  执行并要求人工确认（显式 ``confirm_unsafe=True`` 才放行）。

用法：
- 本地跑一条 swebench 链路：``python -m execution_agent swebench run <instance_id> <patch-or->``
- 断点续跑/批量交给 operator（AGENTS.md §7），本模块只管「跑通一条链路 + 单测」。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------- 判定结果


@dataclass(frozen=True, slots=True)
class ExecutionVerdict:
    """单个执行型前缀的判定结果。

    - ``correct`` 为 bool：真执行得出的结论（如 swebench 的 resolved）；
    - ``correct`` 为 ``None``：本机**跑不了**（缺 materialized 数据 / 缺 bfcl-eval /
      缺判分模型 / 解析失败），``reason`` 给出原因，``evidence`` 给最小可运行路径。
    """

    correct: bool | None
    method: str
    reason: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- 结构化输出解析（前置）

_DIFF_HEADER = re.compile(r"^diff --git ", re.MULTILINE)
_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.MULTILINE)
_SRC_FILE_HEADER = re.compile(r"^--- a/\S+", re.MULTILINE)
_DST_FILE_HEADER = re.compile(r"^\+\+\+ b/\S+", re.MULTILINE)
# 只锚定 diff 专属标记，避免把正文里的 ``---`` 水平线 / ``@@`` 误当 diff 起点。
_DIFF_START = re.compile(r"^diff --git |^--- a/|^\+\+\+ b/|^@@ ", re.MULTILINE)


def strip_code_fences(text: str) -> str:
    """去掉 Markdown 代码围栏；有围栏时优先返回含 diff 的块（否则原样返回）。"""
    content = (text or "").replace("\r\n", "\n")
    blocks = re.split(r"```[^\n]*\n", content)
    diff_blocks = [b for b in blocks if _HUNK_HEADER.search(b) or _DIFF_HEADER.search(b)]
    if diff_blocks:
        return diff_blocks[-1].strip("\n")
    return content.strip()


def extract_unified_diff(text: str) -> str | None:
    """从模型输出抽取 unified diff；不含 hunk 的文本返回 ``None``（校验不过就回喂重试）。"""
    content = strip_code_fences(text)
    if not content:
        return None
    m = _DIFF_START.search(content)
    if m is None:
        return None
    patch = content[m.start():].strip()
    ok, _ = validate_unified_diff(patch)
    return patch if ok else None


def validate_unified_diff(patch: str) -> tuple[bool, str]:
    """校验 candidate patch 是能交给 ``git apply`` 的 unified diff。

    要求：至少一个 ``@@`` hunk，且有文件头（``diff --git`` 或 ``--- a/… +++ b/…``）。
    """
    content = (patch or "").replace("\r\n", "\n").strip()
    if not content:
        return False, "空 patch"
    has_hunk = _HUNK_HEADER.search(content) is not None
    has_diff = _DIFF_HEADER.search(content) is not None
    has_src_dst = _SRC_FILE_HEADER.search(content) is not None and _DST_FILE_HEADER.search(content) is not None
    if not has_hunk:
        return False, "patch 缺 @@ hunk，不是 unified diff"
    if not (has_diff or has_src_dst):
        return False, "patch 缺文件头（diff --git 或 --- a/… +++ b/…）"
    return True, "ok"


# candidate patch（不受信）不允许触碰的「可执行入口」：pip 构建钩子 / pytest 钩子 / Python
# 启动自动导入 / 安装脚本 / .pth（site-packages 导入时执行）。只要 diff 改到任一文件，
# 默认拒绝自动执行（C2 安全边界，见 docs/code-review.md §1 C2）。
_EXECUTABLE_ENTRYPOINT_BASENAMES = frozenset(
    {
        "setup.py",  # pip install -e . 的构建钩子，会执行
        "setup.cfg",  # 可含 [tool:pytest.ini_options]，声明 pytest 插件
        "pyproject.toml",  # build-system backend 会执行 + [tool.pytest.ini_options]
        "conftest.py",  # pytest 收集期本地 hook，会执行
        "pytest.ini",  # pytest 配置/插件入口
        "tox.ini",  # [pytest] 配置/插件 + 可声明任意命令
        "sitecustomize.py",  # 解释器启动自动导入
        "usercustomize.py",  # 解释器启动自动导入
    }
)

# 后缀形态的可执行入口（``*.pth`` 在 site-packages 导入时会被执行）。
_EXECUTABLE_ENTRYPOINT_SUFFIXES = (".pth",)


def patch_file_paths(patch: str) -> list[str]:
    """从 unified diff 提取所有被触碰的文件路径（去重、保持出现顺序）。

    覆盖三种文件头：``diff --git a/<p> b/<p>``、``--- a/<p>``、``+++ b/<p>``；
    ``/dev/null``（新增/删除）不计入。unified diff 路径不含空格（git 用引号转义，这里
    不解析带空格的路径）。
    """
    text = (patch or "").replace("\r\n", "\n")
    paths: list[str] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        p = p.strip()
        if p and p != "/dev/null" and p not in seen:
            seen.add(p)
            paths.append(p)

    for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)", text, re.MULTILINE):
        add(m.group(1))
        add(m.group(2))
    # 无 ``diff --git`` 头的裸 ``--- a/… +++ b/…`` 兜底。
    for m in re.finditer(r"^--- a/(\S+)", text, re.MULTILINE):
        add(m.group(1))
    for m in re.finditer(r"^\+\+\+ b/(\S+)", text, re.MULTILINE):
        add(m.group(1))
    return paths


def touched_executable_entrypoints(paths: Sequence[str]) -> list[str]:
    """返回 ``paths`` 里命中的可执行入口（排序去重）。空列表 = 不触碰入口。"""
    hit: set[str] = set()
    for raw in paths:
        p = (raw or "").strip().strip("/")
        if not p:
            continue
        if p.rsplit("/", 1)[-1] in _EXECUTABLE_ENTRYPOINT_BASENAMES:
            hit.add(p)
        elif p.endswith(_EXECUTABLE_ENTRYPOINT_SUFFIXES):
            hit.add(p)
    return sorted(hit)


# ---------------------------------------------------------------- 子进程沙箱

class ExecutionError(RuntimeError):
    """本地执行失败（clone/apply/install/test 的运行时错误），带结构化原因。"""


# 各步骤的超时/输出上限常量（秒，集中口径，code-review e4）。clone/浅拉取的较长硬超时
# 单独见 GIT_CLONE_TIMEOUT_S（下方 git clone 镜像段）；这里覆盖 git 轻操作 / venv / pytest /
# 单条 swebench 整体链路。
GIT_VERSION_TIMEOUT_S = 15.0        # git --version 探活
GIT_OP_TIMEOUT_S = 60.0             # git init / remote add / config 等轻操作
GIT_CHECKOUT_TIMEOUT_S = 300.0      # 浅拉取后 checkout 单个 base_commit
GIT_APPLY_TIMEOUT_S = 120.0         # git apply --check / apply
VENV_CREATE_TIMEOUT_S = 300.0       # python -m venv
PYTEST_VERSION_TIMEOUT_S = 120.0    # pytest --version 探活
SWEBENCH_RUN_TIMEOUT_S = 1800.0     # 单条 swebench 链路整体超时
CMD_MAX_OUTPUT_DEFAULT = 4000       # _run_cmd 默认 stdout/stderr 上限（保留末尾）
DJANGO_LOG_MAX_OUTPUT = 8_000_000   # django 整模块测试日志（需保留前部，调大到近无损）


def _run_cmd(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout: float,
    env: Mapping[str, str] | None = None,
    max_output: int = CMD_MAX_OUTPUT_DEFAULT,
) -> dict[str, Any]:
    """用参数列表跑一个外部命令，**绝不走 shell**；捕获输出并带上限。

    返回 ``{exit, stdout, stderr, timed_out}``；stdout/stderr 各截断到 ``max_output``
    字符以免把日志塞爆 verdicts——截断**保留末尾**（``[-max_output:]``，丢弃前部）；
    需要保留日志前部（如 django 整模块日志解析）的调用方调大 ``max_output``。超时/找不到
    命令统一抛 :class:`ExecutionError`。
    """
    try:
        proc = subprocess.run(
            [str(a) for a in args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=dict(env) if env is not None else None,
        )
    except FileNotFoundError as exc:
        raise ExecutionError(f"未找到命令：{args[0]!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ExecutionError(f"命令超时（>{timeout:.0f}s）：{' '.join(args)}") from exc
    return {
        "exit": proc.returncode,
        "stdout": (proc.stdout or "")[-max_output:],
        "stderr": (proc.stderr or "")[-max_output:],
        "timed_out": False,
    }


# 子进程环境里要剥离的凭据键（大小写不敏感，子串匹配）。candidate patch 是不受信 diff，
# venv/install/pytest 在污染工作树上运行，绝不能继承宿主环境里的 API key / secret / token。
_SECRET_ENV_HINTS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "ACCESS_KEY",
)

# 禁网（尽力而为）时指向的不可达本地代理：走代理的 HTTP(S) 外发都会连不上。
_NETWORK_DEAD_PROXY = "http://127.0.0.1:9/"

# 会携带代理（可能内嵌 user:pass 凭据）的环境键；禁网时一并覆盖/清空。
_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "SOCKS_PROXY",
    "NO_PROXY",
)


def sanitize_exec_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """返回剥掉凭据键后的子进程环境（键大小写不敏感）。

    不修改 ``os.environ``，只返回给 ``subprocess`` 用的副本；``base=None`` 时以当前
    环境为底。仅按**键名**剥离，不打印/不拷贝键值（密钥绝不进日志或 evidence）。
    """
    env = dict(base if base is not None else os.environ)
    for key in list(env):
        up = key.upper()
        if any(hint in up for hint in _SECRET_ENV_HINTS):
            env.pop(key, None)
    return env


def exec_subprocess_env(*, network: bool) -> dict[str, str]:
    """构造不受信代码执行子进程（venv/install/pytest）的环境。

    - 一律剥掉凭据键（``sanitize_exec_env``）；
    - ``network=False`` 时把代理指向不可达本地地址并清空 ``NO_PROXY``，尽力阻断走代理
      的外发（venv 创建、pytest 跑测试用）；pip install 因要拉依赖，用 ``network=True``。
    """
    env = sanitize_exec_env()
    if not network:
        for key in _PROXY_ENV_KEYS:
            env[key.upper()] = _NETWORK_DEAD_PROXY
            env[key.lower()] = _NETWORK_DEAD_PROXY
        env["NO_PROXY"] = ""
        env["no_proxy"] = ""
    return env


def _ensure_git() -> str:
    """确认 git 可用并返回其路径（无 git → 明确报错）。"""
    git = os.environ.get("AGENTROUTER_GIT_BIN", "git")
    try:
        result = _run_cmd([git, "--version"], timeout=GIT_VERSION_TIMEOUT_S)
    except ExecutionError as exc:
        raise ExecutionError(f"git 不可用：{exc}") from exc
    if result["exit"] != 0:
        raise ExecutionError(f"git --version 失败：{result['stderr'][:200]}")
    return git


# ---------------------------------------------------------------- git clone 镜像 + 重试

# clone 候选（{repo} 占位）：镜像在前、原站 github.com 最后回退。worker 实测（2026-12-04，
# 真 git clone django 仓库）：
#   - gitclone.com：info/refs 超时，不可用；
#   - ghfast.top：info/refs 返回 200，但真 git clone 挂死（0 数据），已移除；
#   - gh-proxy.com：clone 成功（~16s shallow）；
#   - github.com：clone 成功，但网络时好时坏（Connection reset），作最后回退。
GIT_CLONE_MIRRORS: tuple[str, ...] = (
    "https://gh-proxy.com/https://github.com/{repo}",
    "https://github.com/{repo}",
)

# 每个候选 URL 的网络类错误重试次数（镜像失败回退下一个候选，最后回退原站）。
GIT_CLONE_ATTEMPTS = 3

# 单次 fetch 的硬超时（秒）：网络挂死（连接建立但不回数据）不会走错误关键字，只能靠超时兜底，
# 超时按「网络类错误」重试下一个候选。浅拉取单个 base_commit 传输量小（几十 MB），健康连接
# 10~30s 内完成，180s 足够大仓库，也避免挂死拖太久不换候选。
GIT_CLONE_TIMEOUT_S = 180

# 判定「网络类错误」的 git 报错关键字（小写匹配），这类错误才重试 / 换镜像；
# 非网络错误（如 repo 不存在 404、鉴权 403）不重试，直接换下一个候选。
_NETWORK_ERROR_HINTS = (
    "connection reset",
    "could not connect",
    "failed to connect",
    "recv failure",
    "timed out",
    "operation timed out",
    "could not resolve host",
    "unable to access",
    "early eof",
    "remote end hung up",
    "the requested url returned error: 5",
)


def _is_network_error(text: str) -> bool:
    """git 报错是否网络类（据此决定重试 / 换镜像，而非把非网络错误当网络抖动静默吞掉）。"""
    low = (text or "").lower()
    return any(hint in low for hint in _NETWORK_ERROR_HINTS)


def _candidate_clone_urls(repo: str) -> list[str]:
    """owner/name → 候选 clone URL 列表（镜像在前，原站 github.com 最后回退）。

    可经 ``AGENTROUTER_GIT_MIRRORS`` 环境变量覆盖（逗号分隔，含 ``{repo}`` 占位），
    供 operator 按自身网络动态调顺序。
    """
    env = os.environ.get("AGENTROUTER_GIT_MIRRORS")
    templates = tuple(t.strip() for t in env.split(",") if t.strip()) if env else GIT_CLONE_MIRRORS
    return [t.format(repo=repo) for t in templates]


def _rmtree(path: Path) -> None:
    """删除失败 clone 留下的半成品目录（重试前必须清空，否则 git clone 报 already exists）。"""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _is_retryable_clone_error(text: str) -> bool:
    """clone/fetch 失败是否按「网络/超时」重试（换镜像/退避），而非非网络错误直接放弃该候选。

    网络挂死（连接建立但不回数据）不会落到错误关键字，只能靠 subprocess 超时兜底，其报错
    文本是中文「命令超时」——所以这里把超时也归入可重试。
    """
    low = (text or "").lower()
    return _is_network_error(text) or "超时" in text or "timed out" in low or "timeout" in low


# ---------------------------------------------------------------- SWE-bench 本地执行

@dataclass(frozen=True, slots=True)
class SwebenchInstance:
    """materialize 出的 SWE-bench 实例（SWE-bench_Verified 行 + 安装命令）。"""

    instance_id: str
    repo: str
    base_commit: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    test_patch: str = ""
    install: str = "python -m pip install -e ."

    @classmethod
    def from_row(cls, row: Mapping[str, Any], *, install: str = "python -m pip install -e .") -> "SwebenchInstance":
        return cls(
            instance_id=str(row["instance_id"]),
            repo=str(row["repo"]),
            base_commit=str(row["base_commit"]),
            fail_to_pass=tuple(sorted(_parse_test_list(row.get("FAIL_TO_PASS")))),
            pass_to_pass=tuple(sorted(_parse_test_list(row.get("PASS_TO_PASS")))),
            test_patch=str(row.get("test_patch") or ""),
            install=install,
        )


def _parse_test_list(value: Any) -> list[str]:
    """FAIL_TO_PASS / PASS_TO_PASS 在数据集里是 JSON 字符串列表，兼容已解析的 list。"""
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        raise ValueError(f"非法测试列表：{value!r}")
    if not isinstance(parsed, list):
        raise ValueError(f"测试列表应为 JSON 数组：{value!r}")
    return [str(x) for x in parsed]


# ---------------------------------------------------------------- django 测试指令（复刻官方 get_test_directives）

_DJANGO_NON_TEST_EXTS = (
    ".json", ".png", ".csv", ".txt", ".md", ".yml", ".yaml", ".toml", ".jpg", ".jpeg",
)


def _django_module_directives(test_patch: str) -> list[str]:
    """复刻官方 ``get_test_directives`` 的 django 分支：从 test_patch 捞要跑的测试模块。

    django 的 F2P/P2P 是 ``test_method (module.path.Class)`` 形态，不能直接喂 pytest；
    官方做法是解析 test_patch 里 ``diff --git a/… b/<path>``，去掉 ``tests/`` 前缀、
    ``.py`` 后缀、把 ``/`` 换成 ``.``，得到模块指令（如 ``model_forms.tests``），再交给
    ``tests/runtests.py`` 跑整个模块。
    """
    directives: list[str] = []
    text = (test_patch or "").replace("\r\n", "\n")
    for m in re.finditer(r"^diff --git a/.* b/(.+)$", text, re.MULTILINE):
        d = m.group(1)
        if any(d.endswith(ext) for ext in _DJANGO_NON_TEST_EXTS):
            continue
        if d.endswith(".py"):
            d = d[:-3]
        if d.startswith("tests/"):
            d = d[len("tests/"):]
        d = d.replace("/", ".")
        if d and d not in directives:
            directives.append(d)
    return directives


def _parse_django_log(log: str) -> dict[str, str]:
    """解析 django unittest runner 输出到 ``{label: passed|failed|error|skipped}``。

    复刻官方 swebench ``parse_log_django`` 的口径，并补齐一处官方漏判：带 docstring 的
    用例，unittest ``--verbosity 2`` 会先打一行方法名（``test_foo (module.Class)``，无状态），
    紧接着用 docstring 首行打结果行（``Docstring ... ok``）。官方只取结果行 → docstring 作
    key，而 F2P/P2P 里同一用例既有 docstring 也有方法名两种 key。这里把紧挨着的方法名也
    映射到同一结果，两边都能对上。``skipped`` 允许带原因（``... skipped 'reason'``）。
    """
    status: dict[str, str] = {}
    current_method: str | None = None
    method_re = re.compile(r"^test_\w+ \([^)]+\)$")
    suffixes = (
        (" ... ok", "passed"),
        (" ... expected failure", "passed"),
        (" ... FAIL", "failed"),
        (" ... unexpected success", "failed"),
        (" ... ERROR", "error"),
    )
    for raw in (log or "").splitlines():
        line = raw.strip()
        label = None
        kind = None
        if " ... skipped" in line:
            label = line.split(" ... skipped")[0].strip()
            kind = "skipped"
        else:
            for suf, k in suffixes:
                if line.endswith(suf):
                    label = line[: -len(suf)].strip()
                    kind = k
                    break
        if kind is not None:
            status[label] = kind
            # docstring 用例：把紧挨方法名行也映射到同一结果。
            if current_method is not None and current_method != label:
                status[current_method] = kind
            current_method = None
            continue
        if method_re.match(line):
            # 方法名行（startTest 输出），等它下一行（结果行）再回填状态。
            current_method = line
    return status


def materialize_swebench_instances(
    instance_ids: Sequence[str] | None = None,
    *,
    dataset: str = "princeton-nlp/SWE-bench_Verified",
    split: str = "test",
    install: str = "python -m pip install -e .",
) -> list[SwebenchInstance]:
    """从 Hugging Face 数据集 materialize SWE-bench 实例（依赖 ``datasets``）。

    - ``datasets`` 懒加载；``HF_ENDPOINT`` 可指向镜像（如 ``https://hf-mirror.com``）；
    - ``instance_ids`` 为 None 时返回全部（交给 operator 批量用，worker 不跑全量）。
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ExecutionError("materialize SWE-bench 需要 pip install datasets") from exc
    ds = load_dataset(dataset, split=split)
    if instance_ids:
        wanted = set(instance_ids)
        ds = ds.filter(lambda row: row["instance_id"] in wanted)
    missing = set(instance_ids or []) - {row["instance_id"] for row in ds}
    if missing:
        raise ExecutionError(f"数据集缺实例：{sorted(missing)}")
    return [SwebenchInstance.from_row(row, install=install) for row in ds]


def _parse_install_command(command: str) -> list[str] | None:
    """严格 allowlist 解析 install 命令为参数列表；不认识的形态返回 ``None``（跳过）。

    只认 ``python -m pip install ...`` / ``pip install ...``（含 ``-e .`` /
    ``-r requirements.txt`` 等 pip 参数），其余一律不执行（不跑任意 shell）。
    用 ``shlex`` 做 POSIX 分词，正确识别带引号参数（如 ``pip install -e '.[dev]'``）；
    引号不闭合等非法形态返回 ``None``。
    """
    text = (command or "").strip()
    if not text:
        return []
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        return None
    if tokens and tokens[0] == "python" and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pip":
        return ["python", "-m", "pip", *tokens[3:]]
    if tokens and tokens[0] in ("pip", "pip3") and len(tokens) >= 2 and tokens[1] == "install":
        return ["python", "-m", "pip", *tokens[1:]]
    return None


def _write_patch_to_temp(patch: str) -> Path:
    """把 patch 写到临时 ``.diff`` 文件并补尾换行，返回路径（调用方负责删除）。

    ``newline="\\n"``：Windows 文本模式默认把写入的 ``\\n`` 翻成 ``\\r\\n``，会污染 patch
    导致 ``git apply`` 上下文对不上（"patch does not apply"）。这里强制只写 LF；不带结尾
    换行的最后一行会进 "corrupt patch"，补一个换行再交给 ``git apply``。
    """
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".diff", delete=False, encoding="utf-8", newline="\n"
    ) as f:
        f.write(patch)
        if not patch.endswith("\n"):
            f.write("\n")
        return Path(f.name)


def git_apply_check(
    git: str,
    repo_dir: Path | str,
    patch: str,
    *,
    timeout: float = GIT_APPLY_TIMEOUT_S,
) -> tuple[bool, str]:
    """在 ``repo_dir`` 上跑 ``git apply --check``（参数列表，不 shell）。

    返回 ``(ok, detail)``；``ok=False`` 时 ``detail`` 是 git 报错（截断到 1000 字符），
    可直接回喂 LLM 做「纠正」。不在此处做 unified-diff 格式校验（调用方先
    :func:`validate_unified_diff`）。
    """
    patch_path = _write_patch_to_temp(patch)
    try:
        check = _run_cmd([git, "-C", str(repo_dir), "apply", "--check", patch_path], timeout=timeout)
        if check["exit"] == 0:
            return True, ""
        detail = ((check["stderr"] or check["stdout"]) or "").strip()
        return False, detail[-1000:]
    finally:
        patch_path.unlink(missing_ok=True)


class SwebenchLocalEvaluator:
    """SWE-bench Verified 官方 ``resolved`` 的本地复刻（git + venv + pytest，无 Docker）。

    步骤：init + 浅拉取 pin 的 base_commit（镜像候选 + 网络重试）→ apply test_patch →
    apply candidate patch → per-repo venv（可 ``--system-site-packages``）→ install →
    pytest 跑 FAIL_TO_PASS / PASS_TO_PASS → ``resolved = F2P 全过 且 P2P 无回归``。

    安全：base_commit 只认完整 40 位 hex commit（pin，且浅拉取单个 commit，不拉历史）；
    install 走 allowlist；全程参数列表，绝不 shell。

    口径说明：pytest 风格指令（多数 astropy 等）逐条 pytest node-id 执行；django 的测试
    指令是 Django test label，走官方 ``tests/runtests.py`` 跑整个测试模块并解析 unittest
    日志比对 F2P/P2P。
    """

    def __init__(self, *, git: str | None = None) -> None:
        self.git = git or _ensure_git()

    def run(
        self,
        instance: SwebenchInstance,
        patch: str,
        work_dir: Path | str,
        *,
        timeout_s: float = SWEBENCH_RUN_TIMEOUT_S,
        system_site_packages: bool = False,
        python: str | None = None,
        confirm_unsafe: bool = False,
    ) -> ExecutionVerdict:
        """跑一条 SWE-bench 本地真执行链路。

        candidate patch 视为**不受信**输入：默认若触碰可执行入口（setup.py/pyproject.toml/
        conftest.py/pytest 插件等）直接返回 ``correct=None`` 并拒绝执行；仅当调用方显式
        ``confirm_unsafe=True``（人工审查确认）才放行，落到同一工作树的 install/test。
        """
        method = "swebench_local_execution"
        ok, why = validate_unified_diff(patch)
        if not ok:
            return ExecutionVerdict(None, method, f"candidate patch 不是合法 unified diff：{why}")
        if not re.fullmatch(r"[0-9a-f]{40}", instance.base_commit):
            return ExecutionVerdict(
                None, method, f"base_commit 必须 pin 到完整 40 位 hex：{instance.base_commit!r}"
            )
        blocked = touched_executable_entrypoints(patch_file_paths(patch))
        if blocked and not confirm_unsafe:
            return ExecutionVerdict(
                None,
                method,
                f"candidate patch 触碰可执行入口（不受信来源默认拒绝自动执行，"
                f"人工审查确认后传 confirm_unsafe=True 放行）：{blocked}",
                {"blocked_entrypoints": blocked},
            )

        root = Path(work_dir).resolve()
        run_id = "swe-" + uuid.uuid4().hex[:12]
        repo_dir = root / run_id / "repo"
        python = python or sys.executable
        evidence: dict[str, Any] = {"instance_id": instance.instance_id, "run_id": run_id}

        try:
            repo_dir.parent.mkdir(parents=True, exist_ok=True)
            self._clone_and_apply(instance, patch, repo_dir, timeout_s, evidence)
            venv = self._setup_venv(instance, repo_dir, python, system_site_packages, timeout_s, evidence)
            resolved, report = self._run_tests(instance, repo_dir, venv, timeout_s, evidence)
            evidence.update(report)
            return ExecutionVerdict(
                resolved,
                method,
                f"swebench_local resolved={resolved}（F2P {evidence.get('f2p_passed')}/{len(instance.fail_to_pass)}，"
                f"P2P {evidence.get('p2p_passed')}/{len(instance.pass_to_pass)}）",
                evidence,
            )
        except ExecutionError as exc:
            return ExecutionVerdict(None, method, f"本地执行失败：{exc}", evidence)
        except Exception as exc:  # noqa: BLE001 - 其余异常（OSError/权限/非法 argv/依赖缺失等）同样判不了，不击穿调用方
            return ExecutionVerdict(None, method, f"执行异常：{exc!r}", evidence)

    # ---- 内部步骤 ----

    def _clone_and_apply(
        self,
        instance: SwebenchInstance,
        patch: str,
        repo_dir: Path,
        timeout_s: float,
        evidence: dict[str, Any],
    ) -> None:
        repo_url = instance.repo
        if Path(instance.repo).exists():
            # 本地路径（单测/离线复现）：只试一次，不套镜像。
            candidates = [str(Path(instance.repo).resolve())]
        elif re.fullmatch(r"[\w.-]+/[\w.-]+", instance.repo):
            candidates = _candidate_clone_urls(instance.repo)
        else:
            raise ExecutionError(f"repo 既不是 owner/name 也不是本地路径：{instance.repo!r}")

        cloned: str | None = None
        last_err = ""
        for url in candidates:
            for attempt in range(1, GIT_CLONE_ATTEMPTS + 1):
                _rmtree(repo_dir)
                err = self._fetch_base_commit(url, repo_dir, instance.base_commit)
                if err is None:
                    cloned = url
                    break
                last_err = err[:300]
                if _is_retryable_clone_error(err):
                    if attempt < GIT_CLONE_ATTEMPTS:
                        time.sleep(min(2 ** attempt, 8))  # 指数退避
                    continue
                # 非网络/超时错误（镜像 404 / repo 不存在 / SHA 该镜像没有）：换下一个候选。
                break
            if cloned:
                break
        if cloned is None:
            raise ExecutionError(f"git clone 全部候选失败（最后错误：{last_err[:200]}）")
        evidence["clone"] = cloned
        evidence["base_commit"] = instance.base_commit

        if instance.test_patch.strip():
            self._git_apply(repo_dir, instance.test_patch, timeout_s, evidence, label="test_patch")
        if patch.strip():
            self._git_apply(repo_dir, patch, timeout_s, evidence, label="candidate_patch")

    def _fetch_base_commit(self, url: str, repo_dir: Path, base_commit: str) -> str | None:
        """``init`` + 浅拉取 pin 的 base_commit + ``checkout``；成功返回 ``None``，失败返回错误文本。

        SWE-bench 只改工作树、跑测试，不需要提交历史；浅拉取单个 base_commit 比全量
        ``git clone`` 快一个量级，也绕开大仓库全量传输在网络抖动时的挂死。``core.autocrlf
        =false`` 让工作树保持 LF，否则 Windows 默认把 CRLF 转换后 ``git apply``（LF patch）
        会因为上下文行尾不一致而报「patch does not apply」。
        """
        steps = [
            ([self.git, "init", "--quiet", str(repo_dir)], GIT_OP_TIMEOUT_S),
            ([self.git, "-C", str(repo_dir), "remote", "add", "origin", url], GIT_OP_TIMEOUT_S),
            ([self.git, "-C", str(repo_dir), "config", "core.autocrlf", "false"], GIT_OP_TIMEOUT_S),
            (
                [self.git, "-C", str(repo_dir), "fetch", "--quiet", "--depth", "1", "origin", base_commit],
                GIT_CLONE_TIMEOUT_S,
            ),
            ([self.git, "-C", str(repo_dir), "checkout", "--quiet", base_commit], GIT_CHECKOUT_TIMEOUT_S),
        ]
        for args, timeout in steps:
            try:
                r = _run_cmd(args, timeout=timeout)
            except ExecutionError as exc:
                return str(exc)
            if r["exit"] != 0:
                return ((r["stderr"] or r["stdout"]) or "未知错误").strip()
        return None

    def _git_apply(
        self,
        repo_dir: Path,
        patch: str,
        timeout_s: float,
        evidence: dict[str, Any],
        *,
        label: str,
    ) -> None:
        ok, why = validate_unified_diff(patch)
        if not ok:
            raise ExecutionError(f"{label} 不是合法 unified diff：{why}")
        ok, detail = git_apply_check(self.git, repo_dir, patch)
        if not ok:
            raise ExecutionError(f"{label} git apply --check 失败：{detail[:400]}")
        patch_path = _write_patch_to_temp(patch)
        try:
            applied = _run_cmd([self.git, "-C", str(repo_dir), "apply", patch_path], timeout=GIT_APPLY_TIMEOUT_S)
            if applied["exit"] != 0:
                raise ExecutionError(f"{label} git apply 失败：{applied['stderr'][:400]}")
            evidence[label] = "ok"
        finally:
            patch_path.unlink(missing_ok=True)

    def _setup_venv(
        self,
        instance: SwebenchInstance,
        repo_dir: Path,
        python: str,
        system_site_packages: bool,
        timeout_s: float,
        evidence: dict[str, Any],
    ) -> Path:
        venv = repo_dir / ".trb-venv"
        args = [python, "-m", "venv", str(venv)]
        if system_site_packages:
            args.append("--system-site-packages")
        # venv 创建无需网络；剥密钥 + 禁网（尽力而为），不给不受信 patch 从此处继承凭据/代理。
        made = _run_cmd(args, timeout=VENV_CREATE_TIMEOUT_S, env=exec_subprocess_env(network=False))
        if made["exit"] != 0:
            raise ExecutionError(f"创建 venv 失败：{made['stderr'][:300]}")
        vpy = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
        evidence["venv"] = str(venv)

        install_tokens = _parse_install_command(instance.install)
        if install_tokens is None:
            raise ExecutionError(f"install 命令不在 allowlist：{instance.install!r}（不执行任意 shell）")
        if install_tokens:
            # pip install 需拉依赖，保留网络但剥掉凭据键（setup.py 构建钩子若被 patch 篡改，
            # 已在 run() 的可执行入口拦截处拒绝，到此的 install 命令运行的是受信版本）。
            pip = _run_cmd(
                [str(vpy), *install_tokens[1:]],
                cwd=repo_dir,
                timeout=timeout_s,
                env=exec_subprocess_env(network=True),
            )
            if pip["exit"] != 0:
                raise ExecutionError(
                    f"install 失败（{install_tokens[2:]}）：{(pip['stderr'] or pip['stdout'])[:400]}"
                )
            evidence["install"] = "ok"
        # 保证 pytest 可用（官方镜像里预装；本地 venv 不带，需显式装）。
        ensure_pytest = _run_cmd(
            [str(vpy), "-m", "pytest", "--version"],
            timeout=PYTEST_VERSION_TIMEOUT_S,
            env=exec_subprocess_env(network=False),
        )
        if ensure_pytest["exit"] != 0:
            pip_pytest = _run_cmd(
                [str(vpy), "-m", "pip", "install", "pytest"],
                timeout=timeout_s,
                env=exec_subprocess_env(network=True),
            )
            if pip_pytest["exit"] != 0:
                raise ExecutionError(f"安装 pytest 失败：{pip_pytest['stderr'][:300]}")
        evidence["pytest_ready"] = True
        return vpy

    def _run_tests(
        self,
        instance: SwebenchInstance,
        repo_dir: Path,
        vpy: Path,
        timeout_s: float,
        evidence: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        if instance.repo == "django/django":
            return self._run_django_tests(instance, repo_dir, vpy, timeout_s, evidence)
        f2p = self._pytest_nodes(repo_dir, vpy, list(instance.fail_to_pass), timeout_s)
        p2p = self._pytest_nodes(repo_dir, vpy, list(instance.pass_to_pass), timeout_s)
        # 收集错误（exit 2/3/4/5）≠ 测试失败：跑都没跑成，不能判 False，应判「判不了」。
        errors = [n for n, s in {**f2p, **p2p}.items() if s == "error"]
        if errors:
            raise ExecutionError(f"测试无法执行（collection/usage 错误，判不了）：{errors[:5]}")
        f2p_passed = [n for n, s in f2p.items() if s == "passed"]
        p2p_passed = [n for n, s in p2p.items() if s == "passed"]
        resolved = (
            len(f2p_passed) == len(instance.fail_to_pass)
            and len(p2p_passed) == len(instance.pass_to_pass)
        )
        return resolved, {
            "f2p_passed": len(f2p_passed),
            "f2p_failed": [n for n, s in f2p.items() if s == "failed"],
            "p2p_passed": len(p2p_passed),
            "p2p_failed": [n for n, s in p2p.items() if s == "failed"],
        }

    def _run_django_tests(
        self,
        instance: SwebenchInstance,
        repo_dir: Path,
        vpy: Path,
        timeout_s: float,
        evidence: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        """复刻官方 django 跑法：``tests/runtests.py --verbosity 2 <模块指令>`` + 解析日志。

        模块指令从 ``test_patch`` 解析（官方 ``get_test_directives``），一次跑整个测试模块，
        覆盖 F2P 与 P2P。日志里找不到某条 F2P/P2P → 判「判不了」（不猜）。
        """
        directives = _django_module_directives(instance.test_patch)
        if not directives:
            raise ExecutionError("django 实例但 test_patch 解析不出测试模块指令，判不了")
        status: dict[str, str] = {}
        for directive in directives:
            r = _run_cmd(
                [str(vpy), "tests/runtests.py", "--verbosity", "2", directive],
                cwd=repo_dir,
                timeout=timeout_s,
                max_output=DJANGO_LOG_MAX_OUTPUT,  # django 整个测试模块日志可达几十 KB，截 4000 会漏掉前部 label
                env=exec_subprocess_env(network=False),
            )
            status.update(_parse_django_log(r["stdout"]))
            status.update(_parse_django_log(r["stderr"]))
        evidence["django_directives"] = directives

        def lookup(label: str) -> str:
            return status.get(label, "missing")

        f2p = {t: lookup(t) for t in instance.fail_to_pass}
        p2p = {t: lookup(t) for t in instance.pass_to_pass}
        missing = [n for n, s in {**f2p, **p2p}.items() if s == "missing"]
        if missing:
            raise ExecutionError(
                f"django 测试日志里找不到这些 label（判不了）：{missing[:5]}"
            )
        # 官方 resolved 口径：F2P 全过 且 P2P 无回归。P2P 的 skipped 既不算过也不算回归
        # （官方 compute_pass_to_pass 只数 success/failure），所以只要求没有 failed/error。
        f2p_passed = [n for n, s in f2p.items() if s == "passed"]
        p2p_failed = [n for n, s in p2p.items() if s in ("failed", "error")]
        resolved = len(f2p_passed) == len(instance.fail_to_pass) and not p2p_failed
        return resolved, {
            "f2p_passed": len(f2p_passed),
            "f2p_failed": [n for n, s in f2p.items() if s == "failed"],
            "p2p_passed": len([n for n, s in p2p.items() if s == "passed"]),
            "p2p_failed": p2p_failed,
            "p2p_skipped": len([n for n, s in p2p.items() if s == "skipped"]),
        }

    def _pytest_nodes(
        self,
        repo_dir: Path,
        vpy: Path,
        nodes: list[str],
        timeout_s: float,
    ) -> dict[str, str]:
        """逐条跑 pytest，返回 ``{node: passed|failed|error}``。

        exit 0 = passed；exit 1 = 测试失败（failed）；2/3/4/5 = 收集/用法错误（error，
        不能当作失败）。这样非 pytest node-id 的测试指令（如 django 的测试 label）会判
        「判不了」，而不是误报 False。
        """
        results: dict[str, str] = {}
        for node in nodes:
            r = _run_cmd(
                [str(vpy), "-m", "pytest", "-q", "--tb=short", node],
                cwd=repo_dir,
                timeout=timeout_s,
                env=exec_subprocess_env(network=False),
            )
            code = r["exit"]
            if code == 0:
                results[node] = "passed"
            elif code == 1:
                results[node] = "failed"
            else:
                results[node] = "error"
        return results


# ---------------------------------------------------------------- BFCL 本地执行

def decode_bfcl_calls(
    tool_calls: Sequence[Mapping[str, Any]],
    allowed: set[str],
) -> list[str]:
    """把结构化 tool_calls 校验并解码成 bfcl-eval 的 ``"name(k=v, …)"`` 表示。

    - 函数名必须出现在 ``allowed`` 且是合法标识符；
    - arguments 必须是命名 JSON 对象（key 为合法标识符）；
    - 任一不满足即抛 ``ValueError``（对应官方 backend 的异常路径）。
    """
    decoded: list[str] = []
    for call in tool_calls:
        function = call.get("function") or {}
        name = function.get("name", "")
        if name not in allowed or not re.fullmatch(r"[a-zA-Z]\w*", name):
            raise ValueError(f"BFCL 函数不在任务 schema 或非法命名：{name!r}")
        try:
            arguments = json.loads(function.get("arguments", ""))
        except json.JSONDecodeError as exc:
            raise ValueError(f"BFCL 函数参数不是合法 JSON：{function.get('arguments')!r}") from exc
        if not isinstance(arguments, dict) or any(
            not re.fullmatch(r"[a-zA-Z_]\w*", k) for k in arguments
        ):
            raise ValueError("BFCL 函数参数必须是命名 JSON 对象")
        decoded.append(
            name + "(" + ", ".join(k + "=" + repr(v) for k, v in arguments.items()) + ")"
        )
    return decoded


class BfclLocalChecker:
    """BFCL 官方状态机执行 + multi_turn checker 的本地复刻（纯 Python ``bfcl-eval``）。

    - ``bfcl_eval`` 懒加载：装不上就明确报 ``correct=None``（缺依赖），绝不降级成猜测；
    - 复刻官方后端的 ``execute_multi_turn_func_call``（有状态工具结果）+ 官方
      ``multi_turn_checker`` / ``multi_turn_irrelevance_checker`` 比对 tool_calls。
    """

    def _import_bfcl(self):
        try:
            import bfcl_eval  # noqa: F401
        except ImportError as exc:
            raise ExecutionError("BFCL 本地执行需要 pip install bfcl-eval") from exc
        return bfcl_eval

    def execute_and_check(
        self,
        entry: Mapping[str, Any],
        ground_truth: Sequence[Sequence[str]],
        tool_calls_by_turn: Sequence[Sequence[Mapping[str, Any]]],
    ) -> ExecutionVerdict:
        """对一名候选的多轮 ``tool_calls`` 执行 BFCL 状态机并跑官方 checker。

        ``tool_calls_by_turn`` 是**按轮次**组织的结构化调用（外层一轮、内层该轮的
        tool_calls 列表），必须与 ``ground_truth`` 及 ``entry["question"]`` 的轮数一致，
        否则多轮任务会被压成单轮 / 空轮，官方 checker 恒判错（M8）。``entry`` /
        ``ground_truth`` 是 materialize 出的 BFCL 记录（含 ``function`` / ``question`` /
        ``initial_config`` / ``involved_classes``）。缺数据或缺包时返回 ``correct=None`` + 原因。
        """
        method = "bfcl_official_state_response_irrelevance"
        try:
            bfcl = self._import_bfcl()
        except ExecutionError as exc:
            return ExecutionVerdict(None, method, str(exc))

        if not entry.get("function"):
            return ExecutionVerdict(None, method, "BFCL entry 缺 materialized 官方函数文档（function）")
        # initial_config / involved_classes 可能是空 {} / []，但键必须存在（官方按 key 访问）。
        for required in ("question", "initial_config", "involved_classes", "id"):
            if required not in entry:
                return ExecutionVerdict(None, method, f"BFCL entry 缺必需字段：{required}")

        # 轮数对齐：tool_calls_by_turn / ground_truth / entry["question"] 三者轮数必须一致，
        # 否则会把多轮任务压成空轮，multi_turn_checker 恒判 False/异常（M8 根因）。
        turn_count = len(tool_calls_by_turn)
        if turn_count == 0:
            return ExecutionVerdict(None, method, "无结构化 tool_calls（前置：传 tools 让 LLM 按轮出 tool_calls）")
        if turn_count != len(ground_truth):
            return ExecutionVerdict(
                None,
                method,
                f"BFCL tool_calls 轮数（{turn_count}）与 ground_truth 轮数（{len(ground_truth)}）不匹配",
            )
        if turn_count != len(entry["question"]):
            return ExecutionVerdict(
                None,
                method,
                f"BFCL tool_calls 轮数（{turn_count}）与任务轮数（{len(entry['question'])}）不匹配",
            )

        try:
            from bfcl_eval.model_handler.utils import convert_to_tool
            from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
            from bfcl_eval.constants.enums import ModelStyle
            from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
            from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
                multi_turn_checker,
                multi_turn_irrelevance_checker,
            )

            functions = convert_to_tool(entry["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
            allowed = {(item.get("function", item))["name"] for item in functions}

            namespace = "trb_static_" + uuid.uuid4().hex
            # results 按轮数（已与 ground_truth/question 对齐）建，逐轮写入；enumerate 索引
            # 恒在界内，不会因 tool_calls 轮数超过任务轮数而 IndexError 击穿。
            results: list[list[list[str]]] = [[] for _ in range(turn_count)]
            for turn, calls in enumerate(tool_calls_by_turn):
                try:
                    decoded = decode_bfcl_calls(calls, allowed)
                except ValueError as exc:
                    return ExecutionVerdict(False, method, str(exc), {"allowed_sorted": sorted(allowed)})
                execute_multi_turn_func_call(
                    decoded,
                    __import__("copy").deepcopy(entry["initial_config"]),
                    entry["involved_classes"],
                    namespace,
                    entry["id"],
                    long_context=any(w in entry["id"] for w in ("long_context", "composite")),
                )
                results[turn].append(decoded)

            state = multi_turn_checker(
                results, ground_truth, __import__("copy").deepcopy(dict(entry)), entry["id"].rsplit("_", 1)[0], namespace + "_score"
            )
            irrelevant = multi_turn_irrelevance_checker(results, ground_truth)
            passed = state.get("valid") is True and irrelevant.get("valid") is True
            return ExecutionVerdict(
                passed,
                method,
                f"official BFCL state={state.get('valid')} irrelevance={irrelevant.get('valid')}",
                {"state_and_response": state, "irrelevance": irrelevant, "decoded_calls": results},
            )
        except Exception as exc:  # noqa: BLE001 - 数据/版本不匹配如实报判不了，不猜
            return ExecutionVerdict(None, method, f"BFCL 执行/比对失败：{exc!r}")


# ---------------------------------------------------------------- PinchBench 本地执行

# 官方 grader 阈值（automated / llm_judge / hybrid，见官方 lib_grading）。
PINCHBENCH_THRESHOLDS: Mapping[str, float] = {
    "automated": 0.85,
    "llm_judge": 0.65,
    "hybrid": 0.75,
}


class PinchbenchLocalGrader:
    """PinchBench 官方 grader 阈值的 Python 复刻（skill 步骤对照官方 GT 打分）。

    - 需要 materialize 的 skill 任务（task prompt + grading_type + 官方 GT）与一个
      judge 模型（threshold 对照）；
    - ``score`` 是 0~1 的自动化/LLM 判分，``passed = score >= threshold``；
    - skill 的**真实工具执行**（exec / browser / web_search …）在无 OpenClaw 时无法离线复现，
      这里有执行环境时把 ``execution`` 作为结构化步骤交给本 grader 打分，没有时如实
      返回 ``correct=None``。
    """

    def grade(
        self,
        score: float | None,
        grading_type: str,
        *,
        thresholds: Mapping[str, float] | None = None,
    ) -> ExecutionVerdict:
        method = "pinchbench_official_grader_threshold"
        thresholds = thresholds or PINCHBENCH_THRESHOLDS
        if score is None:
            return ExecutionVerdict(None, method, "缺 grade.score，无法判分（需真实 skill 执行或 judge 分数）")
        if grading_type not in thresholds:
            return ExecutionVerdict(None, method, f"未知 grading_type：{grading_type!r}")
        threshold = thresholds[grading_type]
        return ExecutionVerdict(
            score >= threshold,
            method,
            f"pinchbench grade={score} threshold={threshold} type={grading_type}",
            {"score": score, "threshold": threshold, "grading_type": grading_type},
        )


# ---------------------------------------------------------------- 结构化输出生成（前置：约束→校验→纠正）

# swebench：让 LLM 只输出 unified diff patch（约束），抽不出合法 patch 就回喂错误重试（纠正）。
SWEBENCH_PATCH_INSTRUCTION = (
    "Solve the SWE-bench task by outputting ONLY a unified diff patch "
    "(git format). Start with a `diff --git` line and include `@@` hunks. "
    "Do not add any explanation, prose, or code fences."
)
_PATCH_RETRY_FEEDBACK = (
    "Your previous output was not a valid unified diff. Output ONLY the patch: "
    "it must contain a `diff --git` header and at least one `@@` hunk."
)


class StructuredResponder:
    """约束→校验→纠正循环：让模型产出 judge 能消费的结构化输出。

    ``client`` 只需实现 ``complete(model_id, messages)``，返回带 ``status`` /
    ``raw_output``（以及可选 ``tool_calls``）的对象（同 ``scoring_pipeline.ApiResult``）。
    校验不过就回喂错误重试，上限 ``max_attempts`` 次，全失败返回 ``None``（判不了，不猜）。
    """

    def __init__(self, client: Any, model_id: str, *, max_attempts: int = 3) -> None:
        self.client = client
        self.model_id = model_id
        self.max_attempts = max_attempts

    def respond_swebench_patch(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        repo_dir: Path | str | None = None,
        git: str | None = None,
    ) -> str | None:
        """对 swebench prefix 产出 unified diff patch；抽不出合法 patch / ``git apply --check``
        失败就回喂错误重试（上限 ``max_attempts``），全失败返回 ``None``。

        - ``repo_dir`` 给定时，除校验 unified diff 格式外，还在此仓库上跑
          ``git apply --check``，把 git 报错回喂 LLM 纠正 hunk 行号；
        - ``repo_dir=None`` 时只按 unified diff 格式校验（供无仓库环境的最小重试）。
        """
        convo: list[dict[str, Any]] = [dict(m) for m in messages]
        convo.append({"role": "user", "content": SWEBENCH_PATCH_INSTRUCTION})
        for _ in range(self.max_attempts):
            result = self.client.complete(self.model_id, convo)
            if getattr(result, "status", "error") != "ok":
                return None
            raw = getattr(result, "raw_output", "") or ""
            patch = extract_unified_diff(raw)
            feedback: str | None = None
            if patch is None:
                feedback = _PATCH_RETRY_FEEDBACK
            elif repo_dir is not None and git is not None:
                ok, detail = git_apply_check(git, repo_dir, patch)
                if not ok:
                    patch = None
                    feedback = (
                        "Your patch failed `git apply --check` with:\n"
                        + detail
                        + "\nFix the hunk line numbers / context and output ONLY the "
                        "corrected unified diff (start with `diff --git`, include `@@` hunks)."
                    )
            if patch is not None:
                return patch
            convo.append({"role": "assistant", "content": raw})
            convo.append({"role": "user", "content": feedback or _PATCH_RETRY_FEEDBACK})
        return None


def judge_execution(
    benchmark: str,
    *,
    record: Mapping[str, Any] | None = None,
    raw_output: str = "",
    tool_calls: Sequence[Mapping[str, Any]] = (),
    tool_calls_by_turn: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    patch: str | None = None,
    work_dir: Path | str | None = None,
    **kwargs: Any,
) -> ExecutionVerdict:
    """按 workload 分派本地真执行；缺前置条件时返回 ``correct=None`` + 原因。

    ``tool_calls`` 是**单轮扁平**形态（一次 API 响应里的 tool_calls 列表）；
    ``tool_calls_by_turn`` 是多轮任务的**按轮次**形态（内层每轮一个 list）。BFCL 多轮
    判分必须用 ``tool_calls_by_turn``，否则会把多轮压成单轮永远判错（M8）。
    """
    benchmark = str(benchmark).lower()
    if benchmark == "swebench":
        return _judge_swebench(record, patch or raw_output, work_dir, **kwargs)
    if benchmark == "bfcl":
        return _judge_bfcl(record, tool_calls, tool_calls_by_turn, **kwargs)
    if benchmark == "pinchbench":
        return _judge_pinchbench(record, **kwargs)
    return ExecutionVerdict(None, f"{benchmark}_unknown_execution", f"未知执行型 workload：{benchmark!r}")


def _judge_swebench(
    record: Mapping[str, Any] | None,
    patch_or_output: str,
    work_dir: Path | str | None,
    **kwargs: Any,
) -> ExecutionVerdict:
    method = "swebench_local_execution"
    patch = extract_unified_diff(patch_or_output)
    if record is None:
        return ExecutionVerdict(None, method, "缺 SWE-bench 实例记录（需 materialize 源数据）")
    instance_id = record.get("instance_id")
    # record 里的 question_bank 行只有 instance_id，没有 base_commit/测试集；需 materialized 实例。
    if not record.get("base_commit"):
        return ExecutionVerdict(
            None,
            method,
            f"question_bank 行缺 base_commit；需先 materialize 实例 {instance_id!r}（见 materialize_swebench_instances）",
            {"instance_id": instance_id},
        )
    if patch is None:
        return ExecutionVerdict(None, method, "raw_output 不是 unified diff patch（前置：让 LLM 出 patch）")
    instance = SwebenchInstance.from_row(record)
    return SwebenchLocalEvaluator().run(instance, patch, work_dir or default_exec_work_dir(), **kwargs)


def _judge_bfcl(
    record: Mapping[str, Any] | None,
    tool_calls: Sequence[Mapping[str, Any]],
    tool_calls_by_turn: Sequence[Sequence[Mapping[str, Any]]] | None = None,
    **kwargs: Any,
) -> ExecutionVerdict:
    method = "bfcl_official_state_response_irrelevance"
    if record is None:
        return ExecutionVerdict(None, method, "缺 BFCL materialized entry + ground_truth")
    if "ground_truth" not in record or "initial_config" not in record:
        return ExecutionVerdict(
            None,
            method,
            "question_bank 行缺 BFCL ground_truth / initial_config；需 materialize bfcl-eval entry（bfcl_eval.utils.load_dataset_entry）",
        )
    # 多轮任务必须按轮传入（tool_calls_by_turn）；兼容旧的单轮扁平调用形态。
    turns = (
        tuple(list(t) for t in tool_calls_by_turn)
        if tool_calls_by_turn is not None
        else (list(tool_calls),)
    )
    if not any(turns):
        return ExecutionVerdict(None, method, "无结构化 tool_calls（前置：传 tools 让 LLM 出 tool_calls）")
    return BfclLocalChecker().execute_and_check(
        record, tuple(list(t) for t in record["ground_truth"]), turns
    )


def _judge_pinchbench(
    record: Mapping[str, Any] | None,
    **kwargs: Any,
) -> ExecutionVerdict:
    method = "pinchbench_official_grader_threshold"
    if record is None:
        return ExecutionVerdict(None, method, "缺 PinchBench skill 任务记录（需 materialize skill GT）")
    score = record.get("grade_score")
    grading_type = record.get("grading_type")
    if score is None:
        return ExecutionVerdict(
            None,
            method,
            "缺官方 grade.score；skill 真执行（exec/browser/web_search）在无 OpenClaw/执行环境时无法离线复现",
            {"instance_id": record.get("instance_id")},
        )
    return PinchbenchLocalGrader().grade(score, str(grading_type or "hybrid"), **kwargs)


def default_exec_work_dir() -> Path:
    """执行型 judge 的工作目录（仓库外缓存）。"""
    override = os.environ.get("AGENTROUTER_EXEC_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "execution"


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m execution_agent",
        description="执行型 workload 本地真执行判分（替代 Docker/OpenClaw）。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    swe = sub.add_parser("swebench", help="SWE-bench 本地执行（可用 --patch '-' 从 stdin 读 patch）。")
    swe.add_argument("run", choices=["run"])
    swe.add_argument("instance_id", help="SWE-bench instance_id（如 django__django-11163）。")
    swe.add_argument("patch", help="candidate patch 文件路径，或 '-' 从 stdin 读。")
    swe.add_argument("--data-file", default=None, help="materialized 实例 JSONL（缺省走 HF materialize）。")
    swe.add_argument("--work-dir", default=None, help=f"工作目录（默认 {default_exec_work_dir()}）。")
    swe.add_argument("--timeout", type=float, default=SWEBENCH_RUN_TIMEOUT_S, help="整体超时秒数。")
    swe.add_argument(
        "--confirm-unsafe",
        action="store_true",
        help="人工审查确认后放行触碰可执行入口（setup.py/conftest.py 等）的 candidate patch；默认拒绝。",
    )

    bf = sub.add_parser("bfcl", help="BFCL 官方 checker（需 bfcl-eval + materialized entry）。")
    bf.add_argument("entry_file", help="materialized BFCL entry JSON（含 function/question/initial_config/involved_classes）。")
    bf.add_argument("gt_file", help="materialized BFCL ground_truth JSON。")
    bf.add_argument("tool_calls_file", help="candidate tool_calls JSON（按轮数组：外层一轮，内层该轮的 tool_calls 列表）。")

    pc = sub.add_parser("pinchbench", help="PinchBench 官方 grader 阈值。")
    pc.add_argument("score", type=float, help="grader score（0~1）。")
    pc.add_argument("--type", dest="grading_type", default="hybrid", choices=list(PINCHBENCH_THRESHOLDS))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "swebench":
        return _swebench_cli(args)
    if args.command == "bfcl":
        entry = json.loads(Path(args.entry_file).read_text(encoding="utf-8"))
        gt = json.loads(Path(args.gt_file).read_text(encoding="utf-8"))
        calls = json.loads(Path(args.tool_calls_file).read_text(encoding="utf-8"))
        # tool_calls_file 按轮组织（外层一轮、内层该轮的 tool_calls 列表）；兼容旧的单轮
        # 扁平形态（顶层直接是 tool_calls 对象列表）——多轮任务必须用前者，否则恒判错（M8）。
        as_turns = (
            calls
            and isinstance(calls, list)
            and all(isinstance(t, list) for t in calls)
        )
        turns = tuple(list(t) for t in calls) if as_turns else (list(calls),)
        verdict = BfclLocalChecker().execute_and_check(entry, tuple(list(t) for t in gt), turns)
        print(_format_verdict(verdict))
        return 0 if verdict.correct is not None else 1
    if args.command == "pinchbench":
        verdict = PinchbenchLocalGrader().grade(args.score, args.grading_type)
        print(_format_verdict(verdict))
        return 0
    return 2


def _swebench_cli(args) -> int:
    if args.data_file:
        instances = [SwebenchInstance.from_row(json.loads(l)) for l in Path(args.data_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_id = {i.instance_id: i for i in instances}
    else:
        by_id = {i.instance_id: i for i in materialize_swebench_instances([args.instance_id])}
    instance = by_id.get(args.instance_id)
    if instance is None:
        print(f"未 materialize 实例：{args.instance_id}", file=sys.stderr)
        return 1
    patch = sys.stdin.read() if args.patch == "-" else Path(args.patch).read_text(encoding="utf-8")
    verdict = SwebenchLocalEvaluator().run(
        instance,
        patch,
        args.work_dir or default_exec_work_dir(),
        timeout_s=args.timeout,
        confirm_unsafe=args.confirm_unsafe,
    )
    print(_format_verdict(verdict))
    return 0 if verdict.correct is not None else 1


def _format_verdict(verdict: ExecutionVerdict) -> str:
    return json.dumps(
        {
            "correct": verdict.correct,
            "method": verdict.method,
            "reason": verdict.reason,
            "evidence": dict(verdict.evidence),
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())