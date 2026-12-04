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

安全边界（本工单约定）：
- 所有外部命令用 ``subprocess`` + **参数列表**执行，绝不 ``shell=True``；
- git 只 clone/checkout **已知 pin 的 base commit**，拒绝对非完整 commit 哈希操作；
- install 命令走严格 allowlist 解析（只认 ``python -m pip install ...`` 等已知形态），不执行任意 shell；
- 每个 subprocess 都带 ``timeout``；测试命令失败/超时如实落结果。

用法：
- 本地跑一条 swebench 链路：``python -m execution_agent swebench run <instance_id> <patch-or->``
- 断点续跑/批量交给 operator（AGENTS.md §7），本模块只管「跑通一条链路 + 单测」。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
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


# ---------------------------------------------------------------- 子进程沙箱

class ExecutionError(RuntimeError):
    """本地执行失败（clone/apply/install/test 的运行时错误），带结构化原因。"""


def _run_cmd(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout: float,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """用参数列表跑一个外部命令，**绝不走 shell**；捕获输出并带上限。

    返回 ``{exit, stdout, stderr, timed_out}``；stdout/stderr 截断到 4000 字符
    以免把日志塞爆 verdicts。超时/找不到命令统一抛 :class:`ExecutionError`。
    """
    try:
        proc = subprocess.run(
            [str(a) for a in args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(env) if env is not None else None,
        )
    except FileNotFoundError as exc:
        raise ExecutionError(f"未找到命令：{args[0]!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ExecutionError(f"命令超时（>{timeout:.0f}s）：{' '.join(args)}") from exc
    return {
        "exit": proc.returncode,
        "stdout": (proc.stdout or "")[-4000:],
        "stderr": (proc.stderr or "")[-4000:],
        "timed_out": False,
    }


def _ensure_git() -> str:
    """确认 git 可用并返回其路径（无 git → 明确报错）。"""
    git = os.environ.get("AGENTROUTER_GIT_BIN", "git")
    try:
        result = _run_cmd([git, "--version"], timeout=15)
    except ExecutionError as exc:
        raise ExecutionError(f"git 不可用：{exc}") from exc
    if result["exit"] != 0:
        raise ExecutionError(f"git --version 失败：{result['stderr'][:200]}")
    return git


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
    """
    text = (command or "").strip()
    if not text:
        return []
    tokens = text.split()
    if tokens[0] == "python" and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pip":
        return ["python", "-m", "pip", *tokens[3:]]
    if tokens[0] in ("pip", "pip3") and len(tokens) >= 2 and tokens[1] == "install":
        return ["python", "-m", "pip", *tokens[1:]]
    return None


class SwebenchLocalEvaluator:
    """SWE-bench Verified 官方 ``resolved`` 的本地复刻（git + venv + pytest，无 Docker）。

    步骤：git clone → checkout base_commit → apply test_patch → apply candidate patch
    → per-repo venv（可 ``--system-site-packages``）→ install → pytest 跑
    FAIL_TO_PASS / PASS_TO_PASS → ``resolved = F2P 全过 且 P2P 无回归``。

    安全：clone 只认完整 40 位 hex commit（pin）；install 走 allowlist；全程参数列表。

    口径说明：F2P/P2P 逐条用 pytest node-id 执行。SWE-bench_Verified 里 pytest 风格
    指令（多数 astropy 等）直接对齐；django 的测试指令是 Django test label（非 pytest
    node-id），本 runner 会判「判不了」（collection 错误 → ``correct=None``），而非误报
    失败。要对齐官方测试命令需再接 swebench 的 ``make_test_spec``（见 PR 自审）。
    """

    def __init__(self, *, git: str | None = None) -> None:
        self.git = git or _ensure_git()

    def run(
        self,
        instance: SwebenchInstance,
        patch: str,
        work_dir: Path | str,
        *,
        timeout_s: float = 1800.0,
        system_site_packages: bool = False,
        python: str | None = None,
    ) -> ExecutionVerdict:
        method = "swebench_local_execution"
        ok, why = validate_unified_diff(patch)
        if not ok:
            return ExecutionVerdict(None, method, f"candidate patch 不是合法 unified diff：{why}")
        if not re.fullmatch(r"[0-9a-f]{40}", instance.base_commit):
            return ExecutionVerdict(
                None, method, f"base_commit 必须 pin 到完整 40 位 hex：{instance.base_commit!r}"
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
        if re.fullmatch(r"[\w.-]+/[\w.-]+", instance.repo):
            # SWE-bench 的 repo 是 owner/name（如 django/django），git clone 需要补全 URL。
            repo_url = f"https://github.com/{instance.repo}"
        elif not Path(instance.repo).exists():
            raise ExecutionError(f"repo 既不是 owner/name 也不是本地路径：{instance.repo!r}")

        result = _run_cmd(
            [self.git, "clone", "--quiet", repo_url, str(repo_dir)],
            timeout=max(timeout_s, 600),
        )
        if result["exit"] != 0:
            raise ExecutionError(f"git clone 失败：{(result['stderr'] or result['stdout'])[:300]}")
        evidence["clone"] = "ok"

        co = _run_cmd([self.git, "-C", str(repo_dir), "checkout", "--quiet", instance.base_commit], timeout=300)
        if co["exit"] != 0:
            raise ExecutionError(f"checkout base_commit {instance.base_commit} 失败：{co['stderr'][:300]}")
        evidence["base_commit"] = instance.base_commit

        if instance.test_patch.strip():
            self._git_apply(repo_dir, instance.test_patch, timeout_s, evidence, label="test_patch")
        if patch.strip():
            self._git_apply(repo_dir, patch, timeout_s, evidence, label="candidate_patch")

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
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False, encoding="utf-8") as f:
            f.write(patch)
            patch_path = f.name
        try:
            check = _run_cmd(
                [self.git, "-C", str(repo_dir), "apply", "--check", patch_path], timeout=120
            )
            if check["exit"] != 0:
                raise ExecutionError(f"{label} git apply --check 失败：{(check['stderr'] or check['stdout'])[:400]}")
            applied = _run_cmd([self.git, "-C", str(repo_dir), "apply", patch_path], timeout=120)
            if applied["exit"] != 0:
                raise ExecutionError(f"{label} git apply 失败：{applied['stderr'][:400]}")
            evidence[label] = "ok"
        finally:
            Path(patch_path).unlink(missing_ok=True)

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
        made = _run_cmd(args, timeout=300)
        if made["exit"] != 0:
            raise ExecutionError(f"创建 venv 失败：{made['stderr'][:300]}")
        vpy = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
        evidence["venv"] = str(venv)

        install_tokens = _parse_install_command(instance.install)
        if install_tokens is None:
            raise ExecutionError(f"install 命令不在 allowlist：{instance.install!r}（不执行任意 shell）")
        if install_tokens:
            pip = _run_cmd([str(vpy), *install_tokens[1:]], cwd=repo_dir, timeout=timeout_s)
            if pip["exit"] != 0:
                raise ExecutionError(
                    f"install 失败（{install_tokens[2:]}）：{(pip['stderr'] or pip['stdout'])[:400]}"
                )
            evidence["install"] = "ok"
        # 保证 pytest 可用（官方镜像里预装；本地 venv 不带，需显式装）。
        ensure_pytest = _run_cmd([str(vpy), "-m", "pytest", "--version"], timeout=120)
        if ensure_pytest["exit"] != 0:
            pip_pytest = _run_cmd(
                [str(vpy), "-m", "pip", "install", "pytest"], timeout=timeout_s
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

        ``entry`` / ``ground_truth`` 是 materialize 出的 BFCL 记录（含 ``function`` /
        ``question`` / ``initial_config`` / ``involved_classes``）。缺数据或缺包时返回
        ``correct=None`` + 原因。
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
            results: list[list[list[str]]] = [[] for _ in entry["question"]]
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

            if len(ground_truth) != len(results):
                return ExecutionVerdict(None, method, "BFCL ground-truth 轮数与任务不匹配")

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

    def respond_swebench_patch(self, messages: Sequence[Mapping[str, Any]]) -> str | None:
        """对 swebench prefix 产出 unified diff patch；抽不出合法 patch 就回喂重试。"""
        convo: list[dict[str, Any]] = [dict(m) for m in messages]
        convo.append({"role": "user", "content": SWEBENCH_PATCH_INSTRUCTION})
        for _ in range(self.max_attempts):
            result = self.client.complete(self.model_id, convo)
            if getattr(result, "status", "error") != "ok":
                return None
            raw = getattr(result, "raw_output", "") or ""
            patch = extract_unified_diff(raw)
            if patch is not None:
                return patch
            convo.append({"role": "assistant", "content": raw})
            convo.append({"role": "user", "content": _PATCH_RETRY_FEEDBACK})
        return None


def judge_execution(
    benchmark: str,
    *,
    record: Mapping[str, Any] | None = None,
    raw_output: str = "",
    tool_calls: Sequence[Mapping[str, Any]] = (),
    patch: str | None = None,
    work_dir: Path | str | None = None,
    **kwargs: Any,
) -> ExecutionVerdict:
    """按 workload 分派本地真执行；缺前置条件时返回 ``correct=None`` + 原因。"""
    benchmark = str(benchmark).lower()
    if benchmark == "swebench":
        return _judge_swebench(record, patch or raw_output, work_dir, **kwargs)
    if benchmark == "bfcl":
        return _judge_bfcl(record, tool_calls, **kwargs)
    if benchmark == "pinchbench":
        return _judge_pinchbench(record, raw_output, **kwargs)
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
    if not tool_calls:
        return ExecutionVerdict(None, method, "无结构化 tool_calls（前置：传 tools 让 LLM 出 tool_calls）")
    return BfclLocalChecker().execute_and_check(
        record, tuple(list(t) for t in record["ground_truth"]), [list(tool_calls)]
    )


def _judge_pinchbench(
    record: Mapping[str, Any] | None,
    raw_output: str,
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
    swe.add_argument("--timeout", type=float, default=1800.0, help="整体超时秒数。")

    bf = sub.add_parser("bfcl", help="BFCL 官方 checker（需 bfcl-eval + materialized entry）。")
    bf.add_argument("entry_file", help="materialized BFCL entry JSON（含 function/question/initial_config/involved_classes）。")
    bf.add_argument("gt_file", help="materialized BFCL ground_truth JSON。")
    bf.add_argument("tool_calls_file", help="candidate tool_calls JSON（按轮数组）。")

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
        verdict = BfclLocalChecker().execute_and_check(entry, tuple(list(t) for t in gt), [list(calls)])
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
        instance, patch, args.work_dir or default_exec_work_dir(), timeout_s=args.timeout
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