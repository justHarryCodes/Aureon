"""Coding tools: run Python snippets, shell commands and tests; look at git.

Code runs in a separate process with a time limit, a trimmed environment (your API keys
and other secrets are removed), and its output captured. This contains mistakes such as
infinite loops; it is not a security sandbox, which is why every run asks you first.
"""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .base import Tool, ToolError, ToolResult, params
from .files import Workspace

SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.IGNORECASE)
KEEP_ENV = {"PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE"}
MAX_OUTPUT = 12000


def safe_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV or not SECRET_ENV.search(k)}
    # Git reads GIT_CONFIG_COUNT with GIT_CONFIG_KEY_n/VALUE_n as one set, and the values can hold
    # credentials. Dropping only the KEY_n names breaks every git command, so drop the whole set.
    if any(k.upper().startswith("GIT_CONFIG_") for k in os.environ):
        env = {
            k: v
            for k, v in env.items()
            if not k.upper().startswith(("GIT_CONFIG_COUNT", "GIT_CONFIG_VALUE_"))
        }
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


@dataclass
class ProcessResult:
    code: int | None
    stdout: str
    stderr: str
    timed_out: bool

    def report(self) -> str:
        parts = []
        if self.timed_out:
            parts.append("Stopped: it ran past the time limit.")
        else:
            parts.append(f"Exit code: {self.code}")
        if self.stdout.strip():
            parts.append("Output:\n" + _tail(self.stdout))
        if self.stderr.strip():
            parts.append("Errors:\n" + _tail(self.stderr))
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        return "\n".join(parts)


def _tail(text: str, limit: int = MAX_OUTPUT) -> str:
    # Keep the end: tracebacks and test summaries are at the bottom.
    return text if len(text) <= limit else f"... [{len(text) - limit} characters cut]\n" + text[-limit:]


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()


def run_process(args: list[str], cwd: Path, timeout: float, stdin: str | None = None) -> ProcessResult:
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            args,
            cwd=str(cwd),
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=safe_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
    except FileNotFoundError as exc:
        raise ToolError(f"Couldn't start {args[0]}: {exc}") from exc
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
        return ProcessResult(proc.returncode, out, err, False)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        out, err = proc.communicate()
        return ProcessResult(None, out or "", err or "", True)


def shell_args(command: str, shell: str) -> list[str]:
    if shell == "powershell":
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
    if shell == "pwsh":
        return ["pwsh", "-NoProfile", "-NonInteractive", "-Command", command]
    if shell == "cmd":
        return ["cmd", "/d", "/c", command]
    return ["/bin/sh", "-c", command]


def default_shell() -> str:
    return "powershell" if os.name == "nt" else "sh"


def make_code_tools(workspace: Workspace, shell: str = "", default_timeout: float = 60.0) -> list[Tool]:
    shell = shell or default_shell()

    def folder(path: str) -> Path:
        p = workspace.resolve(path or ".")
        if not p.is_dir():
            raise ToolError(f"{p} is not a folder")
        return p

    def run_python(code: str, timeout: int = 30, cwd: str = "") -> ToolResult:
        with tempfile.TemporaryDirectory(prefix="aureon-run-") as tmp:
            script = Path(tmp) / "snippet.py"
            script.write_text(code, encoding="utf-8")
            where = folder(cwd) if cwd else Path(tmp)
            result = run_process([sys.executable, "-I", str(script)], where, min(timeout, 600))
        return ToolResult(not result.timed_out and result.code == 0, result.report())

    def run_command(command: str, cwd: str = ".", timeout: int = 0) -> ToolResult:
        result = run_process(shell_args(command, shell), folder(cwd), min(timeout or default_timeout, 900))
        return ToolResult(not result.timed_out and result.code == 0, result.report())

    def run_tests(path: str = ".", args: str = "", timeout: int = 300) -> ToolResult:
        where = folder(path)
        extra = shlex.split(args, posix=os.name != "nt") if args else []
        result = run_process([sys.executable, "-m", "pytest", "-q", *extra], where, min(timeout, 1800))
        ok = not result.timed_out and result.code == 0
        if result.code == 5:
            return ToolResult(False, "pytest found no tests here.\n" + result.report())
        return ToolResult(ok, ("All tests passed.\n" if ok else "") + result.report())

    def git_info(path: str = ".", what: str = "status", ref: str = "") -> ToolResult:
        commands = {
            "status": ["status", "--short", "--branch"],
            "diff": ["diff", "--no-ext-diff", "--stat", "--patch"] + ([ref] if ref else []),
            "staged": ["diff", "--no-ext-diff", "--cached"],
            "log": ["log", "--oneline", "-n", "20"] + ([ref] if ref else []),
            "branch": ["branch", "-vv"],
            "show": ["show", "--no-ext-diff", "--stat", ref or "HEAD"],
        }
        if ref.startswith("-"):
            raise ToolError("ref can't start with '-'")
        result = run_process(["git", "--no-pager", *commands[what]], folder(path), 30)
        return ToolResult(result.code == 0, result.stdout.strip() or result.stderr.strip() or "(nothing)")

    def code_preview(args: dict) -> str:
        code = args.get("code", "")
        lines = code.splitlines()
        shown = "\n".join(lines[:40]) + (f"\n... {len(lines) - 40} more lines" if len(lines) > 40 else "")
        return f"Python code to run:\n{shown}"

    return [
        Tool(
            "run_python",
            "Run a Python snippet in a separate process and return its output. Good for calculations, "
            "data processing and trying code.",
            run_python,
            params(
                ["code"],
                code=("string", "Python source to run"),
                timeout=("integer", "Seconds before it is stopped (default 30)"),
                cwd=("string", "Folder to run in (default: a temporary folder)"),
            ),
            risk="execute",
            category="code",
            target=lambda a: "python: " + (a.get("code", "").strip().splitlines() or [""])[0][:120],
            preview=code_preview,
        ),
        Tool(
            "run_command",
            f"Run a {shell} command in a folder and return its output (build, git, npm, scripts).",
            run_command,
            params(
                ["command"],
                command=("string", "The command line"),
                cwd=("string", "Folder to run in (default: the workspace)"),
                timeout=("integer", f"Seconds before it is stopped (default {int(default_timeout)})"),
            ),
            risk="execute",
            category="code",
            target=lambda a: a.get("command", ""),
            preview=lambda a: f"In {folder(a.get('cwd', '.'))}:\n{a.get('command', '')}",
        ),
        Tool(
            "run_tests",
            "Run a Python project's tests with pytest and return the results.",
            run_tests,
            params(
                [],
                path=("string", "Project folder (default: the workspace)"),
                args=("string", "Extra pytest arguments, e.g. tests/test_api.py -k login"),
                timeout=("integer", "Seconds before it is stopped (default 300)"),
            ),
            risk="execute",
            category="code",
            target=lambda a: f"pytest {workspace.resolve(a.get('path', '.'))} {a.get('args', '')}".strip(),
        ),
        Tool(
            "git_info",
            "Look at a git repository without changing it: status, diff, staged, log, branch or show.",
            git_info,
            params(
                [],
                path=("string", "Repository folder (default: the workspace)"),
                what=(
                    "string",
                    "What to show",
                    {"enum": ["status", "diff", "staged", "log", "branch", "show"]},
                ),
                ref=("string", "Optional commit, branch or file for diff, log and show"),
            ),
            risk="read",
            category="code",
            target=lambda a: str(workspace.resolve(a.get("path", "."))),
        ),
    ]
