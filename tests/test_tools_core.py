import sqlite3

import pytest

from aureon.tools.audit import AuditLog
from aureon.tools.base import Tool, ToolError, ToolResult, params, validate_arguments
from aureon.tools.executor import ToolExecutor
from aureon.tools.permissions import (
    ActionRequest,
    Decision,
    PermissionPolicy,
    is_sensitive,
    matches,
)
from aureon.tools.registry import ToolRegistry
from tests.conftest import RecordingApprover


def _tool(name="do_thing", risk="read", func=None, **kw):
    return Tool(
        name,
        "Do a thing.",
        func or (lambda path="": f"did {path}"),
        params([], path=("string", "Where")),
        risk=risk,
        target=lambda a: a.get("path", ""),
        **kw,
    )


def _request(tool="do_thing", risk="write", target="C:/code/app/main.py"):
    return ActionRequest(tool, risk, target, "do a thing", {})


# ---- arguments ----------------------------------------------------------------

def test_validate_coerces_and_checks():
    tool = Tool(
        "t",
        "",
        lambda **k: k,
        params(["n"], n=("integer", ""), flag=("boolean", ""), mode=("string", "", {"enum": ["a", "b"]})),
    )
    assert validate_arguments(tool, {"n": "3", "flag": "yes", "junk": 1}) == {"n": 3, "flag": True}
    with pytest.raises(ToolError, match="Missing"):
        validate_arguments(tool, {})
    with pytest.raises(ToolError, match="integer"):
        validate_arguments(tool, {"n": "three"})
    with pytest.raises(ToolError, match="one of"):
        validate_arguments(tool, {"n": 1, "mode": "c"})


def test_registry_select_and_specs():
    registry = ToolRegistry([_tool("a"), Tool("b", "", lambda: "", category="web")])
    assert [t.name for t in registry.select(categories=["web"])] == ["b"]
    assert [t.name for t in registry.select(names=["a"])] == ["a"]
    assert registry.specs()[0]["name"] == "a"
    with pytest.raises(ValueError):
        registry.register(_tool("a"))


# ---- permissions --------------------------------------------------------------

def test_read_runs_without_asking_but_sensitive_reads_ask():
    approver = RecordingApprover(Decision.DENY)
    policy = PermissionPolicy(approver=approver)
    assert policy.check(_request(risk="read", target="C:/code/app/main.py")).allowed
    assert not approver.requests
    verdict = policy.check(_request(risk="read", target="C:/Users/me/project/.env"))
    assert not verdict.allowed and verdict.asked
    assert is_sensitive("C:\\Users\\me\\.ssh\\id_rsa")


def test_actions_ask_and_nobody_there_means_no():
    assert not PermissionPolicy().check(_request()).allowed
    approver = RecordingApprover(Decision.ALLOW)
    assert PermissionPolicy(approver=approver).check(_request()).allowed
    assert len(approver.requests) == 1


def test_allowlist_and_denylist_globs():
    policy = PermissionPolicy(
        allowlist=["do_thing:C:/code/*", "run_command:git status*"],
        denylist=["do_thing:C:/code/secret/*"],
    )
    assert policy.check(_request(target="C:\\code\\app\\main.py")).allowed
    assert policy.check(_request("run_command", "execute", "git status --short")).allowed
    assert not policy.check(_request(target="C:/code/secret/x.txt")).allowed
    assert not policy.check(_request(target="D:/elsewhere.txt")).allowed
    assert matches("browser_click:https://example.com/*", "browser_click", "https://example.com/a")


def test_destructive_commands_always_ask_even_when_allowlisted():
    approver = RecordingApprover(Decision.ALLOW_SESSION)
    policy = PermissionPolicy(allowlist=["run_command"], approver=approver)
    request = _request("run_command", "execute", "Remove-Item -Recurse -Force C:/data")
    assert policy.check(request).allowed
    assert policy.check(request).allowed
    assert len(approver.requests) == 2  # "always" is never remembered for these
    assert policy.check(_request("run_command", "execute", "git log")).allowed
    assert len(approver.requests) == 2


def test_allow_for_session_remembers_exact_target():
    approver = RecordingApprover(Decision.ALLOW_SESSION)
    policy = PermissionPolicy(approver=approver)
    assert policy.check(_request(target="C:/code/[draft]*.py")).allowed
    approver.decision = Decision.DENY
    assert policy.check(_request(target="C:/code/[draft]*.py")).allowed
    assert not policy.check(_request(target="C:/code/other.py")).allowed


def test_broken_approver_means_no():
    def broken(request):
        raise RuntimeError("window closed")

    verdict = PermissionPolicy(approver=broken).check(_request())
    assert not verdict.allowed and "failed" in verdict.reason


# ---- executor and audit ---------------------------------------------------------

@pytest.fixture
def audit():
    db = sqlite3.connect(":memory:", check_same_thread=False)
    return AuditLog(db)


def test_executor_runs_reads_and_logs(audit):
    executor = ToolExecutor(ToolRegistry([_tool()]), PermissionPolicy(), audit)
    result = executor.run("do_thing", {"path": "x"})
    assert result.ok and result.output == "did x"
    entry = audit.recent()[0]
    assert entry.tool == "do_thing" and entry.allowed and entry.ok


def test_executor_refuses_without_approval_and_logs_it(audit):
    ran = []
    tool = _tool(risk="write", func=lambda path="": ran.append(path))
    events = []
    executor = ToolExecutor(
        ToolRegistry([tool]), PermissionPolicy(), audit, on_event=lambda e, d: events.append(e)
    )
    result = executor.run("do_thing", {"path": "C:/x"})
    assert not result.ok and "Not allowed" in result.output
    assert ran == []
    assert not audit.recent()[0].allowed
    assert events == ["tool_denied"]


def test_executor_shows_preview_to_approver(audit):
    approver = RecordingApprover(Decision.ALLOW)
    tool = _tool(risk="write", preview=lambda a: f"diff for {a['path']}")
    executor = ToolExecutor(ToolRegistry([tool]), PermissionPolicy(approver=approver), audit)
    assert executor.run("do_thing", {"path": "a.txt"}).ok
    assert approver.requests[0].preview == "diff for a.txt"
    assert approver.requests[0].target == "a.txt"


def test_executor_handles_errors_bad_args_and_unknown_tools(audit):
    def boom(path=""):
        raise ValueError("kaput")

    needs = Tool("needs", "", lambda x: x, params(["x"], x=("string", "")))
    registry = ToolRegistry([_tool(func=boom), needs])
    executor = ToolExecutor(registry, PermissionPolicy(), audit)
    assert "kaput" in executor.run("do_thing", {}).output
    assert "Missing" in executor.run("needs", {}).output
    assert "no tool called" in executor.run("nope", {}).output


def test_executor_truncates_long_output(audit):
    tool = _tool(func=lambda path="": ToolResult(True, "x" * 50))
    executor = ToolExecutor(ToolRegistry([tool]), PermissionPolicy(), audit, max_output_chars=10)
    assert "40 more characters cut" in executor.run("do_thing", {}).output


def test_audit_redacts_secrets(audit):
    audit.record("t", "write", "", {"password": "hunter2", "path": "a"}, True, "ok")
    row = audit.db.execute("SELECT arguments FROM audit_log").fetchone()[0]
    assert "hunter2" not in row and "a" in row
