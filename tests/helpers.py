"""Small helpers shared by tool tests."""

from __future__ import annotations

from aureon.tools.executor import ToolExecutor
from aureon.tools.permissions import PermissionPolicy
from aureon.tools.registry import ToolRegistry


def runner(tools, approver=None, allow_everything=True):
    """Return run(name, **args) over these tools. By default every risk is allowed."""
    risks = ("read", "write", "execute", "control", "share", "send") if allow_everything else ("read",)
    policy = PermissionPolicy(approver=approver, auto_allow_risks=risks)
    executor = ToolExecutor(ToolRegistry(tools), policy)

    def run(name, **arguments):
        return executor.run(name, arguments)

    return run
