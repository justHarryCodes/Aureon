"""Runs tool calls safely: validate, check permission, run, record, and report back."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from .audit import AuditLog
from .base import ToolError, ToolResult, validate_arguments
from .permissions import ActionRequest, PermissionPolicy
from .registry import ToolRegistry

log = logging.getLogger(__name__)

EventCallback = Callable[[str, dict], None]


def summarize_action(tool_name: str, risk: str, target: str, description: str) -> str:
    first = description.split(".")[0].strip().rstrip(".")
    words = first[:1].lower() + first[1:] if first else tool_name.replace("_", " ")
    return f"{words}: {target}" if target else words


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        audit: AuditLog | None = None,
        max_output_chars: int = 8000,
        on_event: EventCallback | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.audit = audit
        self.max_output_chars = max_output_chars
        self.on_event = on_event or (lambda event, data: None)

    def run(self, name: str, arguments: dict | None = None, context: str = "") -> ToolResult:
        arguments = arguments or {}
        tool = self.registry.get(name)
        if tool is None:
            return ToolResult(
                False, f"There is no tool called {name}. Available: {', '.join(self.registry.names())}"
            )
        try:
            arguments = validate_arguments(tool, arguments)
        except ToolError as exc:
            return ToolResult(False, f"Invalid arguments for {name}: {exc}")

        target = tool.target_of(arguments)
        request = ActionRequest(
            tool=name,
            risk=tool.risk,
            target=target,
            summary=summarize_action(name, tool.risk, target, tool.description),
            arguments=arguments,
            preview=tool.preview_of(arguments) if tool.risk != "read" else "",
        )
        verdict = self.policy.check(request)
        if not verdict.allowed:
            self._record(request, verdict.allowed, verdict.reason, verdict.asked, context=context)
            self.on_event("tool_denied", {"tool": name, "target": target, "reason": verdict.reason})
            return ToolResult(
                False, f"Not allowed: {verdict.reason}. Don't retry this; tell the user instead."
            )

        self.on_event("tool_start", {"tool": name, "target": target, "summary": request.summary})
        started = time.monotonic()
        try:
            raw = tool.func(**arguments)
            result = raw if isinstance(raw, ToolResult) else ToolResult(True, "" if raw is None else str(raw))
        except ToolError as exc:
            result = ToolResult(False, str(exc))
        except Exception as exc:  # a broken tool must not crash the conversation
            log.exception("Tool %s failed", name)
            result = ToolResult(False, f"{type(exc).__name__}: {exc}")
        duration = int((time.monotonic() - started) * 1000)
        if len(result.output) > self.max_output_chars:
            cut = len(result.output) - self.max_output_chars
            result.output = result.output[: self.max_output_chars] + f"\n... [{cut} more characters cut]"
        self._record(
            request,
            True,
            verdict.reason,
            verdict.asked,
            ok=result.ok,
            output=result.output,
            duration_ms=duration,
            context=context,
        )
        self.on_event("tool_done", {"tool": name, "target": target, "ok": result.ok, "files": result.files})
        return result

    def _record(self, request: ActionRequest, allowed: bool, reason: str, asked: bool, **extra) -> None:
        if self.audit is None:
            return
        try:
            self.audit.record(
                request.tool, request.risk, request.target, request.arguments, allowed, reason, asked, **extra
            )
        except Exception:
            log.exception("Could not write the audit log")
