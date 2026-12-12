"""Builds Aureon's tools, permission policy, audit log, planner and workflows from settings."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .agents.planner import Orchestrator, TaskStore
from .config import Settings
from .llm import LLMProvider
from .memory import KnowledgeBase, MemoryStore
from .tools.audit import AuditLog
from .tools.base import Tool, ToolResult, params
from .tools.code import make_code_tools
from .tools.documents import make_document_tools
from .tools.executor import ToolExecutor
from .tools.files import Workspace, make_file_tools
from .tools.permissions import Approver, PermissionPolicy
from .tools.registry import ToolRegistry
from .tools.research import WebResearcher
from .tools.web import make_web_tools
from .workflows import WorkflowRunner, WorkflowStore, make_workflow_tools

if TYPE_CHECKING:
    from .agent import Assistant

log = logging.getLogger(__name__)


@dataclass
class Toolbox:
    registry: ToolRegistry
    policy: PermissionPolicy
    executor: ToolExecutor
    audit: AuditLog | None
    workspace: Workspace
    orchestrator: Orchestrator
    workflows: WorkflowStore
    tasks: TaskStore | None
    max_steps: int = 12
    assistant: Assistant | None = None
    # Where tools that run long jobs (run_task) report progress during the current request.
    on_status: Callable[[str, dict], None] = field(default=lambda event, data: None)

    def set_approver(self, approver: Approver | None) -> None:
        self.policy.approver = approver

    def workflow_runner(self) -> WorkflowRunner:
        def ask(prompt: str) -> str:
            if self.assistant is None:
                return ""
            return self.assistant.ask(prompt, extract_in_background=False, learn=False, log_turn=False).text

        def run_task(goal: str) -> str:
            return self.orchestrator.run(goal, on_status=self.on_status).summary

        return WorkflowRunner(self.executor, ask, run_task)


def make_knowledge_tools(knowledge: KnowledgeBase, current_project: Callable[[], str | None]) -> list[Tool]:
    def search_knowledge(query: str, project: str = "", k: int = 6) -> ToolResult:
        hits = knowledge.search(query, project=project or current_project(), k=k)
        if not hits:
            return ToolResult(True, "Nothing relevant in the knowledge base.")
        return ToolResult(
            True, "\n\n".join(f"[{h.document_title}] (score {h.score:.2f})\n{h.content}" for h in hits)
        )

    return [
        Tool(
            "search_knowledge",
            "Search the user's personal knowledge base (their added notes, documents and code).",
            search_knowledge,
            params(
                ["query"],
                query=("string", "What to look for"),
                project=("string", "Project to search (default: the current one)"),
                k=("integer", "How many passages (default 6)"),
            ),
            risk="read",
            category="knowledge",
            target=lambda a: a.get("query", ""),
        )
    ]


def build_toolbox(
    settings: Settings,
    llm: LLMProvider,
    store: MemoryStore,
    knowledge: KnowledgeBase,
    researcher: WebResearcher | None = None,
    approver: Approver | None = None,
    browser_backend=None,
    screen_backend=None,
) -> Toolbox:
    workspace = Workspace(settings.workspace)
    workspace.root.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry()
    registry.extend(make_file_tools(workspace))
    registry.extend(make_code_tools(workspace, settings.code_shell, settings.code_timeout))
    registry.extend(make_document_tools(workspace, llm))
    if researcher is not None:
        registry.extend(make_web_tools(researcher))

    shots = settings.data_dir / "screenshots"
    if settings.browser_enabled:
        from .tools.browser import PlaywrightBackend, make_browser_tools

        backend = browser_backend or PlaywrightBackend(settings.browser_headless, settings.browser_channel)
        registry.extend(make_browser_tools(backend, shots))
    if settings.screen_enabled:
        from .tools.screen import DesktopBackend, make_screen_tools

        registry.extend(
            make_screen_tools(screen_backend or DesktopBackend(), shots, vision=llm.describe_image)
        )

    policy = PermissionPolicy(settings.tool_allowlist, settings.tool_denylist, approver)
    audit = AuditLog(store.db, store._lock)
    executor = ToolExecutor(registry, policy, audit)
    tasks = TaskStore(store.db, store._lock)
    workflows = WorkflowStore(settings.data_dir / "workflows")

    toolbox_ref: dict[str, Toolbox] = {}

    def context(goal: str) -> str:
        box = toolbox_ref.get("box")
        return box.assistant.context_block(goal) if box and box.assistant else ""

    orchestrator = Orchestrator(
        llm, registry, executor, tasks, context_prompt=context, max_steps_per_agent=settings.max_tool_steps
    )
    box = Toolbox(
        registry,
        policy,
        executor,
        audit,
        workspace,
        orchestrator,
        workflows,
        tasks,
        max_steps=settings.max_tool_steps,
    )
    toolbox_ref["box"] = box

    registry.extend(make_knowledge_tools(knowledge, lambda: box.assistant.project if box.assistant else None))
    registry.extend(make_workflow_tools(workflows, box.workflow_runner))

    def run_task(goal: str) -> ToolResult:
        result = orchestrator.run(goal, on_status=box.on_status)
        steps = "; ".join(f"{s.title}: {s.status}" for s in result.plan.steps)
        return ToolResult(
            result.status != "failed",
            f"Task {result.status}. Steps: {steps}\n\n{result.summary}",
            data={"sources": result.sources},
            files=result.files,
        )

    registry.register(
        Tool(
            "run_task",
            "Plan and carry out a multi-step job with specialist agents (researcher, software engineer, "
            "computer operator, analyst): building or debugging software, research reports, document "
            "analysis, multi-step computer work. Each action inside still asks for approval as usual.",
            run_task,
            params(["goal"], goal=("string", "The whole job, with every detail the user gave")),
            risk="read",
            category="tasks",
            target=lambda a: a.get("goal", "")[:200],
        )
    )
    log.info("Loaded %d tools; workspace is %s", len(registry), workspace.root)
    return box


def workspace_note(box: Toolbox) -> str:
    return f"Your workspace folder (where relative paths point) is {Path(box.workspace.root)}."
