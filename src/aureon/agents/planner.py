"""Task planning and execution: break a goal into steps, give each step to a specialist,
carry results forward, and summarize what was done.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from ..llm import LLMError, LLMProvider, Message
from ..tools.executor import ToolExecutor
from ..tools.registry import ToolRegistry
from .loop import AgentResult, ToolAgent
from .specialists import COMMON, SPECIALISTS, specialist_menu

log = logging.getLogger(__name__)

StatusCallback = Callable[[str, dict], None]
MAX_PLAN_STEPS = 8

TASK_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT NOT NULL,
    plan TEXT,
    status TEXT NOT NULL,
    summary TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

PLAN_PROMPT = """You plan work for a personal AI assistant that can act on the user's Windows computer.
Break the user's goal into 1 to {max_steps} concrete steps, in order. Use as few steps as the
job really needs; a simple job is one step. Give each step to one specialist:
{menu}
Reply with only JSON:
{{"steps": [{{"title": "short title", "specialist": "<name>",
            "instructions": "what to do and what to report"}}]}}"""

SUMMARY_PROMPT = """You are Aureon, a personal AI assistant. Tell the user how their task went, from
the step reports below. Lead with the outcome. Then list what was done, files changed or created,
anything that failed or was not allowed, and what the user should review or decide next. Be concise
and don't claim anything the reports don't show."""


@dataclass
class PlanStep:
    title: str
    specialist: str
    instructions: str
    status: str = "pending"  # pending, running, done, failed, skipped
    result: str = ""
    tools_used: list[str] = field(default_factory=list)


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep]

    def describe(self) -> str:
        return "\n".join(
            f"{i}. {s.title} ({SPECIALISTS.get(s.specialist, SPECIALISTS['general']).title})"
            for i, s in enumerate(self.steps, 1)
        )


@dataclass
class TaskResult:
    task_id: int | None
    plan: Plan
    status: str  # done, partial, failed, cancelled
    summary: str
    files: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def parse_plan(goal: str, text: str) -> Plan:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    steps: list[PlanStep] = []
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
        for raw in (data.get("steps") or [])[:MAX_PLAN_STEPS] if isinstance(data, dict) else []:
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("title") or "").strip()
            instructions = str(raw.get("instructions") or title).strip()
            specialist = str(raw.get("specialist") or "general").strip().lower()
            if specialist not in SPECIALISTS:
                specialist = "general"
            if title or instructions:
                steps.append(PlanStep(title or instructions[:60], specialist, instructions))
    if not steps:
        steps = [PlanStep(goal[:80], "general", goal)]
    return Plan(goal, steps)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskStore:
    def __init__(self, db, lock: threading.RLock) -> None:
        self.db = db
        self._lock = lock
        with self._lock:
            self.db.executescript(TASK_SCHEMA)
            self.db.commit()

    def create(self, plan: Plan) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO tasks (goal, plan, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (plan.goal, json.dumps([asdict(s) for s in plan.steps]), "running", _now(), _now()),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def update(self, task_id: int, plan: Plan, status: str, summary: str = "") -> None:
        with self._lock:
            self.db.execute(
                "UPDATE tasks SET plan = ?, status = ?, summary = ?, updated_at = ? WHERE id = ?",
                (json.dumps([asdict(s) for s in plan.steps]), status, summary, _now(), task_id),
            )
            self.db.commit()

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT id, goal, status, summary, created_at, updated_at, plan FROM tasks"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["plan"] = json.loads(item["plan"] or "[]")
            out.append(item)
        return out


class Orchestrator:
    """Plans a goal and runs each step with the right specialist."""

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        tasks: TaskStore | None = None,
        context_prompt: Callable[[str], str] | None = None,
        max_steps_per_agent: int = 15,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.executor = executor
        self.tasks = tasks
        self.context_prompt = context_prompt or (lambda goal: "")
        self.max_steps_per_agent = max_steps_per_agent

    def plan(self, goal: str) -> Plan:
        try:
            raw = self.llm.chat(
                [
                    Message("system", PLAN_PROMPT.format(max_steps=MAX_PLAN_STEPS, menu=specialist_menu())),
                    Message("user", goal),
                ],
                temperature=0.2,
                max_tokens=900,
            )
        except LLMError as exc:
            log.warning("Planning failed, using a single step: %s", exc)
            raw = ""
        return parse_plan(goal, raw)

    def run(
        self,
        goal: str,
        on_status: StatusCallback | None = None,
        approve_plan: Callable[[Plan], bool] | None = None,
        plan: Plan | None = None,
    ) -> TaskResult:
        status = on_status or (lambda event, data: None)
        status("planning", {"goal": goal})
        plan = plan or self.plan(goal)
        status("plan", {"goal": goal, "steps": [asdict(s) for s in plan.steps]})
        if approve_plan is not None and not approve_plan(plan):
            return TaskResult(None, plan, "cancelled", "Okay, I won't start that task.")
        task_id = self.tasks.create(plan) if self.tasks else None
        files: list[str] = []
        sources: list[str] = []
        context = self.context_prompt(goal)
        for index, step in enumerate(plan.steps, 1):
            step.status = "running"
            status(
                "step",
                {"task_id": task_id, "index": index, "title": step.title, "specialist": step.specialist},
            )
            result = self._run_step(plan, index, step, context, status, task_id)
            step.result = result.text
            step.tools_used = [s.tool for s in result.steps]
            failures = [s for s in result.steps if not s.ok]
            step.status = (
                "failed"
                if (not result.text or (failures and not any(s.ok for s in result.steps)))
                else "done"
            )
            files.extend(result.files)
            sources.extend(result.sources)
            if self.tasks and task_id is not None:
                self.tasks.update(task_id, plan, "running")
        overall = (
            "done"
            if all(s.status == "done" for s in plan.steps)
            else ("failed" if all(s.status == "failed" for s in plan.steps) else "partial")
        )
        summary = self._summarize(plan, files)
        if self.tasks and task_id is not None:
            self.tasks.update(task_id, plan, overall, summary)
        status("task_done", {"task_id": task_id, "status": overall})
        return TaskResult(task_id, plan, overall, summary, sorted(set(files)), list(dict.fromkeys(sources)))

    def _run_step(self, plan: Plan, index: int, step: PlanStep, context: str, status, task_id) -> AgentResult:
        specialist = SPECIALISTS.get(step.specialist, SPECIALISTS["general"])
        tools = specialist.tools(self.registry)
        earlier = "\n\n".join(
            f"Step {i} ({s.title}) report:\n{s.result[:2500]}"
            for i, s in enumerate(plan.steps[: index - 1], 1)
            if s.result
        )
        system = "\n\n".join(
            part
            for part in (
                f"{specialist.prompt}\n\n{COMMON}",
                context,
                f"Overall goal: {plan.goal}\nFull plan:\n{plan.describe()}",
                earlier,
            )
            if part
        )
        agent = ToolAgent(self.llm, self.executor, tools, max_steps=self.max_steps_per_agent)
        try:
            return agent.run(
                [
                    Message("system", system),
                    Message("user", f"Step {index}: {step.title}\n{step.instructions}"),
                ],
                on_status=status,
                context=f"task:{task_id} step:{index}",
            )
        except LLMError as exc:
            log.warning("Step %d failed: %s", index, exc)
            return AgentResult(f"This step failed because the language model couldn't be reached: {exc}")

    def _summarize(self, plan: Plan, files: list[str]) -> str:
        reports = "\n\n".join(
            f"Step {i}: {s.title} [{s.status}]\n{s.result[:3000]}" for i, s in enumerate(plan.steps, 1)
        )
        if files:
            reports += "\n\nFiles touched: " + ", ".join(sorted(set(files)))
        try:
            return self.llm.chat(
                [Message("system", SUMMARY_PROMPT), Message("user", f"Task: {plan.goal}\n\n{reports}")],
                temperature=0.3,
                max_tokens=900,
            )
        except LLMError:
            return reports
