"""Personal workflow automation: named, repeatable sequences of steps.

A workflow is a JSON file in ``data/workflows``. Each step is one of:

- ``{"tool": "run_tests", "arguments": {"path": "{{project}}"}}``: run a tool directly
- ``{"prompt": "Summarize these results: {{last}}"}``: ask Aureon (it may use tools)
- ``{"task": "Fix the failing tests in {{project}}"}``: plan and run a multi-step task

``{{name}}`` is replaced with an input you give when running it, ``{{last}}`` with the
previous step's output, and ``{{step1}}``, ``{{step2}}``... with earlier outputs. Every
action inside a workflow goes through the same permission checks as anything else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .tools.base import Tool, ToolError, ToolResult, params
from .tools.executor import ToolExecutor

_NAME = re.compile(r"[^a-z0-9_-]+")
_VAR = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def slug(name: str) -> str:
    value = _NAME.sub("-", name.strip().lower()).strip("-")
    if not value:
        raise ValueError("A workflow needs a name with letters or numbers")
    return value[:60]


@dataclass
class Workflow:
    name: str
    description: str = ""
    inputs: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)

    def validate(self) -> None:
        if not self.steps:
            raise ValueError("A workflow needs at least one step")
        for number, step in enumerate(self.steps, 1):
            kinds = [k for k in ("tool", "prompt", "task") if step.get(k)]
            if len(kinds) != 1:
                raise ValueError(f"Step {number} needs exactly one of tool, prompt or task")
            if "arguments" in step and not isinstance(step["arguments"], dict):
                raise ValueError(f"Step {number}: arguments must be an object")


@dataclass
class WorkflowRun:
    name: str
    ok: bool
    outputs: list[str]
    error: str = ""

    @property
    def last(self) -> str:
        return self.outputs[-1] if self.outputs else ""


def fill(template, values: dict[str, str]):
    if isinstance(template, str):
        return _VAR.sub(lambda m: values.get(m.group(1), m.group(0)), template)
    if isinstance(template, list):
        return [fill(v, values) for v in template]
    if isinstance(template, dict):
        return {k: fill(v, values) for k, v in template.items()}
    return template


class WorkflowStore:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def _path(self, name: str) -> Path:
        return self.folder / f"{slug(name)}.json"

    def list(self) -> list[Workflow]:
        if not self.folder.is_dir():
            return []
        items = []
        for file in sorted(self.folder.glob("*.json")):
            try:
                items.append(self.load_file(file))
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return items

    @staticmethod
    def load_file(file: Path) -> Workflow:
        data = json.loads(file.read_text(encoding="utf-8"))
        workflow = Workflow(
            name=data.get("name") or file.stem,
            description=data.get("description", ""),
            inputs=list(data.get("inputs", [])),
            steps=list(data.get("steps", [])),
        )
        workflow.validate()
        return workflow

    def get(self, name: str) -> Workflow | None:
        path = self._path(name)
        return self.load_file(path) if path.is_file() else None

    def save(self, workflow: Workflow) -> Path:
        workflow.validate()
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(workflow.name)
        path.write_text(json.dumps(asdict(workflow), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if path.is_file():
            path.unlink()
            return True
        return False


class WorkflowRunner:
    def __init__(
        self,
        executor: ToolExecutor,
        ask: Callable[[str], str],
        run_task: Callable[[str], str] | None = None,
    ) -> None:
        self.executor = executor
        self.ask = ask
        self.run_task = run_task

    def run(
        self,
        workflow: Workflow,
        inputs: dict[str, str] | None = None,
        on_status: Callable[[str, dict], None] | None = None,
    ) -> WorkflowRun:
        status = on_status or (lambda event, data: None)
        values = {k: str(v) for k, v in (inputs or {}).items()}
        missing = [name for name in workflow.inputs if name not in values]
        if missing:
            return WorkflowRun(workflow.name, False, [], f"Missing inputs: {', '.join(missing)}")
        outputs: list[str] = []
        for number, step in enumerate(workflow.steps, 1):
            values["last"] = outputs[-1] if outputs else ""
            status("workflow_step", {"workflow": workflow.name, "index": number})
            if step.get("tool"):
                result = self.executor.run(
                    step["tool"],
                    fill(step.get("arguments", {}), values),
                    context=f"workflow:{workflow.name} step:{number}",
                )
                output = result.output
                if not result.ok and not step.get("continue_on_error"):
                    outputs.append(output)
                    return WorkflowRun(
                        workflow.name, False, outputs, f"Step {number} ({step['tool']}) failed"
                    )
            elif step.get("prompt"):
                output = self.ask(fill(step["prompt"], values))
            else:
                if self.run_task is None:
                    return WorkflowRun(workflow.name, False, outputs, "Tasks aren't available here")
                output = self.run_task(fill(step["task"], values))
            outputs.append(output)
            values[f"step{number}"] = output
        return WorkflowRun(workflow.name, True, outputs)


def make_workflow_tools(store: WorkflowStore, runner_factory: Callable[[], WorkflowRunner]) -> list[Tool]:
    def list_workflows() -> str:
        items = store.list()
        if not items:
            return "No workflows saved yet."
        return "\n".join(
            f"- {w.name}: {w.description or '(no description)'}"
            + (f" (inputs: {', '.join(w.inputs)})" if w.inputs else "")
            for w in items
        )

    def run_workflow(name: str, inputs_json: str = "{}") -> ToolResult:
        workflow = store.get(name)
        if workflow is None:
            raise ToolError(f"No workflow called {name}. Use list_workflows.")
        try:
            inputs = json.loads(inputs_json or "{}")
        except json.JSONDecodeError as exc:
            raise ToolError(f"inputs_json isn't valid JSON: {exc}") from exc
        run = runner_factory().run(workflow, inputs if isinstance(inputs, dict) else {})
        text = "\n\n".join(f"Step {i}: {o[:1500]}" for i, o in enumerate(run.outputs, 1))
        return ToolResult(run.ok, (f"Workflow stopped: {run.error}\n\n" if not run.ok else "") + text)

    def save_workflow(name: str, steps_json: str, description: str = "", inputs: str = "") -> ToolResult:
        try:
            steps = json.loads(steps_json)
        except json.JSONDecodeError as exc:
            raise ToolError(f"steps_json isn't valid JSON: {exc}") from exc
        if not isinstance(steps, list):
            raise ToolError("steps_json must be a JSON list of steps")
        workflow = Workflow(name, description, [i.strip() for i in inputs.split(",") if i.strip()], steps)
        try:
            path = store.save(workflow)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return ToolResult(True, f"Saved workflow {workflow.name} to {path}", files=[str(path)])

    return [
        Tool(
            "list_workflows",
            "List the user's saved workflows.",
            list_workflows,
            risk="read",
            category="workflows",
        ),
        Tool(
            "run_workflow",
            "Run one of the user's saved workflows. Each action inside still asks for approval as usual.",
            run_workflow,
            params(
                ["name"],
                name=("string", "Workflow name"),
                inputs_json=("string", 'Inputs as a JSON object, e.g. {"project": "C:/code/app"}'),
            ),
            risk="read",
            category="workflows",
            target=lambda a: a.get("name", ""),
        ),
        Tool(
            "save_workflow",
            "Save a repeatable workflow. steps_json is a JSON list; each step is "
            '{"tool": name, "arguments": {...}} or {"prompt": "..."} or {"task": "..."}. '
            "Use {{input_name}} and {{last}} in text.",
            save_workflow,
            params(
                ["name", "steps_json"],
                name=("string", "Short name"),
                steps_json=("string", "The steps as a JSON list"),
                description=("string", "What it does"),
                inputs=("string", "Comma-separated input names"),
            ),
            risk="write",
            category="workflows",
            target=lambda a: f"workflow {a.get('name', '')}",
            preview=lambda a: a.get("steps_json", "")[:1500],
        ),
    ]
