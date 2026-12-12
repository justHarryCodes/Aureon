import json

from aureon.agents.loop import ToolAgent
from aureon.agents.planner import Orchestrator, Plan, PlanStep, TaskStore, parse_plan
from aureon.llm import LLMTurn, Message, ToolCall
from aureon.tools.base import Tool, params
from aureon.tools.executor import ToolExecutor
from aureon.tools.permissions import Decision, PermissionPolicy
from aureon.tools.registry import ToolRegistry
from tests.conftest import FakeLLM


def call(tool, **arguments):
    return json.dumps({"tool": tool, "arguments": arguments})


def _registry():
    seen = []

    def note(text: str) -> str:
        seen.append(text)
        return f"noted {text}"

    registry = ToolRegistry(
        [
            Tool(
                "note",
                "Write a note.",
                note,
                params(["text"], text=("string", "")),
                risk="read",
                category="files",
            ),
            Tool(
                "lookup", "Look up.", lambda q="": f"found {q}", params([], q=("string", "")), category="web"
            ),
        ]
    )
    return registry, seen


def _executor(registry):
    return ToolExecutor(registry, PermissionPolicy(auto_allow_risks=("read",)))


def test_tool_agent_runs_tools_then_answers():
    registry, seen = _registry()
    llm = FakeLLM([call("note", text="milk"), "I noted milk."])
    events = []
    result = ToolAgent(llm, _executor(registry), registry.all()).run(
        [Message("user", "remember milk")], on_status=lambda e, d: events.append(e)
    )
    assert result.text == "I noted milk." and seen == ["milk"]
    assert [s.tool for s in result.steps] == ["note"] and events == ["tool"]
    assert "noted milk" in llm.calls[1][-1].content  # the tool result went back to the model


def test_tool_agent_blocks_repeats_unknown_tools_and_stops():
    registry, seen = _registry()
    llm = FakeLLM([call("note", text="a")] * 3 + [call("lookup", q="x")] * 10 + ["Final."])
    result = ToolAgent(llm, _executor(registry), registry.all(), max_steps=6).run([Message("user", "go")])
    assert seen == ["a", "a"]
    assert "already ran this exact call" in result.steps[2].output
    assert result.stopped_early
    assert llm.calls[-1][-1].content.startswith("You've used the maximum")


def test_tool_agent_refuses_tools_it_was_not_given():
    registry, _ = _registry()

    class NativeLLM(FakeLLM):
        def chat_tools(self, messages, tools, **kw):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return LLMTurn("", [ToolCall("rm_rf", {})])
            return LLMTurn("Couldn't do that.")

    result = ToolAgent(NativeLLM(), _executor(registry), registry.select(names=["note"])).run(
        [Message("user", "go")]
    )
    assert "isn't available" in result.steps[0].output and result.text == "Couldn't do that."


def test_parse_plan_cleans_up_model_output():
    plan = parse_plan(
        "Fix the bug",
        'Plan:\n{"steps": [{"title": "Find it", "specialist": "coder",'
        ' "instructions": "look"}, {"title": "Celebrate", "specialist": "party"}, 7]}',
    )
    assert [(s.title, s.specialist) for s in plan.steps] == [("Find it", "coder"), ("Celebrate", "general")]
    assert parse_plan("Do X", "not json").steps[0].instructions == "Do X"


def test_orchestrator_runs_each_step_and_saves_the_task(store):
    registry, seen = _registry()
    tasks = TaskStore(store.db, store._lock)
    llm = FakeLLM(
        [
            '{"steps": [{"title": "Look", "specialist": "researcher", "instructions": "find x"},'
            ' {"title": "Write", "specialist": "general", "instructions": "note it"}]}',
            call("lookup", q="x"),
            "Found x.",
            call("note", text="x"),
            "Wrote it down.",
            "All done: found x and noted it.",
        ]
    )
    events = []
    result = Orchestrator(llm, registry, _executor(registry), tasks).run(
        "Find x and note it", on_status=lambda e, d: events.append(e)
    )
    assert result.status == "done" and result.summary.startswith("All done")
    assert [s.status for s in result.plan.steps] == ["done", "done"] and seen == ["x"]
    assert events[:2] == ["planning", "plan"] and events[-1] == "task_done"
    saved = tasks.recent()[0]
    assert saved["goal"] == "Find x and note it" and saved["status"] == "done"
    assert saved["plan"][1]["tools_used"] == ["note"]
    # The second step's prompt carried the first step's report.
    assert any("Found x." in m.content for m in llm.calls[3] if m.role == "system")


def test_orchestrator_can_be_cancelled_before_it_starts(store):
    registry, _ = _registry()
    plan = Plan("x", [PlanStep("Do it", "general", "do it")])
    result = Orchestrator(FakeLLM(), registry, _executor(registry)).run(
        "x", approve_plan=lambda p: False, plan=plan
    )
    assert result.status == "cancelled"


def test_assistant_uses_tools_and_reports_files(make_tool_assistant, tool_settings):
    assistant, approver = make_tool_assistant(
        [call("write_file", path="hello.txt", content="hi"), "I created hello.txt."]
    )
    reply = assistant.ask("make hello.txt")
    assert reply.text == "I created hello.txt." and reply.tools_used == ["write_file"]
    assert (tool_settings.workspace / "hello.txt").read_text() == "hi"
    assert approver.requests[0].tool == "write_file" and "+hi" in approver.requests[0].preview
    assert reply.files == [str((tool_settings.workspace / "hello.txt").resolve())]


def test_assistant_respects_a_no(make_tool_assistant, tool_settings):
    assistant, approver = make_tool_assistant(
        [call("run_command", command="del /q *"), "Okay, I didn't delete anything."], decision=Decision.DENY
    )
    reply = assistant.ask("clean up the folder")
    assert reply.text == "Okay, I didn't delete anything."
    assert approver.requests and approver.requests[0].risk == "execute"
    entries = assistant.toolbox.audit.recent(5)
    assert entries[0].tool == "run_command" and not entries[0].allowed


def test_reads_run_without_asking(make_tool_assistant, tool_settings):
    assistant, approver = make_tool_assistant([call("list_directory"), "Your workspace is empty."])
    assert assistant.ask("what's in my workspace?").tools_used == ["list_directory"]
    assert approver.requests == []
