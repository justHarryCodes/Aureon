import json

import pytest

from aureon.learning import CorrectionLearner, EvalCase, LearningStore, check_case, run_evals
from aureon.tools.permissions import Decision
from aureon.voice.loop import parse_approval
from aureon.workflows import Workflow, WorkflowRunner, WorkflowStore, fill, make_workflow_tools


def call(tool, **arguments):
    return json.dumps({"tool": tool, "arguments": arguments})


# ---- workflows ---------------------------------------------------------------


def test_fill_and_validation():
    assert fill({"a": "{{x}}-{{last}}", "b": ["{{y}}"]}, {"x": "1", "last": "z"}) == {
        "a": "1-z",
        "b": ["{{y}}"],
    }
    with pytest.raises(ValueError):
        Workflow("w", steps=[{"tool": "a", "prompt": "b"}]).validate()
    with pytest.raises(ValueError):
        Workflow("w").validate()


def test_store_saves_lists_and_deletes(tmp_path):
    store = WorkflowStore(tmp_path / "wf")
    store.save(Workflow("Morning Check", "status", ["repo"], [{"prompt": "hi {{repo}}"}]))
    (tmp_path / "wf" / "broken.json").write_text("{not json")
    assert [w.name for w in store.list()] == ["Morning Check"]
    assert store.get("morning check").inputs == ["repo"]
    assert store.delete("Morning Check") and store.list() == []


def test_runner_chains_tools_prompts_and_tasks(make_tool_assistant, tool_settings):
    assistant, approver = make_tool_assistant(["Summary of the notes."])
    box = assistant.toolbox
    (tool_settings.workspace / "notes.txt").write_text("buy milk")
    workflow = Workflow(
        "daily",
        inputs=["file"],
        steps=[
            {"tool": "read_file", "arguments": {"path": "{{file}}"}},
            {"prompt": "Summarise: {{last}}"},
            {"tool": "write_file", "arguments": {"path": "summary.txt", "content": "{{step2}}"}},
        ],
    )
    run = box.workflow_runner().run(workflow, {"file": "notes.txt"})
    assert run.ok, run.error
    assert "buy milk" in run.outputs[0] and run.outputs[1] == "Summary of the notes."
    assert (tool_settings.workspace / "summary.txt").read_text() == "Summary of the notes."
    assert [r.tool for r in approver.requests] == ["write_file"]  # the write still asked


def test_runner_stops_on_failure_and_missing_inputs(make_tool_assistant):
    assistant, _ = make_tool_assistant(decision=Decision.DENY)
    runner = assistant.toolbox.workflow_runner()
    assert "Missing inputs: x" in runner.run(Workflow("w", inputs=["x"], steps=[{"prompt": "hi"}])).error
    run = runner.run(
        Workflow(
            "w",
            steps=[{"tool": "write_file", "arguments": {"path": "a", "content": "b"}}, {"prompt": "never"}],
        )
    )
    assert not run.ok and len(run.outputs) == 1 and "Not allowed" in run.outputs[0]


def test_workflow_tools(tmp_path):
    store = WorkflowStore(tmp_path)
    runner = WorkflowRunner(executor=None, ask=lambda p: p.upper())
    tools = {t.name: t for t in make_workflow_tools(store, lambda: runner)}
    saved = tools["save_workflow"].func(name="shout", steps_json='[{"prompt": "hi {{who}}"}]', inputs="who")
    assert saved.ok and tools["save_workflow"].risk == "write"
    assert "shout" in tools["list_workflows"].func()
    assert "HI ADA" in tools["run_workflow"].func(name="shout", inputs_json='{"who": "ada"}').output


# ---- learning ----------------------------------------------------------------


def test_lessons_are_stored_merged_and_found(store):
    learning = LearningStore(store)
    first = learning.add_lesson("Use PowerShell commands, not bash", "running commands on Windows")
    again = learning.add_lesson("Use PowerShell commands, not bash", "running commands on Windows")
    assert first == again and len(learning.list_lessons()) == 1
    learning.add_lesson("Keep answers under five sentences")
    hits = learning.relevant("run a PowerShell command on Windows")
    assert hits and hits[0].lesson.startswith("Use PowerShell")
    assert learning.delete_lesson(first) and len(learning.list_lessons()) == 1


def test_corrections_become_lessons_and_are_used(make_tool_assistant):
    lesson_json = '{"correction": true, "lesson": "Call the user Harry", "situation": "greetings"}'
    assistant, _ = make_tool_assistant(
        ["Hello there.", "Sorry, Harry."], fast_reply=lesson_json, learning=True
    )
    assistant.ask("say hello", extract_in_background=False)
    second = assistant.ask("No, call me Harry next time", extract_in_background=False)
    assert second.learned == "Call the user Harry"
    assert "Call the user Harry" in assistant.system_prompt("greetings: what should you call the user?", None)


def test_small_talk_is_not_a_correction():
    assert not CorrectionLearner.looks_like_correction("what's the weather?")
    assert CorrectionLearner.looks_like_correction("actually I meant the other file")


def test_bad_rating_with_reason_teaches_a_lesson(make_tool_assistant):
    assistant, _ = make_tool_assistant(
        ["Long answer."], fast_reply='{"lesson": "Be brief", "situation": "any answer"}', learning=True
    )
    assistant.ask("explain git", extract_in_background=False)
    assert assistant.rate_last(0.0, "too long") == "Be brief"
    assert assistant.learning.summary("reply").count == 1


def test_eval_harness_scores_cases(make_tool_assistant):
    assistant, _ = make_tool_assistant([call("list_directory"), "The folder is empty.", "391"], learning=True)
    cases = [
        EvalCase("lists", "what's in my workspace?", expect_any=["empty"], expect_tool="list_directory"),
        EvalCase("maths", "17*23?", expect_all=["391"], forbid=["390"]),
    ]
    run_id, results = run_evals(assistant, cases, assistant.learning)
    assert [r.passed for r in results] == [True, True]
    assert assistant.learning.eval_runs()[0]["run_id"] == run_id


def test_check_case_explains_failures():
    case = EvalCase("x", "p", expect_all=["a"], forbid=["b"], expect_regex=r"\d", expect_tool="t")
    assert len(check_case(case, "b", [])) == 4


# ---- voice approvals ---------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "decision"),
    [
        ("yes go ahead", Decision.ALLOW),
        ("sure, always", Decision.ALLOW_SESSION),
        ("no don't", Decision.DENY),
        ("yes... actually wait", Decision.DENY),
        ("no problem", Decision.ALLOW),
        ("what was that?", None),
    ],
)
def test_parse_approval(said, decision):
    assert parse_approval(said) == decision
