"""Command line: `aureon` opens the desktop app; see `aureon --help` for more."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .config import Settings


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "faster_whisper", "primp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_desktop(args, settings: Settings) -> None:
    from .runtime import build
    from .ui.desktop import run_desktop

    run_desktop(build(settings), browser=args.browser)


def _print_tool_event(event: str, data: dict) -> None:
    if event == "tool_start":
        print(f"   [{data.get('summary', data.get('tool'))}]")
    elif event == "tool_denied":
        print(f"   [not done: {data.get('tool')} - {data.get('reason')}]")
    elif event == "step":
        print(f"-- step {data.get('index')}: {data.get('title')} ({data.get('specialist')})")


def _console_tools(app) -> None:
    """In the terminal, ask approvals with y/n prompts and show what tools are doing."""
    from .tools.permissions import console_approver

    if app.toolbox is not None:
        app.toolbox.set_approver(console_approver)
        app.toolbox.executor.on_event = _print_tool_event


def cmd_chat(args, settings: Settings) -> None:
    from .runtime import build

    app = build(settings)
    _console_tools(app)
    name = settings.assistant_name
    print(f"{name} (text mode). Type 'exit' to quit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        if text.lower() in {"/good", "/bad"} or text.lower().startswith("/bad "):
            score = 1.0 if text.lower() == "/good" else 0.0
            lesson = app.assistant.rate_last(score, text[5:].strip())
            print(f"Thanks. I'll remember: {lesson}\n" if lesson else "Thanks for the feedback.\n")
            continue
        reply = app.assistant.ask(text, project=args.project)
        print(f"{name}: {reply.text}")
        for url in reply.sources[:3]:
            print(f"   source: {url}")
        print()


def cmd_voice(args, settings: Settings) -> None:
    from .runtime import build, build_voice_loop

    app = build(settings)

    def on_event(event: str, data: dict) -> None:
        if event == "idle":
            print(f"... say '{settings.wake_words[0]}' to wake {settings.assistant_name}")
        elif event == "wake":
            print("* awake")
        elif event == "listening":
            print("  listening...")
        elif event == "heard":
            print(f"You: {data.get('text', '')}")
        elif event == "searching":
            print(f"  searching the web for: {data.get('query', '')}")
        elif event == "reply":
            print(f"{settings.assistant_name}: {data.get('text', '')}\n")
        elif event == "error":
            print(f"! {data.get('text', '')}")

    loop, mic = build_voice_loop(app, on_event)
    if app.toolbox is not None:
        app.toolbox.set_approver(loop.approve)
        app.toolbox.executor.on_event = _print_tool_event
    try:
        loop.run()
    except KeyboardInterrupt:
        loop.stop()
    finally:
        mic.stop()


def cmd_ingest(args, settings: Settings) -> None:
    from .runtime import build

    app = build(settings)
    result = app.knowledge.ingest_path(args.path, args.project)
    print(f"Added {len(result.added)}, skipped {len(result.skipped)}, failed {len(result.failed)}")
    for item in result.failed:
        print(f"  failed: {item}")


def cmd_memory(args, settings: Settings) -> None:
    from .runtime import build

    store = build(settings).store
    if args.action == "add":
        print(f"Saved memory #{store.add_memory(' '.join(args.text), kind='note', source='user')}")
    elif args.action == "forget":
        print("Forgotten." if store.delete_memory(int(args.text[0])) else "No such memory.")
    else:
        for item in store.list_memories():
            print(f"#{item.id:<4} [{item.kind}] {item.content}")


def cmd_get_voice(args, settings: Settings) -> None:
    from .voice.tts import download_piper_voice

    path = download_piper_voice(args.name, args.folder)
    print(f"Saved {path}")
    print(f"Set PIPER_VOICE={path} in your .env (the default already points here for lessac).")


def _need_toolbox(app):
    if app.toolbox is None:
        sys.exit("Tools are turned off. Set TOOLS_ENABLED=true in .env.")
    return app.toolbox


def cmd_task(args, settings: Settings) -> None:
    from .runtime import build

    app = build(settings)
    _console_tools(app)
    box = _need_toolbox(app)
    goal = " ".join(args.goal)

    def approve_plan(plan) -> bool:
        print(f"Plan for: {plan.goal}\n{plan.describe()}")
        if args.yes:
            return True
        return input("Start? [y/n]: ").strip().lower() in {"y", "yes"}

    result = box.orchestrator.run(goal, on_status=_print_tool_event, approve_plan=approve_plan)
    print(f"\n{settings.assistant_name}: {result.summary}")
    for path in result.files:
        print(f"   file: {path}")


def cmd_tools(args, settings: Settings) -> None:
    from .runtime import build

    box = _need_toolbox(build(settings))
    print(f"Workspace: {box.workspace.root}\n")
    for tool in sorted(box.registry.all(), key=lambda t: (t.category, t.name)):
        gate = "runs freely" if tool.risk == "read" else "asks first"
        print(f"{tool.category:<10} {tool.name:<20} {tool.risk:<8} {gate}")
    if box.policy.allowlist:
        print("\nAllowlist: " + "; ".join(box.policy.allowlist))
    if box.policy.denylist:
        print("Denylist: " + "; ".join(box.policy.denylist))


def cmd_audit(args, settings: Settings) -> None:
    from .runtime import build

    box = _need_toolbox(build(settings))
    for entry in reversed(box.audit.recent(args.limit) if box.audit else []):
        outcome = ("done" if entry.ok else "failed") if entry.allowed else "NOT ALLOWED"
        print(f"{entry.at}  {entry.tool:<18} {outcome:<11} {entry.target[:70]}  ({entry.reason})")


def cmd_workflow(args, settings: Settings) -> None:
    import json

    from .runtime import build

    app = build(settings)
    _console_tools(app)
    box = _need_toolbox(app)
    if args.action == "list" or not args.name:
        items = box.workflows.list()
        print("\n".join(f"{w.name}: {w.description}" for w in items) or "No workflows saved yet.")
        return
    workflow = box.workflows.get(args.name)
    if workflow is None:
        sys.exit(f"No workflow called {args.name}")
    if args.action == "show":
        print(json.dumps(workflow.__dict__, indent=2))
    elif args.action == "delete":
        box.workflows.delete(args.name)
        print("Deleted.")
    else:
        inputs = dict(item.split("=", 1) for item in args.inputs if "=" in item)
        run = box.workflow_runner().run(workflow, inputs, on_status=_print_tool_event)
        for number, output in enumerate(run.outputs, 1):
            print(f"-- step {number}\n{output}\n")
        if not run.ok:
            sys.exit(f"Stopped: {run.error}")


def cmd_lessons(args, settings: Settings) -> None:
    from .runtime import build

    learning = build(settings).learning
    if learning is None:
        sys.exit("Learning is turned off. Set LEARNING_ENABLED=true in .env.")
    if args.action == "add":
        print(f"Saved lesson #{learning.add_lesson(' '.join(args.text), source='user')}")
    elif args.action == "forget":
        print("Forgotten." if learning.delete_lesson(int(args.text[0])) else "No such lesson.")
    else:
        for lesson in learning.list_lessons():
            print(f"#{lesson.id:<4} [{lesson.source}, used {lesson.uses}x] {lesson.lesson}")


def cmd_eval(args, settings: Settings) -> None:
    from pathlib import Path

    from .learning import load_cases, run_evals
    from .runtime import build
    from .tools.permissions import deny_all

    app = build(settings)
    if app.toolbox is not None:
        app.toolbox.set_approver(deny_all)  # evaluations never change anything
    path = Path(args.cases) if args.cases else Path(__file__).parent / "evals" / "basic.json"
    cases = load_cases(path)
    print(f"Running {len(cases)} checks from {path}...\n")
    run_id, results = run_evals(app.assistant, cases, app.learning)
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        print(f"{mark}  {result.case}" + ("" if result.passed else f"  ({'; '.join(result.problems)})"))
    passed = sum(r.passed for r in results)
    print(f"\n{passed}/{len(results)} passed (run {run_id}).")
    if app.learning is not None:
        runs = app.learning.eval_runs(5)
        if len(runs) > 1:
            print("Recent runs: " + ", ".join(f"{r['pass_rate']:.0%}" for r in runs))


def cmd_doctor(args, settings: Settings) -> None:
    from .doctor import run_doctor

    sys.exit(run_doctor(settings))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aureon", description="Aureon, your personal assistant")
    parser.add_argument("--version", action="version", version=f"aureon {__version__}")
    parser.add_argument("--env", default=".env", help="path to your .env file")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    sub = parser.add_subparsers(dest="command")

    desktop = sub.add_parser("desktop", help="open the desktop app (default)")
    desktop.add_argument("--browser", action="store_true", help="use your browser, not a window")
    desktop.set_defaults(func=cmd_desktop)

    chat = sub.add_parser("chat", help="talk by typing in the terminal")
    chat.add_argument("--project", default=None)
    chat.set_defaults(func=cmd_chat)

    voice = sub.add_parser("voice", help="hands-free voice mode in the terminal")
    voice.set_defaults(func=cmd_voice)

    ingest = sub.add_parser("ingest", help="add a file or folder to the knowledge base")
    ingest.add_argument("path")
    ingest.add_argument("--project", default=None, help="file it under a project")
    ingest.set_defaults(func=cmd_ingest)

    memory = sub.add_parser("memory", help="list, add or forget memories")
    memory.add_argument("action", choices=["list", "add", "forget"], nargs="?", default="list")
    memory.add_argument("text", nargs="*")
    memory.set_defaults(func=cmd_memory)

    get_voice = sub.add_parser("get-voice", help="download a free Piper voice")
    get_voice.add_argument("name", nargs="?", default="en_US-lessac-medium")
    get_voice.add_argument("--folder", default="./models/piper")
    get_voice.set_defaults(func=cmd_get_voice)

    task = sub.add_parser("task", help="plan and carry out a multi-step task")
    task.add_argument("goal", nargs="+")
    task.add_argument("--yes", action="store_true", help="start without confirming the plan")
    task.set_defaults(func=cmd_task)

    tools = sub.add_parser("tools", help="list Aureon's tools and which ones ask first")
    tools.set_defaults(func=cmd_tools)

    audit = sub.add_parser("audit", help="show the log of actions Aureon tried")
    audit.add_argument("-n", "--limit", type=int, default=30)
    audit.set_defaults(func=cmd_audit)

    workflow = sub.add_parser("workflow", help="list, show, run or delete saved workflows")
    workflow.add_argument("action", choices=["list", "show", "run", "delete"], nargs="?", default="list")
    workflow.add_argument("name", nargs="?")
    workflow.add_argument("inputs", nargs="*", help="inputs as name=value")
    workflow.set_defaults(func=cmd_workflow)

    lessons = sub.add_parser("lessons", help="list, add or forget lessons from your corrections")
    lessons.add_argument("action", choices=["list", "add", "forget"], nargs="?", default="list")
    lessons.add_argument("text", nargs="*")
    lessons.set_defaults(func=cmd_lessons)

    evaluate = sub.add_parser("eval", help="run quality checks and track the score over time")
    evaluate.add_argument("--cases", help="a JSON file of checks (default: the built-in set)")
    evaluate.set_defaults(func=cmd_eval)

    doctor = sub.add_parser("doctor", help="check your setup")
    doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    settings = Settings.from_env(args.env)
    if not getattr(args, "func", None):
        args = parser.parse_args([*(argv or sys.argv[1:]), "desktop"])
    args.func(args, settings)


if __name__ == "__main__":
    main()
