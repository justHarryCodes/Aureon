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


def cmd_chat(args, settings: Settings) -> None:
    from .runtime import build

    app = build(settings)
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
