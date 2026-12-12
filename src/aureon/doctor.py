"""`aureon doctor`: check keys, packages, audio devices and models, with fixes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .config import Settings

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def run_doctor(settings: Settings) -> int:
    problems = 0

    def line(status: str, text: str, fix: str = "") -> None:
        nonlocal problems
        if status == FAIL:
            problems += 1
        print(f"[{status}] {text}" + (f"\n        -> {fix}" if fix else ""))

    print(f"Checking {settings.assistant_name}'s setup\n")

    keys = [n for n, k in (("Groq", settings.groq_api_key), ("Gemini", settings.gemini_api_key)) if k]
    if keys:
        line(OK, f"Language model keys: {', '.join(keys)}")
    else:
        line(FAIL, "No language model key", "Add GROQ_API_KEY or GEMINI_API_KEY to .env")

    if settings.embedding_backend == "fastembed" and not _has("fastembed"):
        line(
            WARN,
            "fastembed not installed; memory search will use keywords only",
            'pip install -e ".[embeddings]"',
        )
    else:
        line(OK, f"Memory search: {settings.embedding_backend}")

    if _has("sounddevice"):
        try:
            import sounddevice as sd

            inputs = [
                f"{i}: {d['name']}" for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
            ]
            if inputs:
                default = sd.query_devices(kind="input")["name"]
                line(OK, f"Microphones found ({len(inputs)}). Default: {default}")
                for name in inputs[:8]:
                    print(f"        {name}")
            else:
                line(FAIL, "No microphone found", "Plug in a mic and check Windows sound settings")
        except Exception as exc:
            line(FAIL, f"Audio system error: {exc}")
    else:
        line(WARN, "Voice packages not installed (text chat still works)", 'pip install -e ".[voice]"')

    if settings.stt_backend == "groq":
        line(
            OK if settings.groq_api_key else FAIL,
            "Speech-to-text: Groq Whisper",
            "" if settings.groq_api_key else "Needs GROQ_API_KEY",
        )
    elif _has("faster_whisper"):
        line(OK, f"Speech-to-text: local faster-whisper ({settings.whisper_model})")
    else:
        line(WARN, "faster-whisper not installed", 'pip install -e ".[voice]"')

    if settings.wake_engine == "openwakeword" and not _has("openwakeword"):
        line(FAIL, "openWakeWord not installed", 'pip install -e ".[voice]"')
    else:
        line(OK, f"Wake word engine: {settings.wake_engine} ({', '.join(settings.wake_words)})")

    if settings.tts_backend == "piper":
        if not (_has("piper_tts") or _has("piper")):
            line(WARN, "Piper not installed; will use Windows voices", 'pip install -e ".[voice]"')
        elif not Path(settings.piper_voice).exists():
            line(
                WARN,
                f"Piper voice missing at {settings.piper_voice}",
                "Run: aureon get-voice  (Windows voices are used until then)",
            )
        else:
            line(OK, f"Text-to-speech: Piper ({Path(settings.piper_voice).name})")
    else:
        line(OK, f"Text-to-speech: {settings.tts_backend}")

    line(
        OK if _has("webview") else WARN,
        "Desktop window" if _has("webview") else "pywebview not installed; browser will be used",
        "" if _has("webview") else 'pip install -e ".[desktop]"',
    )

    line(OK if _has("ddgs") or _has("duckduckgo_search") else WARN, "Web research (DuckDuckGo)")

    if settings.tools_enabled:
        line(OK, f"Tools on; workspace folder: {Path(settings.workspace).resolve()}")
        for module, package, what in (
            ("pypdf", "pypdf", "PDF reading"),
            ("docx", "python-docx", "Word documents"),
            ("openpyxl", "openpyxl", "Excel spreadsheets"),
        ):
            line(OK if _has(module) else WARN, what if _has(module) else f"{what}: {package} not installed",
                 "" if _has(module) else 'pip install -e ".[documents]"')
        if settings.browser_enabled:
            line(
                OK if _has("playwright") else WARN,
                "Browser automation (Playwright)" if _has("playwright") else "Playwright not installed",
                "" if _has("playwright") else 'pip install -e ".[browser]"  (uses your installed Edge)',
            )
        if settings.screen_enabled:
            ready = _has("mss") and _has("pyautogui")
            line(
                OK if ready else WARN,
                "Screen control (mss, pyautogui)" if ready else "Screen control packages not installed",
                "" if ready else 'pip install -e ".[screen]"',
            )
            if not settings.gemini_api_key:
                line(WARN, "Screen understanding needs a Gemini key", "Add GEMINI_API_KEY to .env")
        if settings.tool_allowlist:
            line(OK, f"Allowlist: {'; '.join(settings.tool_allowlist)}")
    else:
        line(WARN, "Tools are off (TOOLS_ENABLED=false): Aureon can talk but not act")
    print(f"\nData folder: {settings.data_dir.resolve()}")
    print("All good!" if problems == 0 else f"{problems} problem(s) to fix.")
    return 1 if problems else 0
