"""Settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_TRUE = {"1", "true", "yes", "on"}


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in _TRUE


def _float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except ValueError:
        return default


def _list(name: str, default: str, sep: str = ",") -> list[str]:
    return [item.strip() for item in _get(name, default).split(sep) if item.strip()]


@dataclass
class Settings:
    assistant_name: str = "Aureon"
    user_name: str = ""
    data_dir: Path = field(default_factory=lambda: Path("./data"))

    groq_api_key: str = ""
    gemini_api_key: str = ""
    llm_primary: str = "groq"
    llm_fallback: str = "gemini"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    gemini_model: str = "gemini-2.5-flash"
    gemini_fast_model: str = "gemini-2.5-flash-lite"
    temperature: float = 0.6

    embedding_backend: str = "fastembed"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    memory_auto_extract: bool = True
    default_project: str = ""

    research_enabled: bool = True

    wake_engine: str = "whisper"
    wake_words: list[str] = field(default_factory=lambda: ["aureon", "hey aureon"])
    openwakeword_model: str = "hey_jarvis"
    wake_threshold: float = 0.5

    stt_backend: str = "local"
    whisper_model: str = "base.en"
    wake_whisper_model: str = "tiny.en"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    stt_language: str = "en"
    groq_stt_model: str = "whisper-large-v3-turbo"

    tts_backend: str = "piper"
    piper_voice: str = "./models/piper/en_US-lessac-medium.onnx"

    follow_up_seconds: float = 6.0
    input_device: str = ""

    ui_host: str = "127.0.0.1"
    ui_port: int = 8765

    # Phase two: tools, permissions, agents.
    tools_enabled: bool = True
    workspace: Path = field(default_factory=lambda: Path("./workspace"))
    tool_allowlist: list[str] = field(default_factory=list)
    tool_denylist: list[str] = field(default_factory=list)
    approval_timeout: float = 120.0
    max_tool_steps: int = 12
    code_shell: str = ""
    code_timeout: float = 60.0
    browser_enabled: bool = True
    browser_headless: bool = False
    browser_channel: str = ""
    screen_enabled: bool = True
    learning_enabled: bool = True

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aureon.db"

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = ".env") -> Settings:
        """Build settings from the environment, reading ``env_file`` first if it exists."""
        if env_file and Path(env_file).exists():
            load_dotenv(env_file, override=False)
        return cls(
            assistant_name=_get("AUREON_NAME", "Aureon"),
            user_name=_get("AUREON_USER_NAME"),
            data_dir=Path(_get("AUREON_DATA_DIR", "./data")),
            groq_api_key=_get("GROQ_API_KEY"),
            gemini_api_key=_get("GEMINI_API_KEY"),
            llm_primary=_get("LLM_PRIMARY", "groq").lower(),
            llm_fallback=_get("LLM_FALLBACK", "gemini").lower(),
            groq_model=_get("GROQ_MODEL", cls.groq_model),
            groq_fast_model=_get("GROQ_FAST_MODEL", cls.groq_fast_model),
            gemini_model=_get("GEMINI_MODEL", cls.gemini_model),
            gemini_fast_model=_get("GEMINI_FAST_MODEL", cls.gemini_fast_model),
            temperature=_float("LLM_TEMPERATURE", 0.6),
            embedding_backend=_get("EMBEDDING_BACKEND", "fastembed").lower(),
            fastembed_model=_get("FASTEMBED_MODEL", cls.fastembed_model),
            memory_auto_extract=_bool("MEMORY_AUTO_EXTRACT", True),
            default_project=_get("AUREON_PROJECT"),
            research_enabled=_bool("RESEARCH_ENABLED", True),
            wake_engine=_get("WAKE_ENGINE", "whisper").lower(),
            wake_words=_list("WAKE_WORDS", "aureon,hey aureon"),
            openwakeword_model=_get("OPENWAKEWORD_MODEL", "hey_jarvis"),
            wake_threshold=_float("WAKE_THRESHOLD", 0.5),
            stt_backend=_get("STT_BACKEND", "local").lower(),
            whisper_model=_get("WHISPER_MODEL", "base.en"),
            wake_whisper_model=_get("WAKE_WHISPER_MODEL", "tiny.en"),
            whisper_device=_get("WHISPER_DEVICE", "cpu"),
            whisper_compute_type=_get("WHISPER_COMPUTE_TYPE", "int8"),
            stt_language=_get("STT_LANGUAGE", "en"),
            groq_stt_model=_get("GROQ_STT_MODEL", cls.groq_stt_model),
            tts_backend=_get("TTS_BACKEND", "piper").lower(),
            piper_voice=_get("PIPER_VOICE", cls.piper_voice),
            follow_up_seconds=_float("FOLLOW_UP_SECONDS", 6.0),
            input_device=_get("INPUT_DEVICE"),
            ui_host=_get("UI_HOST", "127.0.0.1"),
            ui_port=_int("UI_PORT", 8765),
            tools_enabled=_bool("TOOLS_ENABLED", True),
            workspace=Path(_get("AUREON_WORKSPACE", "./workspace")),
            tool_allowlist=_list("TOOL_ALLOWLIST", "", sep=";"),
            tool_denylist=_list("TOOL_DENYLIST", "", sep=";"),
            approval_timeout=_float("APPROVAL_TIMEOUT", 120.0),
            max_tool_steps=_int("MAX_TOOL_STEPS", 12),
            code_shell=_get("CODE_SHELL").lower(),
            code_timeout=_float("CODE_TIMEOUT", 60.0),
            browser_enabled=_bool("BROWSER_ENABLED", True),
            browser_headless=_bool("BROWSER_HEADLESS", False),
            browser_channel=_get("BROWSER_CHANNEL"),
            screen_enabled=_bool("SCREEN_ENABLED", True),
            learning_enabled=_bool("LEARNING_ENABLED", True),
        )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
