from aureon.config import Settings


def test_defaults_when_env_empty(monkeypatch, tmp_path):
    for key in ("GROQ_API_KEY", "WAKE_WORDS", "UI_PORT", "MEMORY_AUTO_EXTRACT"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings.from_env(tmp_path / "missing.env")
    assert settings.assistant_name == "Aureon"
    assert settings.wake_words == ["aureon", "hey aureon"]
    assert settings.ui_port == 8765
    assert settings.memory_auto_extract is True


def test_reads_env_file(monkeypatch, tmp_path):
    for key in ("GROQ_API_KEY", "WAKE_WORDS", "UI_PORT", "MEMORY_AUTO_EXTRACT", "LLM_PRIMARY"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "GROQ_API_KEY=abc\nWAKE_WORDS=aureon, computer\nUI_PORT=9000\n"
        "MEMORY_AUTO_EXTRACT=no\nLLM_PRIMARY=Gemini\n"
    )
    settings = Settings.from_env(env)
    assert settings.groq_api_key == "abc"
    assert settings.wake_words == ["aureon", "computer"]
    assert settings.ui_port == 9000
    assert settings.memory_auto_extract is False
    assert settings.llm_primary == "gemini"
