import json

import httpx
import pytest

from aureon.config import Settings
from aureon.llm import GeminiProvider, GroqProvider, LLMError, LLMRouter, Message, build_router

MESSAGES = [Message("system", "Be brief."), Message("user", "Hi"), Message("user", "There?")]


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_groq_sends_openai_format_and_parses_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hello "}}]})

    provider = GroqProvider("key", "big", "small", client=_client(handler))
    assert provider.chat(MESSAGES) == "Hello"
    assert seen["auth"] == "Bearer key"
    assert seen["body"]["model"] == "big"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    provider.chat(MESSAGES, fast=True)
    assert seen["body"]["model"] == "small"


def test_groq_error_status_raises():
    provider = GroqProvider("key", client=_client(lambda r: httpx.Response(429, text="slow down")))
    with pytest.raises(LLMError, match="429"):
        provider.chat(MESSAGES)


def test_gemini_uses_system_instruction_and_merges_turns():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "Hey"}, {"text": "!"}]}}]}
        )

    provider = GeminiProvider("gkey", "gemini-x", client=_client(handler))
    assert provider.chat(MESSAGES + [Message("assistant", "Yes")]) == "Hey!"
    body = seen["body"]
    assert "gemini-x:generateContent" in seen["url"]
    assert seen["key"] == "gkey"
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    assert body["contents"][0]["parts"][0]["text"] == "Hi\n\nThere?"


def test_router_falls_back_when_primary_fails():
    failing = GroqProvider("key", client=_client(lambda r: httpx.Response(500, text="boom")))
    working = GeminiProvider(
        "key",
        client=_client(
            lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
        ),
    )
    router = LLMRouter([failing, working])
    assert router.chat(MESSAGES) == "ok"
    assert router.last_provider == "gemini"


def test_router_skips_unconfigured_and_explains_when_none():
    router = LLMRouter([GroqProvider(""), GeminiProvider("")])
    assert not router.available()
    with pytest.raises(LLMError, match="No language model is configured"):
        router.chat(MESSAGES)


def test_build_router_respects_primary():
    router = build_router(Settings(llm_primary="gemini", llm_fallback="groq"))
    assert [p.name for p in router.providers] == ["gemini", "groq"]
