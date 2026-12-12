"""Groq's free, fast, OpenAI-compatible chat API."""

from __future__ import annotations

import httpx

from .base import LLMError, LLMProvider, Message

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        fast_model: str = "llama-3.1-8b-instant",
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.fast_model = fast_model or model
        self._client = client or httpx.Client(timeout=timeout)

    def available(self) -> bool:
        return bool(self.api_key)

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        if not self.available():
            raise LLMError("Groq API key is not set")
        payload = {
            "model": self.fast_model if fast else self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = self._client.post(
                GROQ_CHAT_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Groq request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"Groq returned {response.status_code}: {response.text[:300]}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Groq returned an unexpected response") from exc
        return (content or "").strip()
