"""Google Gemini through its free-tier REST API."""

from __future__ import annotations

import httpx

from .base import LLMError, LLMProvider, Message, split_system

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fast_model: str = "gemini-2.5-flash-lite",
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.fast_model = fast_model or model
        self._client = client or httpx.Client(timeout=timeout)

    def available(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def build_contents(messages: list[Message]) -> list[dict]:
        """Convert messages to Gemini's format, merging consecutive turns by the same role."""
        contents: list[dict] = []
        for message in messages:
            role = "model" if message.role == "assistant" else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += "\n\n" + message.content
            else:
                contents.append({"role": role, "parts": [{"text": message.content}]})
        return contents

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        if not self.available():
            raise LLMError("Gemini API key is not set")
        system, conversation = split_system(messages)
        payload: dict = {
            "contents": self.build_contents(conversation),
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        url = GEMINI_URL.format(model=self.fast_model if fast else self.model)
        try:
            response = self._client.post(url, json=payload, headers={"x-goog-api-key": self.api_key})
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"Gemini returned {response.status_code}: {response.text[:300]}")
        try:
            parts = response.json()["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Gemini returned an unexpected or blocked response") from exc
        return "".join(part.get("text", "") for part in parts).strip()
