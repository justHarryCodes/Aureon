"""Google Gemini through its free-tier REST API, with function calling and vision."""

from __future__ import annotations

import base64

import httpx

from .base import LLMError, LLMProvider, LLMTurn, Message, ToolCall, split_system

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Gemini accepts a subset of JSON Schema for function parameters.
_SCHEMA_KEYS = {"type", "description", "properties", "required", "enum", "items", "format", "nullable"}


def gemini_schema(schema: dict) -> dict:
    clean: dict = {}
    for key, value in schema.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "properties":
            clean[key] = {name: gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            clean[key] = gemini_schema(value)
        else:
            clean[key] = value
    return clean


def _parts_for(message: Message) -> list[dict]:
    if message.role == "tool":
        return [
            {"functionResponse": {"name": message.name or "tool", "response": {"result": message.content}}}
        ]
    if message.role == "assistant" and message.tool_calls:
        if message.raw and message.raw.get("gemini_parts"):
            return [dict(p) for p in message.raw["gemini_parts"]]  # keeps thought signatures
        parts: list[dict] = [{"text": message.content}] if message.content else []
        parts += [{"functionCall": {"name": c.name, "args": c.arguments}} for c in message.tool_calls]
        return parts
    return [{"text": message.content}]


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
            parts = _parts_for(message)
            if contents and contents[-1]["role"] == role:
                previous = contents[-1]["parts"]
                if previous and "text" in previous[-1] and len(previous[-1]) == 1 and "text" in parts[0]:
                    previous[-1] = {"text": previous[-1]["text"] + "\n\n" + parts[0]["text"]}
                    previous.extend(parts[1:])
                else:
                    previous.extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        return contents

    def _generate(self, payload: dict, model: str) -> list[dict]:
        if not self.available():
            raise LLMError("Gemini API key is not set")
        url = GEMINI_URL.format(model=model)
        try:
            response = self._client.post(url, json=payload, headers={"x-goog-api-key": self.api_key})
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"Gemini returned {response.status_code}: {response.text[:300]}")
        try:
            return response.json()["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Gemini returned an unexpected or blocked response") from exc

    def _payload(self, messages: list[Message], temperature: float, max_tokens: int) -> dict:
        system, conversation = split_system(messages)
        payload: dict = {
            "contents": self.build_contents(conversation),
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        parts = self._generate(
            self._payload(messages, temperature, max_tokens), self.fast_model if fast else self.model
        )
        return "".join(part.get("text", "") for part in parts).strip()

    def chat_tools(
        self,
        messages: list[Message],
        tools: list[dict],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMTurn:
        payload = self._payload(messages, temperature, max_tokens)
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": gemini_schema(t.get("parameters", {"type": "object"})),
                        }
                        for t in tools
                    ]
                }
            ]
        parts = self._generate(payload, self.model)
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        calls = []
        for part in parts:
            call = part.get("functionCall")
            if call:
                args = call.get("args") or {}
                calls.append(ToolCall(call.get("name", ""), args if isinstance(args, dict) else {}))
        return LLMTurn(text, calls, raw={"gemini_parts": parts} if calls else None)

    def describe_image(self, image: bytes, prompt: str, mime_type: str = "image/png") -> str:
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image).decode()}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        parts = self._generate(payload, self.model)
        return "".join(part.get("text", "") for part in parts).strip()
