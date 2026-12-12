"""Groq's free, fast, OpenAI-compatible chat API, with native function calling."""

from __future__ import annotations

import json
import logging

import httpx

from .base import LLMError, LLMProvider, LLMTurn, Message, ToolCall, text_protocol_turn

log = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def to_openai_messages(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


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

    def _post(self, payload: dict) -> dict:
        if not self.available():
            raise LLMError("Groq API key is not set")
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
            return response.json()["choices"][0]["message"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Groq returned an unexpected response") from exc

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        message = self._post(
            {
                "model": self.fast_model if fast else self.model,
                "messages": to_openai_messages(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return (message.get("content") or "").strip()

    def chat_tools(
        self,
        messages: list[Message],
        tools: list[dict],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMTurn:
        if not tools:
            return LLMTurn(self.chat(messages, temperature=temperature, max_tokens=max_tokens))
        payload = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": [{"type": "function", "function": spec} for spec in tools],
            "tool_choice": "auto",
        }
        try:
            message = self._post(payload)
        except LLMError as exc:
            # Groq rejects a turn when the model writes a malformed call. The text protocol
            # usually gets the same model through it.
            if "tool_use_failed" in str(exc) or "Failed to call a function" in str(exc):
                log.info("Groq tool call failed, retrying with the text protocol")
                return text_protocol_turn(
                    self, messages, tools, temperature=temperature, max_tokens=max_tokens
                )
            raise
        calls = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function", {})
            try:
                args = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append(ToolCall(function.get("name", ""), args, id=raw.get("id") or ToolCall("", {}).id))
        return LLMTurn((message.get("content") or "").strip(), calls)
