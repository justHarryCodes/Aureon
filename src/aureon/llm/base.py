"""The provider interface every language model backend implements."""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """A model's request to run one tool."""

    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])


@dataclass
class Message:
    role: Role
    content: str
    # Set on assistant messages that ask for tools.
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Set on tool messages: which call this is the result of, and the tool's name.
    tool_call_id: str | None = None
    name: str | None = None
    # Provider-specific data to replay exactly (for example Gemini thought signatures).
    raw: dict[str, Any] | None = None


@dataclass
class LLMTurn:
    """One model reply in a tool loop: text, tool calls, or both."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] | None = None

    def as_message(self) -> Message:
        return Message("assistant", self.text, tool_calls=list(self.tool_calls), raw=self.raw)


class LLMError(RuntimeError):
    """Raised when a provider cannot produce a response."""


class LLMProvider(ABC):
    """A chat model. Add a new backend (Ollama, OpenRouter, ...) by subclassing this."""

    name: str = "provider"

    @abstractmethod
    def available(self) -> bool:
        """True when the provider is configured (for example, has an API key)."""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        """Return the assistant's reply. ``fast`` asks for a cheaper, quicker model."""

    def chat_tools(
        self,
        messages: list[Message],
        tools: list[dict],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMTurn:
        """Reply, possibly asking for tools.

        ``tools`` are ``{"name", "description", "parameters"}`` dicts with JSON Schema
        parameters. This default works with any chat model through a plain-text JSON
        protocol, so a local model needs nothing extra. Providers with native function
        calling (Groq, Gemini) override it.
        """
        return text_protocol_turn(self, messages, tools, temperature=temperature, max_tokens=max_tokens)

    def describe_image(self, image: bytes, prompt: str, mime_type: str = "image/png") -> str:
        """Answer a question about an image. Only vision-capable providers implement this."""
        raise LLMError(f"{self.name} can't look at images")


def split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Separate system messages (joined) from the conversation."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    rest = [m for m in messages if m.role != "system"]
    return system, rest


# ---- plain-text tool protocol ---------------------------------------------------

TEXT_PROTOCOL = """You can use tools. To use one, reply with only one or more lines like
{"tool": "<tool name>", "arguments": {...}}
and nothing else. You will then get the results and can use more tools or answer.
When you have what you need, answer normally in plain text with no JSON.
Available tools:"""


def describe_tools(tools: list[dict]) -> str:
    lines = []
    for spec in tools:
        schema = spec.get("parameters", {})
        required = set(schema.get("required", []))
        args = ", ".join(
            f"{name}{'' if name in required else '?'}: {info.get('type', 'any')}"
            for name, info in schema.get("properties", {}).items()
        )
        lines.append(f"- {spec['name']}({args}): {spec.get('description', '')}")
    return "\n".join(lines)


def flatten_tool_messages(messages: list[Message]) -> list[Message]:
    """Rewrite tool calls and results as ordinary text turns, for models without function calling."""
    flat: list[Message] = []
    for message in messages:
        if message.role == "tool":
            flat.append(Message("user", f"Result of {message.name or 'tool'}:\n{message.content}"))
        elif message.role == "assistant" and message.tool_calls:
            calls = "\n".join(
                json.dumps({"tool": c.name, "arguments": c.arguments}, ensure_ascii=False)
                for c in message.tool_calls
            )
            flat.append(Message("assistant", f"{message.content}\n{calls}".strip()))
        else:
            flat.append(Message(message.role, message.content))
    return flat


def parse_text_tool_calls(text: str, known: set[str] | None = None) -> list[ToolCall]:
    """Find ``{"tool": ..., "arguments": ...}`` objects in a reply, tolerating code fences."""
    cleaned = re.sub(r"```(?:json|tool)?", "", text)
    calls: list[ToolCall] = []
    decoder = json.JSONDecoder()
    index = 0
    while (start := cleaned.find("{", index)) >= 0:
        try:
            obj, end = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        index = end
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name")
        args = obj.get("arguments", obj.get("args", {}))
        if isinstance(name, str) and isinstance(args, dict) and (known is None or name in known):
            calls.append(ToolCall(name, args))
    return calls


def text_protocol_turn(
    provider: LLMProvider,
    messages: list[Message],
    tools: list[dict],
    *,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> LLMTurn:
    flat = flatten_tool_messages(messages)
    if tools:
        flat = [Message("system", f"{TEXT_PROTOCOL}\n{describe_tools(tools)}"), *flat]
    reply = provider.chat(flat, temperature=temperature, max_tokens=max_tokens)
    calls = parse_text_tool_calls(reply, {t["name"] for t in tools}) if tools else []
    return LLMTurn("", calls) if calls else LLMTurn(reply)
