"""The provider interface every language model backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str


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


def split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Separate system messages (joined) from the conversation."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    rest = [m for m in messages if m.role != "system"]
    return system, rest
