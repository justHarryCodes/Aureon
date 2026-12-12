"""Try providers in order so a rate-limited free key falls back to the next one."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

from ..config import Settings
from .base import LLMError, LLMProvider, LLMTurn, Message
from .gemini_provider import GeminiProvider
from .groq_provider import GroqProvider

log = logging.getLogger(__name__)
T = TypeVar("T")


class LLMRouter(LLMProvider):
    name = "router"

    def __init__(self, providers: list[LLMProvider]) -> None:
        self.providers = providers
        self.last_provider: str | None = None

    def available(self) -> bool:
        return any(p.available() for p in self.providers)

    def _try(self, call: Callable[[LLMProvider], T], skip_error: str | None = None) -> T:
        errors: list[str] = []
        for provider in self.providers:
            if not provider.available():
                continue
            try:
                result = call(provider)
            except LLMError as exc:
                if skip_error and skip_error in str(exc):
                    continue
                log.warning("%s failed, trying the next provider: %s", provider.name, exc)
                errors.append(f"{provider.name}: {exc}")
                continue
            self.last_provider = provider.name
            return result
        if not errors:
            if skip_error:
                raise LLMError("None of your configured models can look at images. Add GEMINI_API_KEY.")
            raise LLMError("No language model is configured. Add GROQ_API_KEY or GEMINI_API_KEY.")
        raise LLMError("All providers failed. " + " | ".join(errors))

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.6,
        max_tokens: int = 1024,
        fast: bool = False,
    ) -> str:
        return self._try(
            lambda p: p.chat(messages, temperature=temperature, max_tokens=max_tokens, fast=fast)
        )

    def chat_tools(
        self,
        messages: list[Message],
        tools: list[dict],
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> LLMTurn:
        return self._try(
            lambda p: p.chat_tools(messages, tools, temperature=temperature, max_tokens=max_tokens)
        )

    def describe_image(self, image: bytes, prompt: str, mime_type: str = "image/png") -> str:
        return self._try(
            lambda p: p.describe_image(image, prompt, mime_type), skip_error="can't look at images"
        )


def build_router(settings: Settings) -> LLMRouter:
    available = {
        "groq": GroqProvider(settings.groq_api_key, settings.groq_model, settings.groq_fast_model),
        "gemini": GeminiProvider(settings.gemini_api_key, settings.gemini_model, settings.gemini_fast_model),
    }
    order: list[str] = []
    for name in (settings.llm_primary, settings.llm_fallback, *available):
        if name in available and name not in order:
            order.append(name)
    return LLMRouter([available[name] for name in order])
