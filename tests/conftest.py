from __future__ import annotations

import pytest

from aureon.agent import Assistant
from aureon.config import Settings
from aureon.llm import LLMProvider, Message
from aureon.memory import HashEmbedder, KnowledgeBase, MemoryStore


class FakeLLM(LLMProvider):
    """Returns scripted replies and records every call."""

    name = "fake"

    def __init__(self, replies: list[str] | None = None, fast_reply: str = "[]") -> None:
        self.replies = list(replies or ["Hello!"])
        self.fast_reply = fast_reply
        self.calls: list[list[Message]] = []

    def available(self) -> bool:
        return True

    def chat(self, messages, *, temperature=0.6, max_tokens=1024, fast=False) -> str:
        self.calls.append(messages)
        if fast:
            return self.fast_reply
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class FakeResearcher:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def research(self, query: str):
        self.queries.append(query)
        return f"Web results for: {query}\n[1] Result\nhttps://example.com\nIt is sunny.", [
            "https://example.com"
        ]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, embedding_backend="hash", user_name="Harry")


@pytest.fixture
def store() -> MemoryStore:
    s = MemoryStore(":memory:", HashEmbedder())
    yield s
    s.close()


@pytest.fixture
def make_assistant(settings, store):
    def _make(replies=None, fast_reply="[]", researcher=None) -> Assistant:
        llm = FakeLLM(replies, fast_reply)
        return Assistant(settings, llm, store, KnowledgeBase(store), researcher)

    return _make
