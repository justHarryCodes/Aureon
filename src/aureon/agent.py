"""The assistant's brain: context gathering, research, replies and memory."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from .config import Settings
from .llm import LLMError, LLMProvider, Message
from .memory import KnowledgeBase, MemoryStore
from .tools import WebResearcher

log = logging.getLogger(__name__)

StatusCallback = Callable[[str, dict], None]

_REMEMBER = re.compile(
    r"^\s*(?:please\s+)?(?:remember|note|don't forget|do not forget)\s+(?:that\s+)?(.+)$",
    re.IGNORECASE,
)
_SEARCH = re.compile(r"^\s*SEARCH:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
MAX_SEARCHES = 2
HISTORY_TURNS = 12

EXTRACT_PROMPT = """You maintain long-term memory for a personal assistant.
From the user's latest message, list lasting facts worth remembering about the user:
their name, preferences, goals, projects, people in their life, routines, and decisions.
Skip small talk, questions, one-off requests and anything already obvious.
Reply with only a JSON array of short third-person statements, e.g.
["The user's name is Ada.", "The user prefers short answers."]. Reply [] if there is nothing."""


@dataclass
class Reply:
    text: str
    sources: list[str] = field(default_factory=list)
    searched: bool = False
    remembered: list[str] = field(default_factory=list)


def parse_json_list(text: str) -> list[str]:
    """Pull a JSON array of strings out of a model reply, tolerating code fences."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [str(item).strip() for item in items if isinstance(item, str) and item.strip()]


class Assistant:
    def __init__(
        self,
        settings: Settings,
        llm: LLMProvider,
        store: MemoryStore,
        knowledge: KnowledgeBase,
        researcher: WebResearcher | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.store = store
        self.knowledge = knowledge
        self.researcher = researcher
        self.conversation_id = store.new_conversation()
        self.project: str | None = settings.default_project or None

    def new_conversation(self) -> int:
        self.conversation_id = self.store.new_conversation()
        return self.conversation_id

    # ---- prompt ------------------------------------------------------------
    def system_prompt(self, query: str, project: str | None) -> str:
        name = self.settings.assistant_name
        lines = [
            f"You are {name}, a warm, sharp personal AI assistant talking with your user by "
            "voice and text. Speak naturally, like a capable friend. Keep spoken answers short "
            "(one to four sentences) unless asked for detail. Avoid markdown, lists and emoji "
            "unless the user is clearly reading on screen. If you are unsure, say so.",
            f"Current date and time: {datetime.now().strftime('%A %d %B %Y, %H:%M')}.",
        ]
        if self.settings.user_name:
            lines.append(f"The user's name is {self.settings.user_name}.")
        if self.researcher and self.settings.research_enabled:
            lines.append(
                "If answering needs current or factual information you don't reliably know "
                "(news, prices, weather, recent events, specific facts), reply with exactly one "
                "line 'SEARCH: <search query>' and nothing else. You will then get web results. "
                "Mention where information came from when it matters."
            )
        memories = self.store.search_memories(query, k=6, min_score=0.15)
        if memories:
            lines.append("What you remember about the user:")
            lines.extend(f"- {m.content}" for m in memories)
        hits = self.knowledge.search(query, project=project, k=4)
        hits = [h for h in hits if h.score >= 0.2]
        if hits:
            scope = f" (current project: {project})" if project else ""
            lines.append(f"Relevant notes from the user's knowledge base{scope}:")
            for hit in hits:
                lines.append(f"[{hit.document_title}] {hit.content[:700]}")
        return "\n".join(lines)

    # ---- main entry --------------------------------------------------------
    def ask(
        self,
        text: str,
        project: str | None = None,
        on_status: StatusCallback | None = None,
        extract_in_background: bool = True,
    ) -> Reply:
        text = text.strip()
        project = project if project is not None else self.project
        status = on_status or (lambda event, data: None)
        if not text:
            return Reply("I didn't catch that.")

        explicit = _REMEMBER.match(text)
        if explicit:
            fact = explicit.group(1).strip().rstrip(".")
            self.store.add_memory(fact, kind="note", source="user")
            reply = Reply(f"Got it, I'll remember that {fact}.", remembered=[fact])
            self._log_turn(text, reply.text)
            return reply

        status("thinking", {})
        history = self.store.recent_messages(self.conversation_id, HISTORY_TURNS)
        messages = [Message("system", self.system_prompt(text, project))]
        messages += [Message(role, content) for role, content in history]  # type: ignore[arg-type]
        messages.append(Message("user", text))

        sources: list[str] = []
        searched = False
        try:
            answer = self.llm.chat(messages, temperature=self.settings.temperature)
            for _ in range(MAX_SEARCHES):
                match = _SEARCH.match(answer)
                if not match or not self.researcher:
                    break
                query = match.group(1).strip()
                status("searching", {"query": query})
                notes, urls = self.researcher.research(query)
                sources.extend(urls)
                searched = True
                messages.append(Message("assistant", answer))
                messages.append(
                    Message(
                        "user",
                        f"{notes}\n\nUsing these results, answer my original question: {text}",
                    )
                )
                answer = self.llm.chat(messages, temperature=self.settings.temperature)
            if _SEARCH.match(answer):
                answer = "I couldn't find a clear answer to that online."
        except LLMError as exc:
            log.error("LLM failure: %s", exc)
            return Reply(f"Sorry, I can't reach my language model right now. {exc}")

        reply = Reply(answer, sources=sources, searched=searched)
        self._log_turn(text, answer)
        if self.settings.memory_auto_extract:
            if extract_in_background:
                threading.Thread(target=self.extract_memories, args=(text,), daemon=True).start()
            else:
                reply.remembered = self.extract_memories(text)
        return reply

    def _log_turn(self, user_text: str, answer: str) -> None:
        self.store.add_message(self.conversation_id, "user", user_text)
        self.store.add_message(self.conversation_id, "assistant", answer)

    def extract_memories(self, user_text: str) -> list[str]:
        if len(user_text.split()) < 4:
            return []
        try:
            raw = self.llm.chat(
                [Message("system", EXTRACT_PROMPT), Message("user", user_text)],
                temperature=0.0,
                max_tokens=300,
                fast=True,
            )
        except LLMError as exc:
            log.info("Memory extraction skipped: %s", exc)
            return []
        facts = parse_json_list(raw)[:5]
        for fact in facts:
            self.store.add_memory(fact, kind="fact", source="auto")
        return facts
