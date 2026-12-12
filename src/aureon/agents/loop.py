"""The tool loop: the model asks for tools, Aureon runs them (with permission), repeat."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from ..llm import LLMError, LLMProvider, Message
from ..llm.base import flatten_tool_messages
from ..tools.base import Tool
from ..tools.executor import ToolExecutor

log = logging.getLogger(__name__)

StatusCallback = Callable[[str, dict], None]


@dataclass
class ToolStep:
    tool: str
    arguments: dict
    ok: bool
    output: str


@dataclass
class AgentResult:
    text: str
    steps: list[ToolStep] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    stopped_early: bool = False


class ToolAgent:
    """Runs one model with a set of tools until it answers in plain text."""

    def __init__(
        self,
        llm: LLMProvider,
        executor: ToolExecutor,
        tools: list[Tool],
        max_steps: int = 12,
        temperature: float = 0.3,
        max_tokens: int = 1500,
    ) -> None:
        self.llm = llm
        self.executor = executor
        self.tools = tools
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens

    def run(
        self,
        messages: list[Message],
        on_status: StatusCallback | None = None,
        context: str = "",
    ) -> AgentResult:
        status = on_status or (lambda event, data: None)
        specs = [t.spec() for t in self.tools]
        allowed = {t.name for t in self.tools}
        messages = list(messages)
        result = AgentResult("")
        seen_calls: dict[str, int] = {}
        for _ in range(self.max_steps):
            turn = self.llm.chat_tools(
                messages, specs, temperature=self.temperature, max_tokens=self.max_tokens
            )
            if not turn.tool_calls:
                result.text = turn.text.strip()
                return result
            messages.append(turn.as_message())
            for call in turn.tool_calls:
                key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                seen_calls[key] = seen_calls.get(key, 0) + 1
                if call.name not in allowed:
                    output, ok = f"The tool {call.name} isn't available here.", False
                elif seen_calls[key] > 2:
                    output, ok = "You already ran this exact call twice. Use the earlier result.", False
                else:
                    status("tool", {"tool": call.name, "arguments": call.arguments})
                    res = self.executor.run(call.name, call.arguments, context=context)
                    output, ok = res.output, res.ok
                    result.files.extend(res.files)
                    result.sources.extend(res.data.get("sources", []))
                result.steps.append(ToolStep(call.name, call.arguments, ok, output))
                messages.append(
                    Message(
                        "tool", output or ("Done." if ok else "Failed."), tool_call_id=call.id, name=call.name
                    )
                )
        # Out of steps: ask for a final answer without tools.
        result.stopped_early = True
        messages.append(
            Message("user", "You've used the maximum number of tool steps. Answer now with what you have.")
        )
        try:
            result.text = self.llm.chat(
                flatten_tool_messages(messages), temperature=self.temperature, max_tokens=self.max_tokens
            ).strip()
        except LLMError as exc:
            log.warning("Final answer failed: %s", exc)
            result.text = "I ran out of steps before finishing. Here's what I did: " + ", ".join(
                s.tool for s in result.steps
            )
        return result
