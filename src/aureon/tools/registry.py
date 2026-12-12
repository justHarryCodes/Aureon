"""Keeps every tool Aureon can use, so agents can each get the subset they need."""

from __future__ import annotations

from collections.abc import Iterable

from .base import Tool


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"A tool named {tool.name} is already registered")
        self._tools[tool.name] = tool
        return tool

    def extend(self, tools: Iterable[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools)

    def categories(self) -> list[str]:
        return sorted({t.category for t in self._tools.values()})

    def select(
        self, categories: Iterable[str] | None = None, names: Iterable[str] | None = None
    ) -> list[Tool]:
        """Tools in any of ``categories`` plus any named in ``names``. No filters means all."""
        if categories is None and names is None:
            return self.all()
        cats = set(categories or ())
        wanted = set(names or ())
        return [t for t in self._tools.values() if t.category in cats or t.name in wanted]

    def specs(self, tools: Iterable[Tool] | None = None) -> list[dict]:
        return [t.spec() for t in (self.all() if tools is None else tools)]
