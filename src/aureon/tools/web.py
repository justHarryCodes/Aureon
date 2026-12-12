"""Web research as tools the model can call."""

from __future__ import annotations

from .base import Tool, ToolError, ToolResult, params
from .research import WebResearcher


def make_web_tools(researcher: WebResearcher) -> list[Tool]:
    def web_search(query: str, max_results: int = 5, read_pages: int = 2) -> ToolResult:
        notes, urls = researcher.research(query, max_results=max_results, read_pages=read_pages)
        return ToolResult(bool(urls), notes, data={"sources": urls})

    def read_webpage(url: str, max_chars: int = 6000) -> ToolResult:
        if not url.startswith(("http://", "https://")):
            raise ToolError("Give a full http(s) address")
        text = researcher.fetch_text(url, max_chars=max_chars)
        if not text:
            return ToolResult(False, f"Couldn't read {url}. It may need a browser; try browser_open.")
        return ToolResult(True, text, data={"sources": [url]})

    return [
        Tool(
            "web_search",
            "Search the web (DuckDuckGo) and read the top pages. Use for current or factual information.",
            web_search,
            params(
                ["query"],
                query=("string", "Search query"),
                max_results=("integer", "Results to list (default 5)"),
                read_pages=("integer", "Top pages to read in full (default 2)"),
            ),
            risk="read",
            category="web",
            target=lambda a: a.get("query", ""),
        ),
        Tool(
            "read_webpage",
            "Download one web page and return its text.",
            read_webpage,
            params(["url"], url=("string", "Full address"), max_chars=("integer", "Maximum characters")),
            risk="read",
            category="web",
            target=lambda a: a.get("url", ""),
        ),
    ]
