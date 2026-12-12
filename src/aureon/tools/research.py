"""Basic internet research using DuckDuckGo search (free, no API key)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser

import httpx

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AureonAssistant/0.1"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "nav", "footer", "header", "svg", "form"}
    _BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _default_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS
    return list(DDGS().text(query, max_results=max_results))


class WebResearcher:
    def __init__(
        self,
        search_fn: Callable[[str, int], list[dict]] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._search_fn = search_fn or _default_search
        self._client = client or httpx.Client(
            timeout=15.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        try:
            raw = self._search_fn(query, max_results)
        except Exception as exc:
            log.warning("Web search failed: %s", exc)
            return []
        results = []
        for item in raw:
            url = item.get("href") or item.get("url") or ""
            if url:
                results.append(
                    SearchResult(item.get("title", ""), url, item.get("body", item.get("snippet", "")))
                )
        return results

    def fetch_text(self, url: str, max_chars: int = 3000) -> str:
        try:
            response = self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            log.info("Could not fetch %s: %s", url, exc)
            return ""
        if "html" not in response.headers.get("content-type", "html"):
            return ""
        return html_to_text(response.text)[:max_chars]

    def research(self, query: str, max_results: int = 5, read_pages: int = 2) -> tuple[str, list[str]]:
        """Search and read the top pages. Returns (notes for the model, source URLs)."""
        results = self.search(query, max_results)
        if not results:
            return "No web results were found.", []
        lines = [f"Web results for: {query}"]
        for i, result in enumerate(results, 1):
            lines.append(f"[{i}] {result.title}\n{result.url}\n{result.snippet}")
        for result in results[:read_pages]:
            text = self.fetch_text(result.url)
            if text:
                lines.append(f"--- Page text from {result.url} ---\n{text}")
        return "\n\n".join(lines), [r.url for r in results]
