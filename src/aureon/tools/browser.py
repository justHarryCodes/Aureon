"""Browser automation with Playwright (free). Reading pages runs freely; clicking and
typing ask you first.

On Windows it drives the Microsoft Edge that's already installed, so nothing big needs
downloading: ``pip install playwright`` is enough. Aureon uses a fresh browser profile,
so it's never signed in to your accounts, and it refuses to type into password fields.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from .base import Tool, ToolError, ToolResult, params

log = logging.getLogger(__name__)

_COLLECT_JS = """
(maxItems) => {
  const sel = 'a[href], button, input, textarea, select, [role=button], [role=link], [contenteditable=true]';
  const out = [];
  let n = 0;
  document.querySelectorAll('[data-aureon-id]').forEach(el => el.removeAttribute('data-aureon-id'));
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    if (r.width === 0 || r.height === 0) continue;
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    n += 1;
    el.setAttribute('data-aureon-id', String(n));
    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute('type') || '';
    const label = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder')
                   || el.getAttribute('name') || el.getAttribute('title') || '').trim().replace(/\\s+/g, ' ');
    const href = tag === 'a' ? (el.getAttribute('href') || '') : '';
    out.push({id: n, tag, type, label: label.slice(0, 80), href: href.slice(0, 120)});
    if (out.length >= maxItems) break;
  }
  return out;
}
"""


class BrowserBackend(Protocol):
    def open(self, url: str) -> dict: ...
    def current(self) -> dict: ...
    def text(self, max_chars: int) -> str: ...
    def elements(self, max_items: int) -> list[dict]: ...
    def click(self, element: int | None, text: str | None) -> dict: ...
    def type(self, element: int, text: str, submit: bool) -> dict: ...
    def is_password(self, element: int) -> bool: ...
    def screenshot(self, path: Path) -> Path: ...
    def back(self) -> dict: ...
    def close(self) -> None: ...


class PlaywrightBackend:
    """Runs every Playwright call on one thread, since its sync API is tied to a thread."""

    def __init__(self, headless: bool = False, channel: str = "") -> None:
        self.headless = headless
        # Empty means Edge on Windows; "chromium" means Playwright's own downloaded Chromium.
        if channel.lower() == "chromium":
            channel = ""
        elif not channel:
            channel = "msedge" if os.name == "nt" else ""
        self.channel = channel
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="aureon-browser")
        self._pw = self._browser = self._page = None

    def _call(self, fn: Callable[[], Any], timeout: float = 60) -> Any:
        return self._pool.submit(fn).result(timeout=timeout)

    def _ensure(self):
        if self._page is not None and not self._page.is_closed():
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ToolError(
                "Browser automation needs Playwright: pip install playwright "
                "(on Windows it uses your installed Edge; elsewhere also run: playwright install chromium)"
            ) from exc
        if self._pw is None:
            self._pw = sync_playwright().start()
        if self._browser is None:
            kwargs: dict = {"headless": self.headless}
            if self.channel:
                kwargs["channel"] = self.channel
            try:
                self._browser = self._pw.chromium.launch(**kwargs)
            except Exception as exc:
                if not self.channel:
                    raise ToolError(f"Couldn't start the browser: {exc}") from exc
                log.info("Couldn't start %s (%s); trying Playwright's Chromium", self.channel, exc)
                self._browser = self._pw.chromium.launch(headless=self.headless)
        context = self._browser.new_context(viewport={"width": 1280, "height": 860})
        self._page = context.new_page()
        self._page.set_default_timeout(15000)
        return self._page

    @staticmethod
    def _info(page) -> dict:
        return {"title": page.title(), "url": page.url}

    def open(self, url: str) -> dict:
        def go():
            page = self._ensure()
            page.goto(url, wait_until="domcontentloaded")
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
            return self._info(page)

        return self._call(go)

    def current(self) -> dict:
        def info():
            if self._page is None or self._page.is_closed():
                return {"title": "", "url": ""}
            return self._info(self._page)

        return self._call(info)

    def text(self, max_chars: int) -> str:
        return self._call(lambda: self._ensure().inner_text("body")[:max_chars])

    def elements(self, max_items: int) -> list[dict]:
        return self._call(lambda: self._ensure().evaluate(_COLLECT_JS, max_items))

    def _locator(self, page, element: int):
        loc = page.locator(f'[data-aureon-id="{int(element)}"]')
        if loc.count() == 0:
            raise ToolError(f"Element {element} isn't on the page any more. Call browser_elements again.")
        return loc.first

    def click(self, element: int | None, text: str | None) -> dict:
        def do():
            page = self._ensure()
            if element is not None:
                self._locator(page, element).click()
            elif text:
                page.get_by_text(text, exact=False).first.click()
            else:
                raise ToolError("Say which element to click")
            try:
                page.wait_for_load_state("domcontentloaded", timeout=8000)
            except Exception:
                pass
            return self._info(page)

        return self._call(do)

    def is_password(self, element: int) -> bool:
        def check():
            loc = self._locator(self._ensure(), element)
            kind = (loc.get_attribute("type") or "").lower()
            auto = (loc.get_attribute("autocomplete") or "").lower()
            return kind == "password" or "password" in auto

        return self._call(check)

    def type(self, element: int, text: str, submit: bool) -> dict:
        def do():
            page = self._ensure()
            loc = self._locator(page, element)
            loc.fill(text)
            if submit:
                loc.press("Enter")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=8000)
                except Exception:
                    pass
            return self._info(page)

        return self._call(do)

    def screenshot(self, path: Path) -> Path:
        def shot():
            self._ensure().screenshot(path=str(path), full_page=False)
            return path

        return self._call(shot)

    def back(self) -> dict:
        def go():
            page = self._ensure()
            page.go_back()
            return self._info(page)

        return self._call(go)

    def close(self) -> None:
        def stop():
            for obj in (self._browser, self._pw):
                try:
                    if obj is self._pw and obj is not None:
                        obj.stop()
                    elif obj is not None:
                        obj.close()
                except Exception:
                    pass
            self._pw = self._browser = self._page = None

        self._call(stop)


def _describe(elements: list[dict]) -> str:
    lines = []
    for e in elements:
        kind = e["tag"] + (f"[{e['type']}]" if e.get("type") else "")
        extra = f" -> {e['href']}" if e.get("href") else ""
        lines.append(f"[{e['id']}] {kind} {e.get('label') or '(no label)'}{extra}")
    return "\n".join(lines) or "(no clickable elements found)"


def make_browser_tools(backend: BrowserBackend, screenshot_dir: Path, vision=None) -> list[Tool]:
    labels: dict[int, str] = {}

    def page_target(extra: str = "") -> str:
        try:
            url = backend.current().get("url", "")
        except Exception:
            url = ""
        return f"{url} {extra}".strip()

    def browser_open(url: str) -> ToolResult:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        info = backend.open(url)
        elements = backend.elements(60)
        labels.clear()
        labels.update({e["id"]: e.get("label", "") for e in elements})
        return ToolResult(
            True,
            f"Opened {info['title']} ({info['url']}).\nElements you can use:\n{_describe(elements)}",
            data={"sources": [info["url"]]},
        )

    def browser_read(max_chars: int = 6000) -> ToolResult:
        info = backend.current()
        if not info.get("url"):
            raise ToolError("No page is open. Use browser_open first.")
        return ToolResult(True, f"{info['title']} ({info['url']})\n\n{backend.text(max_chars)}")

    def browser_elements(max_items: int = 80) -> str:
        elements = backend.elements(max_items)
        labels.clear()
        labels.update({e["id"]: e.get("label", "") for e in elements})
        return _describe(elements)

    def browser_click(element: int = 0, text: str = "") -> ToolResult:
        info = backend.click(element or None, text or None)
        elements = backend.elements(60)
        labels.clear()
        labels.update({e["id"]: e.get("label", "") for e in elements})
        return ToolResult(
            True, f"Clicked. Now on {info['title']} ({info['url']}).\nElements:\n{_describe(elements)}"
        )

    def browser_type(element: int, text: str, submit: bool = False) -> ToolResult:
        if backend.is_password(element):
            raise ToolError("That's a password field. Aureon never types passwords; ask the user to do it.")
        info = backend.type(element, text, submit)
        return ToolResult(
            True,
            f"Typed into element {element}{' and pressed Enter' if submit else ''}. "
            f"Page: {info['title']} ({info['url']})",
        )

    def browser_screenshot() -> ToolResult:
        screenshot_dir.mkdir(parents=True, exist_ok=True)
        path = backend.screenshot(screenshot_dir / f"browser-{time.strftime('%Y%m%d-%H%M%S')}.png")
        return ToolResult(True, f"Saved a screenshot of the page to {path}", files=[str(path)])

    def browser_back() -> str:
        info = backend.back()
        return f"Went back to {info['title']} ({info['url']})"

    def browser_close() -> str:
        backend.close()
        return "Closed the browser."

    def click_target(a: dict) -> str:
        label = labels.get(int(a.get("element") or 0), "") or a.get("text", "")
        return page_target(f"click '{label}'" if label else "click")

    def type_target(a: dict) -> str:
        label = labels.get(int(a.get("element") or 0), "")
        return page_target(f"type into '{label or a.get('element')}'")

    return [
        Tool(
            "browser_open",
            "Open a web page in Aureon's browser and list its links, buttons and fields with numbers.",
            browser_open,
            params(["url"], url=("string", "Address to open")),
            risk="read",
            category="browser",
            target=lambda a: a.get("url", ""),
        ),
        Tool(
            "browser_read",
            "Read the visible text of the page that's open in the browser.",
            browser_read,
            params([], max_chars=("integer", "Maximum characters (default 6000)")),
            risk="read",
            category="browser",
            target=lambda a: page_target(),
        ),
        Tool(
            "browser_elements",
            "List the numbered links, buttons and fields on the current page.",
            browser_elements,
            params([], max_items=("integer", "Maximum elements (default 80)")),
            risk="read",
            category="browser",
            target=lambda a: page_target(),
        ),
        Tool(
            "browser_click",
            "Click a link or button on the current page, by its number from the element list or by its text.",
            browser_click,
            params(
                [], element=("integer", "Element number"), text=("string", "Visible text to click instead")
            ),
            risk="control",
            category="browser",
            target=click_target,
            preview=lambda a: f"Click {click_target(a)}",
        ),
        Tool(
            "browser_type",
            "Type text into a field on the current page, by its number. Never for passwords.",
            browser_type,
            params(
                ["element", "text"],
                element=("integer", "Element number"),
                text=("string", "Text to type"),
                submit=("boolean", "Press Enter afterwards"),
            ),
            risk="control",
            category="browser",
            target=type_target,
            preview=lambda a: (
                f"Type {a.get('text', '')!r} into {type_target(a)}"
                + (" and press Enter" if a.get("submit") else "")
            ),
        ),
        Tool(
            "browser_screenshot",
            "Save a screenshot of the current page.",
            browser_screenshot,
            params([]),
            risk="read",
            category="browser",
            target=lambda a: page_target(),
        ),
        Tool("browser_back", "Go back one page.", browser_back, risk="read", category="browser"),
        Tool("browser_close", "Close Aureon's browser.", browser_close, risk="read", category="browser"),
    ]
