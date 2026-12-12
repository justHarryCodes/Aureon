from pathlib import Path

import pytest

from aureon.tools.browser import make_browser_tools
from aureon.tools.permissions import Decision
from aureon.tools.screen import make_screen_tools
from tests.conftest import RecordingApprover
from tests.helpers import runner


class FakeBrowser:
    def __init__(self):
        self.url, self.title = "", ""
        self.typed = []
        self.clicked = []

    def open(self, url):
        self.url, self.title = url, "Example"
        return {"url": url, "title": "Example"}

    def current(self):
        return {"url": self.url, "title": self.title}

    def text(self, max_chars):
        return "Welcome to the example page."[:max_chars]

    def elements(self, max_items):
        return [
            {"id": 1, "tag": "a", "label": "Docs", "href": "https://example.com/docs"},
            {"id": 2, "tag": "input", "type": "password", "label": "Password"},
            {"id": 3, "tag": "input", "type": "search", "label": "Search"},
        ][:max_items]

    def click(self, element, text):
        self.clicked.append(element or text)
        return self.current()

    def type(self, element, text, submit):
        self.typed.append((element, text, submit))
        return self.current()

    def is_password(self, element):
        return element == 2

    def screenshot(self, path):
        path.write_bytes(b"png")
        return path

    def back(self):
        return self.current()

    def close(self):
        self.url = ""


class FakeScreen:
    def __init__(self):
        self.actions = []

    def screenshot(self, path):
        path.write_bytes(b"png")
        return path

    def size(self):
        return (1920, 1080)

    def position(self):
        return (10, 20)

    def click(self, x, y, button, clicks):
        self.actions.append(("click", x, y, button, clicks))

    def type_text(self, text):
        self.actions.append(("type", text))

    def hotkey(self, keys):
        self.actions.append(("keys", keys))

    def scroll(self, amount):
        self.actions.append(("scroll", amount))


def test_browser_reads_without_asking_but_asks_before_clicking(tmp_path):
    backend = FakeBrowser()
    approver = RecordingApprover(Decision.ALLOW)
    run = runner(make_browser_tools(backend, tmp_path), approver, allow_everything=False)

    opened = run("browser_open", url="example.com")
    assert opened.ok and "[1] a Docs" in opened.output and opened.data["sources"] == ["https://example.com"]
    assert "Welcome" in run("browser_read").output
    assert approver.requests == []

    assert run("browser_click", element=1).ok
    assert backend.clicked == [1]
    assert approver.requests[0].target == "https://example.com click 'Docs'"


def test_browser_never_types_passwords(tmp_path):
    backend = FakeBrowser()
    run = runner(make_browser_tools(backend, tmp_path), RecordingApprover(Decision.ALLOW))
    run("browser_open", url="https://example.com")
    refused = run("browser_type", element=2, text="hunter2")
    assert not refused.ok and "password" in refused.output and backend.typed == []
    assert run("browser_type", element=3, text="aureon", submit=True).ok
    assert backend.typed == [(3, "aureon", True)]


def test_browser_read_needs_an_open_page(tmp_path):
    assert "browser_open first" in runner(make_browser_tools(FakeBrowser(), tmp_path))("browser_read").output


def test_screen_tools_check_bounds_and_ask(tmp_path):
    backend = FakeScreen()
    approver = RecordingApprover(Decision.DENY)
    run = runner(make_screen_tools(backend, tmp_path), approver, allow_everything=False)
    assert "1920x1080" in run("screen_info").output
    shot = run("screen_screenshot")
    assert shot.ok and Path(shot.files[0]).exists()

    denied = run("mouse_click", x=100, y=100)
    assert not denied.ok and backend.actions == []
    assert approver.requests[0].risk == "control"

    allow = runner(make_screen_tools(backend, tmp_path))
    assert not allow("mouse_click", x=5000, y=1).ok
    assert allow("press_keys", keys="Ctrl + S").output == "Pressed ctrl+s"
    assert allow("type_text", text="hi").ok
    assert backend.actions == [("keys", ["ctrl", "s"]), ("type", "hi")]


def test_screen_describe_uses_vision_and_counts_as_sharing(tmp_path):
    seen = []

    def vision(image, prompt):
        seen.append((image, prompt))
        return "A code editor at 400,300"

    approver = RecordingApprover(Decision.ALLOW)
    run = runner(make_screen_tools(FakeScreen(), tmp_path, vision), approver, allow_everything=False)
    result = run("screen_describe", question="Where is the editor?")
    assert result.output == "A code editor at 400,300"
    assert seen[0][0] == b"png" and "1920x1080" in seen[0][1]
    assert approver.requests[0].risk == "share" and "Gemini" in approver.requests[0].preview


def test_open_item_uses_the_system_opener(tmp_path):
    opened = []
    run = runner(make_screen_tools(FakeScreen(), tmp_path, opener=opened.append))
    assert run("open_item", target="notepad").ok and opened == ["notepad"]


@pytest.mark.parametrize("missing", ["vision"])
def test_screen_describe_without_vision(tmp_path, missing):
    assert "GEMINI_API_KEY" in runner(make_screen_tools(FakeScreen(), tmp_path))("screen_describe").output
