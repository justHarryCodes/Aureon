"""Screen and desktop control: screenshots (mss), mouse and keyboard (pyautogui).

Taking a screenshot stays on your computer and runs freely. Sending one to the vision
model, clicking, typing and pressing keys all ask you first. pyautogui's fail-safe is on:
slam the mouse into a screen corner to stop it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Protocol

from .base import Tool, ToolError, ToolResult, params


class ScreenBackend(Protocol):
    def screenshot(self, path: Path) -> Path: ...
    def size(self) -> tuple[int, int]: ...
    def position(self) -> tuple[int, int]: ...
    def click(self, x: int, y: int, button: str, clicks: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def hotkey(self, keys: list[str]) -> None: ...
    def scroll(self, amount: int) -> None: ...


class DesktopBackend:
    def _gui(self):
        try:
            import pyautogui
        except ImportError as exc:
            raise ToolError("Screen control needs pyautogui: pip install pyautogui") from exc
        except Exception as exc:  # no display, for example
            raise ToolError(f"Can't control this screen: {exc}") from exc
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.15
        return pyautogui

    def screenshot(self, path: Path) -> Path:
        try:
            import mss
            import mss.tools
        except ImportError as exc:
            raise ToolError("Screenshots need mss: pip install mss") from exc
        with mss.mss() as grabber:
            shot = grabber.grab(grabber.monitors[1])
            mss.tools.to_png(shot.rgb, shot.size, output=str(path))
        return path

    def size(self) -> tuple[int, int]:
        width, height = self._gui().size()
        return int(width), int(height)

    def position(self) -> tuple[int, int]:
        x, y = self._gui().position()
        return int(x), int(y)

    def click(self, x: int, y: int, button: str, clicks: int) -> None:
        self._gui().click(x=x, y=y, button=button, clicks=clicks, interval=0.1)

    def type_text(self, text: str) -> None:
        self._gui().write(text, interval=0.02)

    def hotkey(self, keys: list[str]) -> None:
        self._gui().hotkey(*keys)

    def scroll(self, amount: int) -> None:
        self._gui().scroll(amount)


def open_with_system(target: str) -> None:
    if os.name == "nt":
        os.startfile(target)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        subprocess.Popen(["xdg-open", target])


def make_screen_tools(
    backend: ScreenBackend, screenshot_dir: Path, vision=None, opener=open_with_system
) -> list[Tool]:
    def capture() -> Path:
        screenshot_dir.mkdir(parents=True, exist_ok=True)
        return backend.screenshot(screenshot_dir / f"screen-{time.strftime('%Y%m%d-%H%M%S')}.png")

    def screen_screenshot() -> ToolResult:
        path = capture()
        return ToolResult(True, f"Saved a screenshot of your screen to {path}", files=[str(path)])

    def screen_describe(question: str = "Describe what is on this screen.") -> ToolResult:
        if vision is None:
            raise ToolError("No vision model is set up. Add GEMINI_API_KEY to use screen understanding.")
        path = capture()
        width, height = backend.size()
        prompt = (
            f"This is a screenshot of the user's {width}x{height} screen. {question} "
            "If you mention something to click, give its approximate x,y pixel position."
        )
        answer = vision(path.read_bytes(), prompt)
        return ToolResult(True, answer, files=[str(path)])

    def screen_info() -> str:
        width, height = backend.size()
        x, y = backend.position()
        return f"Screen is {width}x{height}. Mouse is at {x},{y}."

    def mouse_click(x: int, y: int, button: str = "left", double: bool = False) -> str:
        width, height = backend.size()
        if not (0 <= x < width and 0 <= y < height):
            raise ToolError(f"{x},{y} is off the screen ({width}x{height})")
        backend.click(x, y, button, 2 if double else 1)
        return f"Clicked {button} at {x},{y}"

    def type_text(text: str) -> str:
        backend.type_text(text)
        return f"Typed {len(text)} characters"

    def press_keys(keys: str) -> str:
        parts = [k.strip().lower() for k in keys.replace(" ", "").split("+") if k.strip()]
        if not parts:
            raise ToolError("Give keys like ctrl+s or enter")
        backend.hotkey(parts)
        return f"Pressed {'+'.join(parts)}"

    def scroll(amount: int) -> str:
        backend.scroll(amount)
        return f"Scrolled {'up' if amount > 0 else 'down'} {abs(amount)}"

    def open_item(target: str) -> str:
        opener(target)
        return f"Opened {target}"

    return [
        Tool(
            "screen_screenshot",
            "Take a screenshot of the user's main screen and save it as a PNG file.",
            screen_screenshot,
            params([]),
            risk="read",
            category="screen",
            target=lambda a: "main screen",
        ),
        Tool(
            "screen_describe",
            "Look at the user's screen with the vision model and answer a question about it.",
            screen_describe,
            params([], question=("string", "What to find out about the screen")),
            risk="share",
            category="screen",
            target=lambda a: "screenshot to the vision model",
            preview=lambda a: (
                "A screenshot of your whole screen will be sent to Google Gemini to answer: "
                + a.get("question", "describe the screen")
            ),
        ),
        Tool(
            "screen_info",
            "Get the screen size and mouse position.",
            screen_info,
            risk="read",
            category="screen",
        ),
        Tool(
            "mouse_click",
            "Click the mouse at x,y screen pixels.",
            mouse_click,
            params(
                ["x", "y"],
                x=("integer", "Pixels from the left"),
                y=("integer", "Pixels from the top"),
                button=("string", "left, right or middle", {"enum": ["left", "right", "middle"]}),
                double=("boolean", "Double-click"),
            ),
            risk="control",
            category="screen",
            target=lambda a: f"{a.get('button', 'left')} click at {a.get('x')},{a.get('y')}",
        ),
        Tool(
            "type_text",
            "Type text with the keyboard into whatever has focus on screen. Never for passwords.",
            type_text,
            params(["text"], text=("string", "Text to type")),
            risk="control",
            category="screen",
            target=lambda a: f"type {a.get('text', '')[:60]!r}",
        ),
        Tool(
            "press_keys",
            "Press a key or shortcut, e.g. enter, ctrl+s, alt+tab, win+d.",
            press_keys,
            params(["keys"], keys=("string", "Keys joined with +")),
            risk="control",
            category="screen",
            target=lambda a: f"press {a.get('keys', '')}",
        ),
        Tool(
            "scroll",
            "Scroll the mouse wheel. Positive is up, negative is down.",
            scroll,
            params(["amount"], amount=("integer", "Clicks of the wheel")),
            risk="control",
            category="screen",
            target=lambda a: f"scroll {a.get('amount')}",
        ),
        Tool(
            "open_item",
            "Open a file, folder, app or web address with its default Windows program.",
            open_item,
            params(["target"], target=("string", "Path, app name such as notepad, or URL")),
            risk="execute",
            category="screen",
            target=lambda a: a.get("target", ""),
        ),
    ]
