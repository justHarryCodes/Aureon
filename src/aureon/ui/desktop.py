"""Open Aureon's interface in a native desktop window (or the browser as a fallback)."""

from __future__ import annotations

import logging
import threading
import time
import webbrowser

import httpx
import uvicorn

from ..runtime import Aureon
from .server import create_app

log = logging.getLogger(__name__)


def _wait_until_up(url: str, seconds: float = 15.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/api/status", timeout=1.0).status_code == 200:
                return True
        except httpx.HTTPError:
            time.sleep(0.2)
    return False


def run_desktop(aureon: Aureon, browser: bool = False) -> None:
    settings = aureon.settings
    url = f"http://{settings.ui_host}:{settings.ui_port}"
    server = uvicorn.Server(
        uvicorn.Config(create_app(aureon), host=settings.ui_host, port=settings.ui_port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    if not _wait_until_up(url):
        raise RuntimeError(f"The interface didn't start on {url}")

    if not browser:
        try:
            import webview

            webview.create_window(settings.assistant_name, url, width=1100, height=760, min_size=(720, 520))
            webview.start()
            server.should_exit = True
            return
        except ImportError:
            log.warning("pywebview isn't installed; opening Aureon in your browser instead")
        except Exception as exc:
            log.warning("Native window failed (%s); opening Aureon in your browser instead", exc)

    webbrowser.open(url)
    print(f"{settings.assistant_name} is running at {url}  (press Ctrl+C to quit)")
    try:
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        server.should_exit = True
