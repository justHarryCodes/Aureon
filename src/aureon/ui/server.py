"""Local HTTP + WebSocket API behind the desktop window.

The same API can later sit behind a Tauri shell, a phone app or a robot, which is why
the interface talks to Aureon only through it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..runtime import Aureon

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    text: str
    project: str | None = None


class MemoryRequest(BaseModel):
    content: str


class IngestRequest(BaseModel):
    path: str
    project: str | None = None


class NoteRequest(BaseModel):
    title: str
    text: str
    project: str | None = None


class EventHub:
    """Fans out assistant events (state changes, transcripts) to every open window."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.state = "idle"

    def publish(self, event: str, data: dict | None = None) -> None:
        if event in {"idle", "listening", "transcribing", "thinking", "searching", "speaking"}:
            self.state = event
        if self.loop is None:
            return
        message = {"event": event, **(data or {})}
        for ws in list(self.clients):
            asyncio.run_coroutine_threadsafe(self._send(ws, message), self.loop)

    async def _send(self, ws: WebSocket, message: dict) -> None:
        try:
            await ws.send_json(message)
        except Exception:
            self.clients.discard(ws)


def create_app(aureon: Aureon, voice_factory=None) -> FastAPI:
    """``voice_factory(on_event)`` returns (voice_loop, microphone); injectable for tests."""
    hub = EventHub()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        yield

    app = FastAPI(title="Aureon", lifespan=lifespan)
    port = aureon.settings.ui_port
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}", "http://testserver"}

    @app.middleware("http")
    async def same_origin_only(request, call_next):
        # Stop other websites open in your browser from talking to Aureon's local API.
        origin = request.headers.get("origin")
        if origin and origin not in allowed_origins:
            return JSONResponse({"detail": "Cross-origin requests are not allowed"}, 403)
        return await call_next(request)

    voice: dict = {"loop": None, "mic": None, "thread": None, "error": None}
    lock = threading.Lock()
    assistant = aureon.assistant

    if voice_factory is None:
        from ..runtime import build_voice_loop

        def voice_factory(on_event):
            return build_voice_loop(aureon, on_event)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> dict:
        settings = aureon.settings
        return {
            "name": settings.assistant_name,
            "state": hub.state,
            "voice_running": voice["loop"] is not None and voice["loop"].running,
            "voice_error": voice["error"],
            "llm_ready": assistant.llm.available(),
            "project": assistant.project,
            "projects": aureon.store.list_projects(),
            "embedder": aureon.store.embedder.name,
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        if request.project is not None:
            assistant.project = request.project or None
        hub.publish("heard", {"text": request.text, "source": "text"})
        reply = assistant.ask(request.text, on_status=hub.publish)
        hub.publish("reply", {"text": reply.text, "sources": reply.sources, "source": "text"})
        hub.publish("idle")
        return {"text": reply.text, "sources": reply.sources, "searched": reply.searched}

    @app.post("/api/conversation/new")
    def new_conversation() -> dict:
        return {"conversation_id": assistant.new_conversation()}

    @app.get("/api/memories")
    def memories() -> list[dict]:
        return [m.__dict__ for m in aureon.store.list_memories()]

    @app.post("/api/memories")
    def add_memory(request: MemoryRequest) -> dict:
        if not request.content.strip():
            raise HTTPException(400, "Memory is empty")
        return {"id": aureon.store.add_memory(request.content, kind="note", source="user")}

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: int) -> dict:
        if not aureon.store.delete_memory(memory_id):
            raise HTTPException(404, "No such memory")
        return {"deleted": memory_id}

    @app.get("/api/knowledge")
    def documents(project: str | None = None) -> list[dict]:
        return aureon.store.list_documents(project)

    @app.post("/api/knowledge/ingest")
    def ingest(request: IngestRequest) -> dict:
        result = aureon.knowledge.ingest_path(request.path, request.project or None)
        return result.__dict__

    @app.post("/api/knowledge/note")
    def add_note(request: NoteRequest) -> dict:
        if not request.text.strip():
            raise HTTPException(400, "Note is empty")
        doc_id = aureon.knowledge.add_text(request.text, request.title, request.project or None)
        return {"id": doc_id}

    @app.delete("/api/knowledge/{document_id}")
    def delete_document(document_id: int) -> dict:
        if not aureon.store.delete_document(document_id):
            raise HTTPException(404, "No such document")
        return {"deleted": document_id}

    @app.post("/api/voice/start")
    def voice_start() -> dict:
        with lock:
            if voice["loop"] is not None and voice["loop"].running:
                return {"running": True}
            try:
                loop, mic = voice_factory(hub.publish)
            except Exception as exc:
                voice["error"] = str(exc)
                log.exception("Could not start voice")
                raise HTTPException(500, f"Could not start voice: {exc}") from exc
            voice.update(loop=loop, mic=mic, error=None)
            voice["thread"] = threading.Thread(target=loop.run, daemon=True)
            voice["thread"].start()
            return {"running": True}

    @app.post("/api/voice/stop")
    def voice_stop() -> dict:
        with lock:
            if voice["loop"] is not None:
                voice["loop"].stop()
                if voice["thread"] is not None:
                    voice["thread"].join(timeout=3)
                if voice["mic"] is not None and hasattr(voice["mic"], "stop"):
                    voice["mic"].stop()
            voice.update(loop=None, mic=None, thread=None)
            hub.publish("idle")
            return {"running": False}

    @app.websocket("/ws")
    async def events(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if origin and origin not in allowed_origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        hub.clients.add(ws)
        await ws.send_json({"event": hub.state})
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.clients.discard(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.state.hub = hub
    return app
