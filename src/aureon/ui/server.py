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
from ..tools.permissions import ActionRequest, Decision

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


class ApprovalDecision(BaseModel):
    decision: Decision


class FeedbackRequest(BaseModel):
    score: float
    comment: str = ""


class TaskRequest(BaseModel):
    goal: str


class WorkflowRunRequest(BaseModel):
    inputs: dict[str, str] = {}


class LessonRequest(BaseModel):
    lesson: str


class ApprovalBroker:
    """Shows approval requests in every open window and waits for your answer.

    Nobody answering within the timeout counts as no.
    """

    def __init__(self, hub: EventHub, timeout: float = 120.0) -> None:
        self.hub = hub
        self.timeout = timeout
        self.pending: dict[str, tuple[ActionRequest, threading.Event, dict]] = {}
        self._lock = threading.Lock()

    def __call__(self, request: ActionRequest) -> Decision:
        if not self.hub.clients:
            return Decision.DENY
        done = threading.Event()
        answer: dict = {}
        with self._lock:
            self.pending[request.id] = (request, done, answer)
        self.hub.publish("approval", self.describe(request))
        try:
            if not done.wait(self.timeout):
                self.hub.publish("approval_closed", {"id": request.id, "decision": "timeout"})
                return Decision.DENY
            return answer.get("decision", Decision.DENY)
        finally:
            with self._lock:
                self.pending.pop(request.id, None)

    @staticmethod
    def describe(request: ActionRequest) -> dict:
        return {
            "id": request.id,
            "tool": request.tool,
            "risk": request.risk,
            "summary": request.summary,
            "target": request.target,
            "preview": request.preview,
        }

    def answer(self, request_id: str, decision: Decision) -> bool:
        with self._lock:
            entry = self.pending.get(request_id)
        if entry is None:
            return False
        _, done, answer = entry
        answer["decision"] = decision
        done.set()
        self.hub.publish("approval_closed", {"id": request_id, "decision": decision.value})
        return True

    def list(self) -> list[dict]:
        with self._lock:
            return [self.describe(r) for r, _, _ in self.pending.values()]


class EventHub:
    """Fans out assistant events (state changes, transcripts) to every open window."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.state = "idle"

    def publish(self, event: str, data: dict | None = None) -> None:
        if event in {"idle", "listening", "transcribing", "thinking", "searching", "speaking", "working"}:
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
    broker = ApprovalBroker(hub, aureon.settings.approval_timeout)
    toolbox = aureon.toolbox
    if toolbox is not None:
        toolbox.set_approver(broker)
        toolbox.executor.on_event = hub.publish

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
            "tools": len(toolbox.registry) if toolbox else 0,
            "workspace": str(toolbox.workspace.root) if toolbox else None,
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        if request.project is not None:
            assistant.project = request.project or None
        hub.publish("heard", {"text": request.text, "source": "text"})
        reply = assistant.ask(request.text, on_status=hub.publish)
        hub.publish("reply", {"text": reply.text, "sources": reply.sources, "source": "text"})
        hub.publish("idle")
        return {
            "text": reply.text,
            "sources": reply.sources,
            "searched": reply.searched,
            "tools_used": reply.tools_used,
            "files": reply.files,
        }

    @app.post("/api/feedback")
    def feedback(request: FeedbackRequest) -> dict:
        if aureon.learning is None:
            raise HTTPException(400, "Learning is turned off")
        lesson = assistant.rate_last(max(0.0, min(1.0, request.score)), request.comment)
        return {"recorded": True, "lesson": lesson}

    @app.get("/api/approvals")
    def approvals() -> list[dict]:
        return broker.list()

    @app.post("/api/approvals/{request_id}")
    def answer_approval(request_id: str, body: ApprovalDecision) -> dict:
        if not broker.answer(request_id, body.decision):
            raise HTTPException(404, "That request is no longer waiting")
        return {"answered": request_id}

    def need_tools():
        if toolbox is None:
            raise HTTPException(400, "Tools are turned off (TOOLS_ENABLED=false)")
        return toolbox

    @app.get("/api/tools")
    def tools() -> list[dict]:
        box = need_tools()
        return [
            {"name": t.name, "category": t.category, "risk": t.risk, "description": t.description}
            for t in box.registry.all()
        ]

    @app.get("/api/audit")
    def audit(limit: int = 100) -> list[dict]:
        box = need_tools()
        return [e.__dict__ for e in box.audit.recent(limit)] if box.audit else []

    @app.get("/api/tasks")
    def tasks() -> list[dict]:
        box = need_tools()
        return box.tasks.recent() if box.tasks else []

    @app.post("/api/tasks")
    def run_task(request: TaskRequest) -> dict:
        box = need_tools()
        if not request.goal.strip():
            raise HTTPException(400, "Say what the task is")
        hub.publish("working")
        try:
            result = box.orchestrator.run(request.goal, on_status=hub.publish)
        finally:
            hub.publish("idle")
        hub.publish("reply", {"text": result.summary, "sources": result.sources, "source": "task"})
        return {
            "task_id": result.task_id,
            "status": result.status,
            "summary": result.summary,
            "files": result.files,
            "steps": [
                {"title": s.title, "specialist": s.specialist, "status": s.status} for s in result.plan.steps
            ],
        }

    @app.get("/api/workflows")
    def workflows() -> list[dict]:
        box = need_tools()
        return [w.__dict__ for w in box.workflows.list()]

    @app.post("/api/workflows/{name}/run")
    def run_workflow(name: str, request: WorkflowRunRequest) -> dict:
        box = need_tools()
        workflow = box.workflows.get(name)
        if workflow is None:
            raise HTTPException(404, "No such workflow")
        run = box.workflow_runner().run(workflow, request.inputs, on_status=hub.publish)
        hub.publish("idle")
        return {"ok": run.ok, "error": run.error, "outputs": run.outputs}

    @app.delete("/api/workflows/{name}")
    def delete_workflow(name: str) -> dict:
        if not need_tools().workflows.delete(name):
            raise HTTPException(404, "No such workflow")
        return {"deleted": name}

    @app.get("/api/lessons")
    def lessons() -> list[dict]:
        if aureon.learning is None:
            return []
        return [lesson.__dict__ for lesson in aureon.learning.list_lessons()]

    @app.post("/api/lessons")
    def add_lesson(request: LessonRequest) -> dict:
        if aureon.learning is None or not request.lesson.strip():
            raise HTTPException(400, "Can't save that lesson")
        return {"id": aureon.learning.add_lesson(request.lesson, source="user")}

    @app.delete("/api/lessons/{lesson_id}")
    def delete_lesson(lesson_id: int) -> dict:
        if aureon.learning is None or not aureon.learning.delete_lesson(lesson_id):
            raise HTTPException(404, "No such lesson")
        return {"deleted": lesson_id}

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
    app.state.broker = broker
    return app
