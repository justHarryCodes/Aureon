import threading

from fastapi.testclient import TestClient

from aureon.memory import KnowledgeBase
from aureon.runtime import Aureon
from aureon.ui.server import create_app


class FakeLoop:
    def __init__(self):
        self._stop = threading.Event()

    @property
    def running(self):
        return not self._stop.is_set()

    def run(self):
        self._stop.wait(5)

    def stop(self):
        self._stop.set()


class FakeMic:
    stopped = False

    def stop(self):
        self.stopped = True


def _client(make_assistant, settings, store, replies=None):
    assistant = make_assistant(replies or ["Hi Harry!"])
    aureon = Aureon(settings, store, KnowledgeBase(store), assistant)
    mic = FakeMic()
    app = create_app(aureon, voice_factory=lambda on_event: (FakeLoop(), mic))
    return TestClient(app), mic


def test_index_and_status(make_assistant, settings, store):
    client, _ = _client(make_assistant, settings, store)
    assert "Aureon" in client.get("/").text
    status = client.get("/api/status").json()
    assert status["name"] == "Aureon" and status["llm_ready"] is True


def test_chat_endpoint(make_assistant, settings, store):
    client, _ = _client(make_assistant, settings, store)
    reply = client.post("/api/chat", json={"text": "hello"}).json()
    assert reply["text"] == "Hi Harry!"


def test_memory_endpoints(make_assistant, settings, store):
    client, _ = _client(make_assistant, settings, store)
    memory_id = client.post("/api/memories", json={"content": "Likes tea"}).json()["id"]
    assert client.get("/api/memories").json()[0]["content"] == "Likes tea"
    assert client.delete(f"/api/memories/{memory_id}").status_code == 200
    assert client.delete(f"/api/memories/{memory_id}").status_code == 404
    assert client.post("/api/memories", json={"content": "  "}).status_code == 400


def test_knowledge_endpoints(make_assistant, settings, store, tmp_path):
    client, _ = _client(make_assistant, settings, store)
    (tmp_path / "plan.md").write_text("Phase one is the voice assistant.")
    result = client.post(
        "/api/knowledge/ingest", json={"path": str(tmp_path / "plan.md"), "project": "aureon"}
    ).json()
    assert len(result["added"]) == 1
    client.post("/api/knowledge/note", json={"title": "Idea", "text": "Add a camera later."})
    docs = client.get("/api/knowledge").json()
    assert {d["title"] for d in docs} == {"plan.md", "Idea"}
    assert client.get("/api/status").json()["projects"] == ["aureon"]


def test_voice_start_stop(make_assistant, settings, store):
    client, mic = _client(make_assistant, settings, store)
    assert client.post("/api/voice/start").json() == {"running": True}
    assert client.get("/api/status").json()["voice_running"] is True
    assert client.post("/api/voice/stop").json() == {"running": False}
    assert mic.stopped


def test_websocket_sends_state(make_assistant, settings, store):
    client, _ = _client(make_assistant, settings, store)
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json() == {"event": "idle"}


def test_other_websites_are_refused(make_assistant, settings, store):
    client, _ = _client(make_assistant, settings, store)
    response = client.get("/api/memories", headers={"origin": "https://evil.example"})
    assert response.status_code == 403
    assert client.get("/api/memories", headers={"origin": "http://127.0.0.1:8765"}).status_code == 200
