import json
import threading

from fastapi.testclient import TestClient

from aureon.memory import KnowledgeBase
from aureon.runtime import Aureon
from aureon.ui.server import create_app


def call(tool, **arguments):
    return json.dumps({"tool": tool, "arguments": arguments})


def _client(make_tool_assistant, tool_settings, store, replies, fast_reply="[]"):
    assistant, _ = make_tool_assistant(replies, fast_reply=fast_reply, learning=True)
    aureon = Aureon(
        tool_settings, store, KnowledgeBase(store), assistant, assistant.toolbox, assistant.learning
    )
    return TestClient(create_app(aureon, voice_factory=lambda on_event: (None, None))), assistant


def _next(ws, event):
    while True:
        message = ws.receive_json()
        if message["event"] == event:
            return message


def test_approval_shows_in_the_window_and_waits_for_an_answer(make_tool_assistant, tool_settings, store):
    client, _ = _client(
        make_tool_assistant,
        tool_settings,
        store,
        [call("write_file", path="a.txt", content="hello"), "Saved a.txt."],
    )
    replies = {}
    with client, client.websocket_connect("/ws") as ws:
        worker = threading.Thread(
            target=lambda: replies.update(client.post("/api/chat", json={"text": "save"}).json())
        )
        worker.start()
        request = _next(ws, "approval")
        assert request["tool"] == "write_file" and "+hello" in request["preview"]
        assert client.get("/api/approvals").json()[0]["id"] == request["id"]
        assert client.post(f"/api/approvals/{request['id']}", json={"decision": "allow"}).status_code == 200
        worker.join(10)
    assert replies["text"] == "Saved a.txt." and replies["tools_used"] == ["write_file"]
    assert (tool_settings.workspace / "a.txt").read_text() == "hello"
    assert client.post("/api/approvals/gone", json={"decision": "allow"}).status_code == 404


def test_with_no_window_open_actions_are_refused(make_tool_assistant, tool_settings, store):
    client, _ = _client(
        make_tool_assistant,
        tool_settings,
        store,
        [call("write_file", path="a.txt", content="x"), "I wasn't allowed to."],
    )
    assert client.post("/api/chat", json={"text": "save"}).json()["text"] == "I wasn't allowed to."
    assert not (tool_settings.workspace / "a.txt").exists()
    audit = client.get("/api/audit").json()
    assert audit[0]["tool"] == "write_file" and audit[0]["allowed"] is False


def test_tools_feedback_and_lessons(make_tool_assistant, tool_settings, store):
    client, assistant = _client(
        make_tool_assistant,
        tool_settings,
        store,
        ["A long answer."],
        fast_reply='{"lesson": "Keep it short", "situation": "answers"}',
    )
    names = {t["name"]: t["risk"] for t in client.get("/api/tools").json()}
    assert names["read_file"] == "read" and names["run_command"] == "execute"
    assert client.get("/api/status").json()["tools"] == len(names)

    client.post("/api/chat", json={"text": "explain"})
    assert (
        client.post("/api/feedback", json={"score": 0, "comment": "too long"}).json()["lesson"]
        == "Keep it short"
    )
    lessons = client.get("/api/lessons").json()
    assert lessons[0]["lesson"] == "Keep it short"
    added = client.post("/api/lessons", json={"lesson": "Use metric units"}).json()["id"]
    assert client.delete(f"/api/lessons/{added}").status_code == 200
    assert client.get("/api/tasks").json() == [] and client.get("/api/workflows").json() == []
