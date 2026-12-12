import json

import httpx
import pytest

from aureon.llm import GeminiProvider, GroqProvider, LLMError, LLMRouter, Message, ToolCall
from aureon.llm.base import flatten_tool_messages, parse_text_tool_calls
from aureon.llm.gemini_provider import gemini_schema
from tests.conftest import FakeLLM

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path", "default": "x"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    }
]


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_text_protocol_parses_calls_and_ignores_unknown_tools():
    text = (
        'Sure.\n```json\n{"tool": "read_file", "arguments": {"path": "a.py"}}\n```\n'
        '{"tool": "rm", "arguments": {}}'
    )
    calls = parse_text_tool_calls(text, {"read_file"})
    assert [(c.name, c.arguments) for c in calls] == [("read_file", {"path": "a.py"})]
    assert parse_text_tool_calls("no tools here {not json}") == []


def test_default_chat_tools_uses_text_protocol():
    llm = FakeLLM(['{"tool": "read_file", "arguments": {"path": "a.py"}}', "It says hi."])
    turn = llm.chat_tools([Message("user", "read a.py")], TOOLS)
    assert turn.tool_calls[0].name == "read_file"
    assert "read_file(path: string)" in llm.calls[0][0].content
    history = [
        Message("user", "read a.py"),
        turn.as_message(),
        Message("tool", "hi", tool_call_id=turn.tool_calls[0].id, name="read_file"),
    ]
    assert llm.chat_tools(history, TOOLS).text == "It says hi."
    flat = flatten_tool_messages(history)
    assert flat[-1].role == "user" and "Result of read_file" in flat[-1].content


def test_groq_native_tool_calls_round_trip():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "Done"}}]})

    groq = GroqProvider("key", client=_client(handler))
    turn = groq.chat_tools([Message("user", "go")], TOOLS)
    assert seen[0]["tools"][0]["function"]["name"] == "read_file"
    assert turn.tool_calls[0].id == "call_1" and turn.tool_calls[0].arguments == {"path": "a.py"}
    messages = [
        Message("user", "go"),
        turn.as_message(),
        Message("tool", "print(1)", tool_call_id="call_1", name="read_file"),
    ]
    assert groq.chat_tools(messages, TOOLS).text == "Done"
    sent = seen[1]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'
    assert sent[2] == {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}


def test_groq_falls_back_to_text_protocol_on_malformed_call():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if "tools" in body:
            return httpx.Response(400, text='{"error": {"code": "tool_use_failed"}}')
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"tool": "read_file", "arguments": {"path": "b.py"}}'}}]
            },
        )

    turn = GroqProvider("key", client=_client(handler)).chat_tools([Message("user", "go")], TOOLS)
    assert turn.tool_calls[0].arguments == {"path": "b.py"}
    assert "tools" not in calls[1]


def test_gemini_function_calls_keep_raw_parts_and_send_responses():
    seen = []
    parts = [{"functionCall": {"name": "read_file", "args": {"path": "a.py"}}, "thoughtSignature": "sig"}]

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "All good"}]}}]})

    gemini = GeminiProvider("key", client=_client(handler))
    turn = gemini.chat_tools([Message("system", "Be brief."), Message("user", "go")], TOOLS)
    declared = seen[0]["tools"][0]["functionDeclarations"][0]
    assert "additionalProperties" not in declared["parameters"]
    assert "default" not in declared["parameters"]["properties"]["path"]
    assert turn.tool_calls[0].arguments == {"path": "a.py"}
    messages = [
        Message("user", "go"),
        turn.as_message(),
        Message("tool", "print(1)", tool_call_id=turn.tool_calls[0].id, name="read_file"),
    ]
    assert gemini.chat_tools(messages, TOOLS).text == "All good"
    contents = seen[1]["contents"]
    assert contents[1]["parts"][0]["thoughtSignature"] == "sig"
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "read_file"


def test_gemini_builds_function_calls_from_other_providers():
    contents = GeminiProvider.build_contents(
        [
            Message("user", "go"),
            Message("assistant", "", tool_calls=[ToolCall("read_file", {"path": "x"})]),
            Message("tool", "a", name="read_file"),
            Message("tool", "b", name="read_file"),
        ]
    )
    assert contents[1]["parts"] == [{"functionCall": {"name": "read_file", "args": {"path": "x"}}}]
    assert len(contents[2]["parts"]) == 2  # both results in one user turn


def test_gemini_schema_strips_unsupported_keys():
    clean = gemini_schema(
        {
            "type": "object",
            "$schema": "x",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string", "minLength": 1}},
                }
            },
        }
    )
    assert clean == {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
    }


def test_router_tool_calls_fall_back_and_vision_skips_non_vision_models():
    failing = GroqProvider("key", client=_client(lambda r: httpx.Response(500, text="down")))
    working = GeminiProvider(
        "key",
        client=_client(
            lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "seen"}]}}]})
        ),
    )
    router = LLMRouter([failing, working])
    assert router.chat_tools([Message("user", "hi")], TOOLS).text == "seen"
    assert router.describe_image(b"png", "what?") == "seen"
    with pytest.raises(LLMError, match="look at images"):
        LLMRouter([GroqProvider("key")]).describe_image(b"png", "what?")
