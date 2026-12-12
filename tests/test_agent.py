from aureon.agent import parse_json_list
from tests.conftest import FakeResearcher


def test_explicit_remember_saves_without_calling_llm(make_assistant, store):
    assistant = make_assistant()
    reply = assistant.ask("Remember that my sister's name is Ese.")
    assert "remember" in reply.text.lower()
    assert store.list_memories()[0].content == "my sister's name is Ese"
    assert assistant.llm.calls == []


def test_context_includes_memories_and_knowledge(make_assistant, store):
    assistant = make_assistant(["Your sister is Ese."])
    store.add_memory("The user's sister is called Ese")
    assistant.knowledge.add_text("Ese's birthday is on 3 March.", "Family")
    reply = assistant.ask("When is my sister Ese's birthday?", extract_in_background=False)
    assert reply.text == "Your sister is Ese."
    system = assistant.llm.calls[0][0].content
    assert "The user's name is Harry" in system
    assert "sister is called Ese" in system
    assert "3 March" in system


def test_history_is_sent_on_the_next_turn(make_assistant):
    assistant = make_assistant(["First answer", "Second answer"])
    assistant.ask("hello there friend", extract_in_background=False)
    assistant.ask("and again", extract_in_background=False)
    roles = [m.role for m in assistant.llm.calls[-1]]
    assert roles == ["system", "user", "assistant", "user"]


def test_search_loop_uses_researcher(make_assistant):
    researcher = FakeResearcher()
    assistant = make_assistant(
        ["SEARCH: weather in Lagos today", "It's sunny in Lagos."], researcher=researcher
    )
    reply = assistant.ask("What's the weather in Lagos?", extract_in_background=False)
    assert researcher.queries == ["weather in Lagos today"]
    assert reply.searched and reply.text == "It's sunny in Lagos."
    assert reply.sources == ["https://example.com"]
    assert "It is sunny" in assistant.llm.calls[1][-1].content


def test_search_loop_is_bounded(make_assistant):
    assistant = make_assistant(["SEARCH: again"], researcher=FakeResearcher())
    reply = assistant.ask("Loop forever?", extract_in_background=False)
    assert "couldn't find" in reply.text


def test_auto_extracted_memories_are_saved(make_assistant, store):
    assistant = make_assistant(["Nice!"], fast_reply='```json\n["The user is learning robotics."]\n```')
    reply = assistant.ask("I've started learning robotics this month", extract_in_background=False)
    assert reply.remembered == ["The user is learning robotics."]
    assert store.list_memories()[0].content == "The user is learning robotics."


def test_parse_json_list_is_tolerant():
    assert parse_json_list('Sure: ["a", "b"]') == ["a", "b"]
    assert parse_json_list("nothing here") == []
    assert parse_json_list("[not json]") == []
    assert parse_json_list('[1, "x", ""]') == ["x"]
