from aureon.memory import HashEmbedder, KnowledgeBase, chunk_text


def test_hash_embedder_is_deterministic_and_normalized():
    embedder = HashEmbedder()
    a, b = embedder.embed(["I love jollof rice", "I love jollof rice"])
    assert abs(float(a @ a) - 1.0) < 1e-5
    assert float(a @ b) > 0.999


def test_memories_are_searchable_and_deduplicated(store):
    first = store.add_memory("The user's favourite food is jollof rice")
    store.add_memory("The user works as a software developer in Lagos")
    again = store.add_memory("The user's favourite food is jollof rice.")
    assert again == first
    assert len(store.list_memories()) == 2
    hits = store.search_memories("favourite food", k=1)
    assert "jollof" in hits[0].content
    assert store.delete_memory(first)
    assert len(store.list_memories()) == 1


def test_conversation_history_round_trip(store):
    conv = store.new_conversation()
    store.add_message(conv, "user", "hi")
    store.add_message(conv, "assistant", "hello")
    assert store.recent_messages(conv) == [("user", "hi"), ("assistant", "hello")]


def test_chunk_text_splits_long_text_with_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, max_chars=500, overlap=80)
    assert len(chunks) > 3
    assert all(len(c) <= 500 for c in chunks)
    assert chunk_text("") == []
    assert chunk_text("short") == ["short"]


def test_knowledge_ingest_and_project_scoping(store, tmp_path):
    kb = KnowledgeBase(store)
    general = tmp_path / "general"
    general.mkdir()
    (general / "recipes.md").write_text("Jollof rice needs tomatoes, peppers and rice.")
    (general / "photo.png").write_bytes(b"\x89PNG")
    project = tmp_path / "robot"
    project.mkdir()
    (project / "notes.txt").write_text("The Jetson robot uses ROS 2 for navigation.")

    first = kb.ingest_path(general)
    assert len(first.added) == 1 and len(first.skipped) == 1
    assert kb.ingest_path(general).added == []  # unchanged files are skipped
    kb.ingest_path(project, project="robot")

    no_project = kb.search("ROS 2 navigation robot", k=5)
    assert all(hit.project is None for hit in no_project)
    with_project = kb.search("ROS 2 navigation robot", project="robot", k=1)
    assert with_project[0].project == "robot"
    assert store.list_projects() == ["robot"]
    assert {d["title"] for d in store.list_documents()} == {"recipes.md", "notes.txt"}


def test_add_text_note(store):
    kb = KnowledgeBase(store)
    doc = kb.add_text("Meeting moved to Friday.", "Meeting")
    assert kb.add_text("Meeting moved to Friday.", "Meeting") == doc
    assert kb.search("when is the meeting")[0].document_title == "Meeting"


def test_reindex_after_changing_embedder(store):
    store.add_memory("The user drinks green tea every morning")
    store.embedder = HashEmbedder(dim=256)
    assert store.search_memories("green tea") == []
    assert store.reindex() == 1
    assert "green tea" in store.search_memories("green tea")[0].content
