"""Builds Aureon's parts from settings, so every entry point wires them the same way."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .agent import Assistant
from .config import Settings
from .learning import CorrectionLearner, LearningStore
from .llm import build_router
from .memory import KnowledgeBase, MemoryStore, make_embedder
from .toolbox import Toolbox, build_toolbox
from .tools import WebResearcher

log = logging.getLogger(__name__)


@dataclass
class Aureon:
    settings: Settings
    store: MemoryStore
    knowledge: KnowledgeBase
    assistant: Assistant
    toolbox: Toolbox | None = None
    learning: LearningStore | None = None


def build(settings: Settings | None = None) -> Aureon:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()
    embedder = make_embedder(
        settings.embedding_backend,
        settings.fastembed_model,
        cache_dir=str(settings.data_dir / "models" / "embeddings"),
    )
    store = MemoryStore(settings.db_path, embedder)
    if reindexed := store.reindex():
        log.info("Re-indexed %d memories and notes for %s", reindexed, embedder.name)
    knowledge = KnowledgeBase(store)
    researcher = WebResearcher() if settings.research_enabled else None
    llm = build_router(settings)
    toolbox = build_toolbox(settings, llm, store, knowledge, researcher) if settings.tools_enabled else None
    learning = LearningStore(store) if settings.learning_enabled else None
    learner = CorrectionLearner(llm, learning) if learning is not None else None
    assistant = Assistant(settings, llm, store, knowledge, researcher, toolbox, learning, learner)
    return Aureon(settings, store, knowledge, assistant, toolbox, learning)


def build_voice_loop(app: Aureon, on_event=None):
    """Create the microphone, speech engines and loop. Needs the [voice] extras."""
    from .voice.audio import Microphone, chime, play_audio
    from .voice.loop import VoiceLoop
    from .voice.stt import build_stt
    from .voice.tts import build_tts
    from .voice.wakeword import build_wake_detector

    settings = app.settings
    stt = build_stt(settings)
    tts = build_tts(settings)
    wake = build_wake_detector(settings, lambda model: build_stt(settings, model=model))
    mic = Microphone(settings.input_device or None).start()

    def play_chime() -> None:
        try:
            play_audio(*chime())
        except Exception:  # a chime is nice to have, never fatal
            log.debug("Chime failed", exc_info=True)

    loop = VoiceLoop(
        app.assistant,
        mic,
        stt,
        tts,
        wake,
        follow_up_seconds=settings.follow_up_seconds,
        on_event=on_event,
        play_chime=play_chime,
    )
    return loop, mic
