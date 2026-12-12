"""The voice conversation loop: wake word → listen → think → speak → follow up."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable

from ..agent import Assistant
from .audio import FrameSource, record_utterance
from .stt import SpeechToText
from .tts import TextToSpeech, clean_for_speech
from .wakeword import WakeWordDetector

log = logging.getLogger(__name__)

EventCallback = Callable[[str, dict], None]
_YES = re.compile(r"\b(yes|yeah|yep|sure|ok(ay)?|go ahead|do it|allow( it)?|approved?|fine)\b", re.I)
_NO = re.compile(r"\b(no|nope|don'?t|do not|stop|cancel|deny|wait)\b", re.I)
_NO_PROBLEM = re.compile(r"\bno (problem|worries)\b", re.I)
_ALWAYS = re.compile(r"\b(always|every time|for (this|the) session)\b", re.I)


def parse_approval(text: str):
    """Turn a spoken answer into a permission decision, or None if it's unclear."""
    from ..tools.permissions import Decision

    text = _NO_PROBLEM.sub("yes", text)
    if _NO.search(text):
        return Decision.DENY
    if _YES.search(text) or _ALWAYS.search(text):
        return Decision.ALLOW_SESSION if _ALWAYS.search(text) else Decision.ALLOW
    return None


_GOODBYE = re.compile(r"^(that'?s all|goodbye|bye|thanks?,? that'?s it|stop listening|never mind)\b", re.I)


class VoiceLoop:
    def __init__(
        self,
        assistant: Assistant,
        mic: FrameSource,
        stt: SpeechToText,
        tts: TextToSpeech,
        wake: WakeWordDetector | None,
        follow_up_seconds: float = 6.0,
        on_event: EventCallback | None = None,
        play_chime: Callable[[], None] | None = None,
    ) -> None:
        self.assistant = assistant
        self.mic = mic
        self.stt = stt
        self.tts = tts
        self.wake = wake
        self.follow_up_seconds = follow_up_seconds
        self.on_event = on_event or (lambda event, data: None)
        self.play_chime = play_chime or (lambda: None)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def wait_for_wake(self) -> str | None:
        """Block until the wake word is heard. Returns trailing command text, or None if stopped."""
        if self.wake is None:  # push-to-talk mode: caller decides when to listen
            return ""
        self.on_event("idle", {})
        while self.running:
            frame = self.mic.read(timeout=0.5)
            if frame is None:
                continue
            trailing = self.wake.process(frame)
            if trailing is not None:
                return trailing
        return None

    def listen(self, timeout: float) -> str:
        self.on_event("listening", {})
        audio = record_utterance(self.mic, start_timeout=timeout)
        if audio is None:
            return ""
        self.on_event("transcribing", {})
        return self.stt.transcribe(audio).strip()

    def respond(self, text: str) -> str:
        self.on_event("heard", {"text": text})
        reply = self.assistant.ask(text, on_status=self.on_event)
        self.on_event("reply", {"text": reply.text, "sources": reply.sources})
        self.on_event("speaking", {})
        self.tts.speak(clean_for_speech(reply.text))
        self.mic.clear()  # drop anything the mic picked up while we were talking
        return reply.text

    def approve(self, request):
        """Ask out loud before Aureon acts. Anything but a clear yes is a no."""
        from ..tools.permissions import Decision

        question = f"Can I {request.summary}? Say yes or no."
        for attempt in range(2):
            self.on_event("approval", {"summary": request.summary, "preview": request.preview})
            self.tts.speak(clean_for_speech(question if attempt == 0 else "Sorry, yes or no?"))
            self.mic.clear()
            answer = self.listen(timeout=8.0)
            decision = parse_approval(answer) if answer else None
            if decision is not None:
                return decision
        return Decision.DENY

    def conversation(self, first_text: str = "") -> None:
        """One conversation: answer, then keep listening for follow-ups without the wake word."""
        text = first_text if len(first_text.split()) >= 2 else ""
        if not text:
            self.play_chime()
            text = self.listen(timeout=6.0)
        while text and self.running:
            if _GOODBYE.match(text):
                self.on_event("reply", {"text": "Okay.", "sources": []})
                self.tts.speak("Okay.")
                break
            self.respond(text)
            if self.follow_up_seconds <= 0:
                break
            text = self.listen(timeout=self.follow_up_seconds)
        if self.wake:
            self.wake.reset()
        self.mic.clear()

    def run(self) -> None:
        while self.running:
            trailing = self.wait_for_wake()
            if trailing is None:
                break
            self.on_event("wake", {})
            try:
                self.conversation(trailing)
            except Exception as exc:  # keep the assistant alive through one bad turn
                log.exception("Voice turn failed")
                self.on_event("error", {"text": str(exc)})
            if self.wake is None:
                break
        self.on_event("stopped", {})
