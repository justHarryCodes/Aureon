"""Wake-word detection.

Two engines:

* ``whisper`` listens for short bursts of speech and transcribes them with a tiny
  Whisper model, then checks for "Aureon". It works out of the box with any wake
  word and also catches a command in the same breath ("Aureon, what's the time?").
* ``openwakeword`` runs a small neural model on every 80 ms frame. It's much lighter
  on CPU, but a custom word like "Aureon" needs a trained model (see docs/wake-word.md).
"""

from __future__ import annotations

import difflib
import re
from abc import ABC, abstractmethod

import numpy as np

from .audio import FRAME_SECONDS, SAMPLE_RATE, SpeechGate

# Ways speech recognisers commonly spell "Aureon".
ALIASES = {"aureon", "aurion", "oreon", "orion", "aurean", "oriun", "orien", "auryon", "areon"}
_NON_WORD = re.compile(r"[^a-z0-9' ]+")


def _normalize(text: str) -> list[str]:
    return _NON_WORD.sub(" ", text.lower()).split()


def matches_wake_phrase(text: str, wake_words: list[str], threshold: float = 0.78) -> str | None:
    """If ``text`` contains a wake word, return what was said after it (may be "").

    Returns None when no wake word is present.
    """
    tokens = _normalize(text)
    if not tokens:
        return None
    targets = [_normalize(w) for w in wake_words if _normalize(w)]
    single_targets = {t[0] for t in targets if len(t) == 1}
    if single_targets & {"aureon"}:
        single_targets |= ALIASES
    for target in sorted(targets, key=len, reverse=True):
        size = len(target)
        for start in range(len(tokens) - size + 1):
            window = tokens[start : start + size]
            joined, wanted = " ".join(window), " ".join(target)
            hit = joined == wanted or (difflib.SequenceMatcher(None, joined, wanted).ratio() >= threshold)
            if size == 1 and window[0] in single_targets:
                hit = True
            if hit:
                return " ".join(tokens[start + size :]).strip()
    return None


class WakeWordDetector(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray) -> str | None:
        """Feed one 80 ms frame. Returns None, or the text spoken after the wake word."""

    def reset(self) -> None:  # noqa: B027 - optional hook
        pass


class OpenWakeWordDetector(WakeWordDetector):
    def __init__(self, model: str, threshold: float = 0.5) -> None:
        from openwakeword.model import Model

        try:
            self._model = Model(wakeword_models=[model], inference_framework="onnx")
        except Exception:
            import openwakeword.utils

            openwakeword.utils.download_models()  # fetch the built-in models once
            self._model = Model(wakeword_models=[model], inference_framework="onnx")
        self.threshold = threshold

    def process(self, frame: np.ndarray) -> str | None:
        scores = self._model.predict(frame)
        if any(score >= self.threshold for score in scores.values()):
            self.reset()
            return ""
        return None

    def reset(self) -> None:
        self._model.reset()


class WhisperKeywordDetector(WakeWordDetector):
    def __init__(
        self,
        stt,
        wake_words: list[str],
        gate: SpeechGate | None = None,
        max_seconds: float = 6.0,
        end_silence: float = 0.5,
    ) -> None:
        self.stt = stt
        self.wake_words = wake_words
        self.gate = gate or SpeechGate()
        self.max_frames = int(max_seconds / FRAME_SECONDS)
        self.end_frames = int(end_silence / FRAME_SECONDS)
        self._frames: list[np.ndarray] = []
        self._silent = 0
        self._preroll: list[np.ndarray] = []

    def reset(self) -> None:
        self._frames, self._silent, self._preroll = [], 0, []

    def process(self, frame: np.ndarray) -> str | None:
        speech = self.gate.is_speech(frame)
        if not self._frames:
            self._preroll = (self._preroll + [frame])[-3:]
            if speech:
                self._frames = list(self._preroll)
            return None
        self._frames.append(frame)
        self._silent = 0 if speech else self._silent + 1
        if self._silent < self.end_frames and len(self._frames) < self.max_frames:
            return None
        audio = np.concatenate(self._frames)
        self.reset()
        if len(audio) < SAMPLE_RATE * 0.3:
            return None
        return matches_wake_phrase(self.stt.transcribe(audio), self.wake_words)


def build_wake_detector(settings, stt_factory) -> WakeWordDetector | None:
    if settings.wake_engine == "none":
        return None
    if settings.wake_engine == "openwakeword":
        return OpenWakeWordDetector(settings.openwakeword_model, settings.wake_threshold)
    return WhisperKeywordDetector(stt_factory(settings.wake_whisper_model), settings.wake_words)
