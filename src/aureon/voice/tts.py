"""Text-to-speech: Piper (natural, local) or the built-in Windows SAPI voices."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def clean_for_speech(text: str) -> str:
    """Strip markdown, links and symbols that sound bad when read aloud."""
    text = re.sub(r"```.*?```", " I've put the code on screen. ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_~]{1,3}", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class TextToSpeech(ABC):
    @abstractmethod
    def speak(self, text: str) -> None: ...


class SilentTTS(TextToSpeech):
    def speak(self, text: str) -> None:
        return None


class PiperTTS(TextToSpeech):
    def __init__(self, voice_path: str) -> None:
        try:
            from piper_tts import PiperVoice  # piper-tts 1.4+
        except ImportError:
            from piper import PiperVoice

        if not Path(voice_path).exists():
            raise FileNotFoundError(f"Piper voice not found at {voice_path}. See README: 'Download a voice'.")
        self._voice = PiperVoice.load(voice_path)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        voice = self._voice
        if hasattr(voice, "synthesize_stream_raw"):  # piper-tts 1.2
            raw = b"".join(voice.synthesize_stream_raw(text))
            return np.frombuffer(raw, dtype=np.int16), voice.config.sample_rate
        chunks = list(voice.synthesize(text))  # piper-tts 1.3+
        if not chunks:
            return np.zeros(0, dtype=np.int16), 22_050
        audio = np.concatenate([c.audio_int16_array for c in chunks])
        return audio, chunks[0].sample_rate

    def speak(self, text: str) -> None:
        from .audio import play_audio

        audio, sample_rate = self.synthesize(text)
        if audio.size:
            play_audio(audio, sample_rate)


class SapiTTS(TextToSpeech):
    """Windows' built-in voices via pyttsx3. Robotic, but needs no download."""

    def __init__(self, rate: int = 185) -> None:
        import pyttsx3

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)

    def speak(self, text: str) -> None:
        self._engine.say(text)
        self._engine.runAndWait()


PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def piper_voice_urls(name: str) -> list[str]:
    """URLs of a Piper voice's model and config, e.g. for 'en_US-lessac-medium'."""
    try:
        locale, speaker, quality = name.split("-")
        language = locale.split("_")[0]
    except ValueError as exc:
        raise ValueError(f"Voice names look like en_US-lessac-medium, not {name!r}") from exc
    base = f"{PIPER_VOICES_URL}/{language}/{locale}/{speaker}/{quality}/{name}.onnx"
    return [base, base + ".json"]


def download_piper_voice(name: str, folder: str | Path) -> Path:
    """Download a free Piper voice into ``folder`` and return the model path."""
    import httpx

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for url in piper_voice_urls(name):
        target = folder / url.rsplit("/", 1)[1]
        if target.exists() and target.stat().st_size > 0:
            continue
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            partial = target.with_suffix(target.suffix + ".part")
            with open(partial, "wb") as handle:
                for block in response.iter_bytes():
                    handle.write(block)
            partial.replace(target)
    return folder / f"{name}.onnx"


def build_tts(settings) -> TextToSpeech:
    if settings.tts_backend == "none":
        return SilentTTS()
    if settings.tts_backend == "piper":
        try:
            return PiperTTS(settings.piper_voice)
        except Exception as exc:
            log.warning("Piper unavailable (%s); falling back to Windows voices", exc)
    try:
        return SapiTTS()
    except Exception as exc:
        log.warning("No text-to-speech available (%s); replies will be text only", exc)
        return SilentTTS()
