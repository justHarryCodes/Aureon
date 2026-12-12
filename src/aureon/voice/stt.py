"""Speech-to-text: local faster-whisper, or Groq's free hosted Whisper."""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx
import numpy as np

from .audio import SAMPLE_RATE, to_wav_bytes

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class SpeechToText(ABC):
    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str: ...


class LocalWhisperSTT(SpeechToText):
    def __init__(
        self,
        model: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "en",
        download_root: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            model, device=device, compute_type=compute_type, download_root=download_root
        )
        self.language = language or None

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        samples = np.asarray(audio, dtype=np.float32) / 32768.0
        segments, _ = self._model.transcribe(samples, language=self.language, beam_size=1, vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()


class GroqWhisperSTT(SpeechToText):
    def __init__(
        self,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
        language: str | None = "en",
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("STT_BACKEND=groq needs GROQ_API_KEY")
        self.api_key = api_key
        self.model = model
        self.language = language
        self._client = client or httpx.Client(timeout=60.0)

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        data = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        response = self._client.post(
            GROQ_STT_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            data=data,
            files={"file": ("speech.wav", to_wav_bytes(audio, sample_rate), "audio/wav")},
        )
        response.raise_for_status()
        return response.json().get("text", "").strip()


def build_stt(settings, model: str | None = None) -> SpeechToText:
    if settings.stt_backend == "groq" and model is None:
        return GroqWhisperSTT(settings.groq_api_key, settings.groq_stt_model, settings.stt_language)
    return LocalWhisperSTT(
        model or settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
        settings.stt_language,
        download_root=str(settings.data_dir / "models" / "whisper"),
    )
