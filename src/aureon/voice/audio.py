"""Microphone capture, speech endpointing and playback."""

from __future__ import annotations

import io
import queue
import wave
from typing import Protocol

import numpy as np

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280  # 80 ms, the frame size openWakeWord expects
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE


class FrameSource(Protocol):
    def read(self, timeout: float | None = None) -> np.ndarray | None: ...
    def clear(self) -> None: ...


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


class SpeechGate:
    """Energy-based voice activity detection with an adaptive noise floor."""

    def __init__(self, ratio: float = 2.5, min_level: float = 250.0) -> None:
        self.noise = min_level / ratio
        self.ratio = ratio
        self.min_level = min_level

    def is_speech(self, frame: np.ndarray) -> bool:
        level = rms(frame)
        speech = level > max(self.noise * self.ratio, self.min_level)
        if not speech:  # slowly track background noise
            self.noise = 0.95 * self.noise + 0.05 * level
        return speech


class Microphone:
    """Streams 16 kHz mono int16 frames from the default (or chosen) input device."""

    def __init__(self, device: str | int | None = None) -> None:
        import sounddevice as sd

        if isinstance(device, str) and device.strip().isdigit():
            device = int(device)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=device or None,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status) -> None:
        try:
            self._queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def start(self) -> Microphone:
        self._stream.start()
        return self

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


def record_utterance(
    source: FrameSource,
    start_timeout: float = 6.0,
    silence_seconds: float = 0.9,
    max_seconds: float = 20.0,
    gate: SpeechGate | None = None,
    preroll_frames: int = 4,
) -> np.ndarray | None:
    """Record one spoken utterance. Returns None if nobody starts speaking in time."""
    gate = gate or SpeechGate()
    start_frames = round(start_timeout / FRAME_SECONDS)
    end_frames = max(1, round(silence_seconds / FRAME_SECONDS))
    max_frames = round(max_seconds / FRAME_SECONDS)
    preroll: list[np.ndarray] = []
    captured: list[np.ndarray] = []
    waited = 0  # frames (or frame-equivalents of empty reads) before speech starts
    silent = 0
    talking = False
    while True:
        frame = source.read(timeout=1.0)
        if frame is None:
            if talking:
                break
            waited += round(1.0 / FRAME_SECONDS)
            if waited >= start_frames:
                return None
            continue
        speech = gate.is_speech(frame)
        if not talking:
            preroll = (preroll + [frame])[-preroll_frames:]
            waited += 1
            if speech:
                talking = True
                captured.extend(preroll)
            elif waited >= start_frames:
                return None
            continue
        captured.append(frame)
        silent = 0 if speech else silent + 1
        if silent >= end_frames or len(captured) >= max_frames:
            break
    return np.concatenate(captured) if captured else None


def to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return buffer.getvalue()


def play_audio(audio: np.ndarray, sample_rate: int) -> None:
    import sounddevice as sd

    sd.play(audio, sample_rate)
    sd.wait()


def chime(sample_rate: int = 22_050) -> tuple[np.ndarray, int]:
    """A short, soft two-tone 'I'm listening' sound."""
    tones = []
    for freq in (660, 880):
        t = np.linspace(0, 0.09, int(sample_rate * 0.09), endpoint=False)
        envelope = np.sin(np.pi * t / t[-1])
        tones.append(0.25 * envelope * np.sin(2 * np.pi * freq * t))
    return (np.concatenate(tones) * 32767).astype(np.int16), sample_rate
