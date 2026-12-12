import numpy as np
import pytest

from aureon.voice.audio import FRAME_SAMPLES, SpeechGate, chime, record_utterance, to_wav_bytes
from aureon.voice.loop import VoiceLoop
from aureon.voice.tts import clean_for_speech, piper_voice_urls
from aureon.voice.wakeword import WhisperKeywordDetector, matches_wake_phrase

WAKE = ["aureon", "hey aureon"]


@pytest.mark.parametrize(
    "heard, expected",
    [
        ("Aureon", ""),
        ("Hey Aureon, what's the time?", "what's the time"),
        ("Orion what's on today", "what's on today"),
        ("hey aurion", ""),
        ("Aurion, play music.", "play music"),
        ("what is the weather", None),
        ("I'm going around the area", None),
        ("", None),
    ],
)
def test_matches_wake_phrase(heard, expected):
    assert matches_wake_phrase(heard, WAKE) == expected


def _speech(n=1):
    t = np.arange(FRAME_SAMPLES * n)
    return (4000 * np.sin(2 * np.pi * 220 * t / 16000)).astype(np.int16)


def _silence():
    return np.zeros(FRAME_SAMPLES, dtype=np.int16)


class FakeMic:
    def __init__(self, frames):
        self.frames = list(frames)
        self.cleared = 0

    def read(self, timeout=None):
        return self.frames.pop(0) if self.frames else None

    def clear(self):
        self.cleared += 1


def test_record_utterance_captures_speech_until_silence():
    frames = [_silence()] * 5 + [_speech()] * 10 + [_silence()] * 15 + [_speech()] * 5
    mic = FakeMic(frames)
    audio = record_utterance(mic, silence_seconds=0.8)
    assert audio is not None
    # 3 silent pre-roll frames + 10 speech frames + 10 trailing silent frames (0.8 s)
    assert len(audio) == FRAME_SAMPLES * 23
    assert len(mic.frames) == 10  # the rest was left for the next turn


def test_record_utterance_times_out_without_speech():
    assert record_utterance(FakeMic([_silence()] * 100), start_timeout=1.0) is None


def test_speech_gate_ignores_quiet_noise():
    gate = SpeechGate()
    noise = (np.random.default_rng(0).normal(0, 30, FRAME_SAMPLES)).astype(np.int16)
    assert not gate.is_speech(noise)
    assert gate.is_speech(_speech())


def test_clean_for_speech():
    text = "## Hi\n**Bold** and `code`, see [docs](https://x.y) or https://z.com\n- item"
    assert clean_for_speech(text) == "Hi Bold and code, see docs or item"


def test_wav_and_chime_helpers():
    assert to_wav_bytes(_speech()).startswith(b"RIFF")
    audio, rate = chime()
    assert audio.dtype == np.int16 and rate == 22050


class FakeSTT:
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audio, sample_rate=16000):
        return self.texts.pop(0) if self.texts else ""


class FakeTTS:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)


def test_whisper_keyword_detector_returns_trailing_command():
    detector = WhisperKeywordDetector(FakeSTT(["Aureon, what time is it?"]), WAKE)
    results = [detector.process(f) for f in [_speech()] * 8 + [_silence()] * 8]
    assert "what time is it" in results


def test_voice_loop_conversation_with_follow_up(make_assistant):
    assistant = make_assistant(["It's noon.", "You're welcome."])
    stt = FakeSTT(["Thank you"])
    tts = FakeTTS()
    events = []
    frames = [_speech()] * 5 + [_silence()] * 14
    loop = VoiceLoop(
        assistant,
        FakeMic(frames),
        stt,
        tts,
        wake=None,
        follow_up_seconds=1.0,
        on_event=lambda e, d: events.append(e),
    )
    loop.conversation("what time is it")
    assert tts.spoken == ["It's noon.", "You're welcome."]
    assert events.count("reply") == 2


def test_voice_loop_goodbye_ends_conversation(make_assistant):
    tts = FakeTTS()
    loop = VoiceLoop(make_assistant(), FakeMic([]), FakeSTT([]), tts, wake=None)
    loop.conversation("goodbye Aureon")
    assert tts.spoken == ["Okay."]


def test_piper_voice_urls():
    model, config = piper_voice_urls("en_GB-alan-medium")
    assert model.endswith("/en/en_GB/alan/medium/en_GB-alan-medium.onnx")
    assert config == model + ".json"
    with pytest.raises(ValueError):
        piper_voice_urls("lessac")
