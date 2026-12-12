"""Voice: microphone, wake word, speech-to-text, text-to-speech and the conversation loop.

Heavy audio libraries are imported lazily so the rest of Aureon works without them.
"""

from .wakeword import matches_wake_phrase

__all__ = ["matches_wake_phrase"]
