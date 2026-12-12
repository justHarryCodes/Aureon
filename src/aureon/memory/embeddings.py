"""Text embeddings for semantic search. Everything here is free and runs locally."""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9']+")


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a (len(texts), dim) float32 array of unit-length vectors."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashEmbedder(Embedder):
    """Feature-hashing embedder: no downloads, deterministic, keyword-level quality.

    Used for tests and as a fallback when fastembed isn't installed.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return index, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = _WORD.findall(text.lower())
            tokens = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
            for token in tokens:
                index, sign = self._bucket(token)
                matrix[row, index] += sign
        return _normalize(matrix)


class FastEmbedEmbedder(Embedder):
    """Local ONNX sentence embeddings via fastembed (downloads a small model once)."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.name = f"fastembed:{model_name}"
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


def make_embedder(backend: str, model_name: str = "", cache_dir: str | None = None) -> Embedder:
    if backend == "fastembed":
        try:
            return FastEmbedEmbedder(model_name or "BAAI/bge-small-en-v1.5", cache_dir)
        except Exception as exc:  # missing package, no network on first run, etc.
            log.warning("fastembed unavailable (%s); using keyword hashing instead", exc)
    return HashEmbedder()
