"""Turn your notes, documents and code into searchable knowledge."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from .store import ChunkHit, MemoryStore

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".csv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".cs",
    ".go",
    ".rs",
    ".sql",
    ".sh",
    ".ps1",
    ".bat",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and line boundaries."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            for separator in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(separator)
                if cut > max_chars // 2:
                    end = start + cut + len(separator)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to read PDFs: pip install pypdf") from exc
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


@dataclass
class IngestResult:
    added: list[str]
    skipped: list[str]
    failed: list[str]


class KnowledgeBase:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def add_text(self, text: str, title: str, project: str | None = None, path: str = "") -> int:
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        existing = self.store.find_document(sha, project)
        if existing is not None:
            return existing
        return self.store.add_document(path or title, title, project, sha, chunk_text(text))

    def ingest_path(self, path: str | Path, project: str | None = None) -> IngestResult:
        """Add a file, or every supported file in a folder, to the knowledge base."""
        root = Path(path).expanduser()
        result = IngestResult([], [], [])
        if not root.exists():
            result.failed.append(f"{root} (not found)")
            return result
        files = (
            [root]
            if root.is_file()
            else sorted(
                p for p in root.rglob("*") if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
            )
        )
        for file in files:
            suffix = file.suffix.lower()
            if suffix not in TEXT_SUFFIXES and suffix != ".pdf":
                result.skipped.append(str(file))
                continue
            try:
                text = read_document(file)
            except Exception as exc:
                log.warning("Could not read %s: %s", file, exc)
                result.failed.append(f"{file} ({exc})")
                continue
            if not text.strip():
                result.skipped.append(str(file))
                continue
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if self.store.find_document(sha, project) is not None:
                result.skipped.append(str(file))
                continue
            self.store.add_document(str(file), file.name, project, sha, chunk_text(text))
            result.added.append(str(file))
        return result

    def search(self, query: str, project: str | None = None, k: int = 4) -> list[ChunkHit]:
        return self.store.search_chunks(query, project=project, k=k)
