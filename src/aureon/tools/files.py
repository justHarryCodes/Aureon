"""File tools: read, list, search, and (with your approval) write and edit."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
from pathlib import Path

from .base import Tool, ToolError, ToolResult, params

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
}
MAX_READ_BYTES = 2_000_000


class Workspace:
    """Resolves paths. Relative paths are taken from your main workspace folder."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def resolve(self, path: str) -> Path:
        candidate = Path(os.path.expandvars(str(path).strip().strip('"'))).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        return candidate.resolve()

    def show(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


def _read_text(path: Path) -> str:
    if not path.exists():
        raise ToolError(f"{path} doesn't exist")
    if path.is_dir():
        raise ToolError(f"{path} is a folder; use list_directory")
    if path.stat().st_size > MAX_READ_BYTES:
        raise ToolError(f"{path.name} is too big to read as text ({path.stat().st_size // 1024} KB)")
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        raise ToolError(f"{path.name} looks like a binary file. For PDF, Word or Excel use read_document.")
    return data.decode("utf-8", errors="replace")


def _split_newlines(text: str) -> tuple[str, str]:
    """Return the text with plain \\n line endings, and the ending the file used."""
    if "\r\n" in text:
        return text.replace("\r\n", "\n"), "\r\n"
    return text, "\n"


def _write_text(path: Path, text: str, newline: str = "\n") -> None:
    """Write exactly these characters, with the given line ending (no Windows translation)."""
    if newline != "\n":
        text = text.replace("\r\n", "\n").replace("\n", newline)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _diff(old: str, new: str, name: str, limit: int = 60) -> str:
    lines = list(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), f"{name} (now)", f"{name} (after)", lineterm=""
        )
    )
    if not lines:
        return "(no change)"
    if len(lines) > limit:
        lines = lines[:limit] + [f"... {len(lines) - limit} more diff lines"]
    return "\n".join(lines)


def make_file_tools(workspace: Workspace) -> list[Tool]:
    def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> ToolResult:
        p = workspace.resolve(path)
        lines = _read_text(p).splitlines()
        start = max(start_line, 1)
        chunk = lines[start - 1 : start - 1 + max(1, min(max_lines, 2000))]
        numbered = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(chunk, start))
        more = len(lines) - (start - 1 + len(chunk))
        footer = (
            f"\n... {more} more lines (read again with start_line={start + len(chunk)})" if more > 0 else ""
        )
        return ToolResult(True, f"{workspace.show(p)} ({len(lines)} lines)\n{numbered}{footer}")

    def list_directory(path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
        p = workspace.resolve(path)
        if not p.is_dir():
            raise ToolError(f"{p} is not a folder")
        entries = []
        iterator = p.rglob(pattern) if recursive else p.glob(pattern)
        for item in iterator:
            if any(part in SKIP_DIRS for part in item.relative_to(p).parts):
                continue
            rel = item.relative_to(p)
            entries.append(f"{rel}/" if item.is_dir() else f"{rel}  ({item.stat().st_size} bytes)")
            if len(entries) >= 300:
                entries.append("... more entries not shown")
                break
        return f"{p}\n" + ("\n".join(sorted(entries)) if entries else "(empty)")

    def search_files(
        query: str, path: str = ".", glob: str = "*", regex: bool = False, max_results: int = 50
    ) -> str:
        root = workspace.resolve(path)
        try:
            pattern = re.compile(query if regex else re.escape(query), re.IGNORECASE)
        except re.error as exc:
            raise ToolError(f"Bad regular expression: {exc}") from exc
        files = [root] if root.is_file() else root.rglob("*")
        hits: list[str] = []
        for file in files:
            if not file.is_file() or not fnmatch.fnmatch(file.name, glob):
                continue
            if any(part in SKIP_DIRS for part in file.parts):
                continue
            try:
                if file.stat().st_size > MAX_READ_BYTES:
                    continue
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{workspace.show(file)}:{number}: {line.strip()[:200]}")
                    if len(hits) >= max_results:
                        return "\n".join(hits) + "\n... more matches not shown"
        return "\n".join(hits) if hits else f"No matches for {query!r}"

    def write_file(path: str, content: str, overwrite: bool = True) -> ToolResult:
        p = workspace.resolve(path)
        if p.exists() and not overwrite:
            raise ToolError(f"{p} already exists")
        p.parent.mkdir(parents=True, exist_ok=True)
        # Keep Windows line endings if the file already had them.
        try:
            newline = _split_newlines(_read_text(p))[1] if p.is_file() else "\n"
        except ToolError:  # replacing a binary or huge file
            newline = "\n"
        _write_text(p, content, newline)
        return ToolResult(True, f"Wrote {len(content)} characters to {p}", files=[str(p)])

    def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> ToolResult:
        p = workspace.resolve(path)
        text, newline = _split_newlines(_read_text(p))
        old_text, new_text = old_text.replace("\r\n", "\n"), new_text.replace("\r\n", "\n")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text wasn't found. Read the file again and copy the text exactly.")
        if count > 1 and not replace_all:
            raise ToolError(
                f"old_text appears {count} times. Include more surrounding lines, or set replace_all."
            )
        updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        _write_text(p, updated, newline)
        return ToolResult(True, f"Edited {p} ({count if replace_all else 1} change)", files=[str(p)])

    def make_directory(path: str) -> str:
        p = workspace.resolve(path)
        p.mkdir(parents=True, exist_ok=True)
        return f"Folder ready: {p}"

    def write_preview(args: dict) -> str:
        p = workspace.resolve(args["path"])
        old = _split_newlines(_read_text(p))[0] if p.is_file() else ""
        return _diff(old, args.get("content", "").replace("\r\n", "\n"), p.name)

    def edit_preview(args: dict) -> str:
        p = workspace.resolve(args["path"])
        old = _split_newlines(_read_text(p))[0]
        before, after = args["old_text"].replace("\r\n", "\n"), args["new_text"].replace("\r\n", "\n")
        new = old.replace(before, after) if args.get("replace_all") else old.replace(before, after, 1)
        return _diff(old, new, p.name)

    def target(args: dict) -> str:
        return str(workspace.resolve(args.get("path", ".")))

    return [
        Tool(
            "read_file",
            "Read a text or code file with line numbers. Use start_line to page through long files.",
            read_file,
            params(
                ["path"],
                path=("string", "File path, absolute or relative to the workspace"),
                start_line=("integer", "First line to read (default 1)"),
                max_lines=("integer", "How many lines (default 400)"),
            ),
            risk="read",
            category="files",
            target=target,
        ),
        Tool(
            "list_directory",
            "List the files and folders in a folder.",
            list_directory,
            params(
                [],
                path=("string", "Folder (default: the workspace)"),
                pattern=("string", "Glob such as *.py (default *)"),
                recursive=("boolean", "Include subfolders"),
            ),
            risk="read",
            category="files",
            target=target,
        ),
        Tool(
            "search_files",
            "Search inside files for text (like grep). Returns file:line: matches.",
            search_files,
            params(
                ["query"],
                query=("string", "Text or regular expression to find"),
                path=("string", "Folder or file to search (default: the workspace)"),
                glob=("string", "Only files whose name matches, e.g. *.py"),
                regex=("boolean", "Treat query as a regular expression"),
                max_results=("integer", "Maximum matches (default 50)"),
            ),
            risk="read",
            category="files",
            target=target,
        ),
        Tool(
            "write_file",
            "Create or overwrite a file with the given content.",
            write_file,
            params(
                ["path", "content"],
                path=("string", "File path"),
                content=("string", "The full new content"),
                overwrite=("boolean", "Replace an existing file (default true)"),
            ),
            risk="write",
            category="files",
            target=target,
            preview=write_preview,
        ),
        Tool(
            "edit_file",
            "Change part of a file by replacing old_text with new_text. old_text must match exactly.",
            edit_file,
            params(
                ["path", "old_text", "new_text"],
                path=("string", "File path"),
                old_text=("string", "Exact text to replace, with enough context to be unique"),
                new_text=("string", "Replacement text"),
                replace_all=("boolean", "Replace every occurrence"),
            ),
            risk="write",
            category="files",
            target=target,
            preview=edit_preview,
        ),
        Tool(
            "make_directory",
            "Create a folder (and any missing parent folders).",
            make_directory,
            params(["path"], path=("string", "Folder path")),
            risk="write",
            category="files",
            target=target,
        ),
    ]
