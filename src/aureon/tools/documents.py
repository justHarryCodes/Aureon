"""Document analysis tools: read, question, compare and summarize documents and spreadsheets."""

from __future__ import annotations

import difflib
from pathlib import Path

from ..documents import DocumentError, describe_table, extract, read_table
from ..llm import LLMError, LLMProvider, Message
from ..memory.knowledge import chunk_text
from .base import Tool, ToolError, ToolResult, params
from .files import Workspace

SINGLE_PASS_CHARS = 24000
MAP_CHUNK_CHARS = 8000
MAX_MAP_CHUNKS = 40


def answer_from_document(llm: LLMProvider, text: str, question: str, title: str) -> str:
    """Answer a question over a long text: one pass if it fits, otherwise map-reduce."""
    if len(text) <= SINGLE_PASS_CHARS:
        return llm.chat(
            [
                Message(
                    "system",
                    "Answer using only the document. Quote page, sheet or section where you can. "
                    "Say plainly if the document doesn't say.",
                ),
                Message("user", f"Document: {title}\n\n{text}\n\nQuestion: {question}"),
            ],
            temperature=0.2,
            max_tokens=1200,
        )
    chunks = chunk_text(text, max_chars=MAP_CHUNK_CHARS, overlap=300)
    notes = []
    for index, chunk in enumerate(chunks[:MAX_MAP_CHUNKS], 1):
        note = llm.chat(
            [
                Message(
                    "system",
                    "From this part of a document, copy or summarize only what helps answer "
                    "the question, with page or section markers. Reply NONE if nothing helps.",
                ),
                Message("user", f"Question: {question}\n\nPart {index} of {len(chunks)}:\n{chunk}"),
            ],
            temperature=0.0,
            max_tokens=500,
            fast=True,
        )
        if note.strip() and note.strip().upper() != "NONE":
            notes.append(f"[Part {index}] {note.strip()}")
    skipped = len(chunks) - min(len(chunks), MAX_MAP_CHUNKS)
    tail = f"\n(The last {skipped} parts weren't read; the document is very long.)" if skipped else ""
    if not notes:
        return "The document doesn't seem to address that." + tail
    return (
        llm.chat(
            [
                Message(
                    "system",
                    "Answer the question from these notes taken across a long document. "
                    "Mention which parts the answer comes from.",
                ),
                Message("user", f"Document: {title}\nQuestion: {question}\n\nNotes:\n" + "\n\n".join(notes)),
            ],
            temperature=0.2,
            max_tokens=1200,
        )
        + tail
    )


def _write_docx(path: Path, content: str) -> None:
    try:
        import docx
    except ImportError as exc:
        raise ToolError("Writing Word files needs python-docx: pip install python-docx") from exc
    document = docx.Document()
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            level = min(len(stripped) - len(stripped.lstrip("#")), 4)
            document.add_heading(stripped.lstrip("#").strip(), level=level)
        elif stripped.startswith(("- ", "* ")):
            document.add_paragraph(stripped[2:], style="List Bullet")
        else:
            document.add_paragraph(stripped)
    document.save(str(path))


def _typed(cell):
    """Turn number-like strings into numbers so spreadsheets can add them up."""
    if isinstance(cell, str):
        text = cell.strip()
        try:
            return int(text) if text.lstrip("-").isdigit() else float(text) if text else text
        except ValueError:
            return cell
    return cell


def make_document_tools(workspace: Workspace, llm: LLMProvider) -> list[Tool]:
    def resolve(path: str) -> Path:
        return workspace.resolve(path)

    def load(path: str, max_chars: int | None = None):
        try:
            return extract(resolve(path), max_chars=max_chars)
        except DocumentError as exc:
            raise ToolError(str(exc)) from exc

    def read_document(path: str, max_chars: int = 12000, start: int = 0) -> ToolResult:
        doc = load(path)
        text = doc.text[start : start + max_chars]
        info = [f"{Path(doc.path).name} ({doc.kind}"]
        if doc.pages:
            info.append(f", {doc.pages} pages")
        if doc.sheets:
            info.append(f", sheets: {', '.join(doc.sheets)}")
        info.append(f", {len(doc.text)} characters)")
        if doc.meta.get("note"):
            info.append(f"\nNote: {doc.meta['note']}")
        more = len(doc.text) - (start + len(text))
        footer = (
            f"\n... {more} more characters (read again with start={start + len(text)})" if more > 0 else ""
        )
        return ToolResult(True, "".join(info) + "\n\n" + text + footer)

    def ask_document(path: str, question: str) -> ToolResult:
        doc = load(path)
        if not doc.text.strip():
            raise ToolError(doc.meta.get("note") or "That document has no readable text.")
        try:
            answer = answer_from_document(llm, doc.text, question, Path(doc.path).name)
        except LLMError as exc:
            raise ToolError(f"Couldn't reach the language model: {exc}") from exc
        return ToolResult(True, answer)

    def compare_documents(path_a: str, path_b: str, max_lines: int = 200) -> ToolResult:
        a, b = load(path_a), load(path_b)
        diff = list(
            difflib.unified_diff(
                a.text.splitlines(),
                b.text.splitlines(),
                Path(a.path).name,
                Path(b.path).name,
                lineterm="",
                n=1,
            )
        )
        ratio = difflib.SequenceMatcher(None, a.text, b.text).quick_ratio()
        head = f"Similarity about {ratio:.0%}. {len(diff)} diff lines."
        if len(diff) > max_lines:
            diff = diff[:max_lines] + [f"... {len(diff) - max_lines} more diff lines"]
        return ToolResult(True, head + "\n" + ("\n".join(diff) if diff else "The texts are the same."))

    def analyze_table(path: str, sheet: str = "", preview_rows: int = 5) -> ToolResult:
        try:
            header, rows, sheets = read_table(resolve(path), sheet or None)
        except DocumentError as exc:
            raise ToolError(str(exc)) from exc
        lines = []
        if sheets:
            lines.append(f"Sheets: {', '.join(sheets)}")
        lines.append(describe_table(header, rows))
        lines.append("First rows:")
        lines.extend(" | ".join(r) for r in [header, *rows[:preview_rows]])
        return ToolResult(True, "\n".join(lines))

    def write_document(path: str, content: str) -> ToolResult:
        p = resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".docx":
            _write_docx(p, content)
        elif p.suffix.lower() in {".md", ".txt", ".markdown", ""}:
            p.write_text(content, encoding="utf-8")
        else:
            raise ToolError("write_document makes .docx, .md or .txt files")
        return ToolResult(True, f"Saved {p}", files=[str(p)])

    def write_spreadsheet(path: str, rows: list, sheet: str = "Sheet1") -> ToolResult:
        p = resolve(path)
        if not all(isinstance(r, list) for r in rows):
            raise ToolError("rows must be a list of rows, each a list of cells")
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [[_typed(c) for c in r] for r in rows]
        if p.suffix.lower() == ".csv":
            import csv

            with p.open("w", newline="", encoding="utf-8-sig") as handle:
                csv.writer(handle).writerows(rows)
        elif p.suffix.lower() == ".xlsx":
            try:
                import openpyxl
            except ImportError as exc:
                raise ToolError("Writing Excel files needs openpyxl: pip install openpyxl") from exc
            book = openpyxl.Workbook()
            book.active.title = sheet[:31]
            for row in rows:
                book.active.append(row)
            book.save(str(p))
        else:
            raise ToolError("write_spreadsheet makes .xlsx or .csv files")
        return ToolResult(True, f"Saved {len(rows)} rows to {p}", files=[str(p)])

    def target(a: dict) -> str:
        return str(resolve(a.get("path") or a.get("path_a") or "."))

    def text_preview(a: dict) -> str:
        lines = a.get("content", "").splitlines()
        return "\n".join(lines[:30]) + (f"\n... {len(lines) - 30} more lines" if len(lines) > 30 else "")

    return [
        Tool(
            "read_document",
            "Read the text of a PDF, Word, Excel, PowerPoint, CSV or text file, with page and sheet markers.",
            read_document,
            params(
                ["path"],
                path=("string", "Document path"),
                max_chars=("integer", "Characters to return (default 12000)"),
                start=("integer", "Character offset to start from, for paging"),
            ),
            risk="read",
            category="documents",
            target=target,
        ),
        Tool(
            "ask_document",
            "Answer a question about a document of any length (reads all of it, citing pages or sections).",
            ask_document,
            params(
                ["path", "question"], path=("string", "Document path"), question=("string", "The question")
            ),
            risk="read",
            category="documents",
            target=target,
        ),
        Tool(
            "compare_documents",
            "Compare two documents and show what changed between them.",
            compare_documents,
            params(
                ["path_a", "path_b"],
                path_a=("string", "Older or first document"),
                path_b=("string", "Newer or second document"),
                max_lines=("integer", "Maximum diff lines (default 200)"),
            ),
            risk="read",
            category="documents",
            target=target,
        ),
        Tool(
            "analyze_table",
            "Summarize a spreadsheet or CSV: columns, counts, and min/max/mean/sum of number columns.",
            analyze_table,
            params(
                ["path"],
                path=("string", "Spreadsheet or CSV path"),
                sheet=("string", "Sheet name (default: the first)"),
                preview_rows=("integer", "How many rows to show (default 5)"),
            ),
            risk="read",
            category="documents",
            target=target,
        ),
        Tool(
            "write_document",
            "Save text as a Word (.docx), Markdown or text file. In .docx, lines starting with # become "
            "headings "
            "and lines starting with - become bullets.",
            write_document,
            params(["path", "content"], path=("string", "File to create"), content=("string", "The text")),
            risk="write",
            category="documents",
            target=target,
            preview=text_preview,
        ),
        Tool(
            "write_spreadsheet",
            "Save rows as an Excel (.xlsx) or CSV file. The first row is usually the header.",
            write_spreadsheet,
            params(
                ["path", "rows"],
                path=("string", "File to create"),
                rows=(
                    "array",
                    "List of rows; each row is a list of cells",
                    {"items": {"type": "array", "items": {"type": "string"}}},
                ),
                sheet=("string", "Sheet name for .xlsx"),
            ),
            risk="write",
            category="documents",
            target=target,
            preview=lambda a: (
                f"{len(a.get('rows', []))} rows; first: {a.get('rows', [[]])[0] if a.get('rows') else []}"
            ),
        ),
    ]
