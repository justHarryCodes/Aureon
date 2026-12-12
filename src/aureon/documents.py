"""Read PDF, Word, Excel, PowerPoint, CSV and text files into structured text.

All free libraries: pypdf, python-docx, openpyxl and (optionally) python-pptx.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

OFFICE_SUFFIXES = {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".csv", ".tsv"}
MAX_SHEET_ROWS = 2000


class DocumentError(RuntimeError):
    pass


@dataclass
class Extracted:
    path: str
    kind: str
    text: str
    pages: int | None = None
    sheets: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def _need(module: str, package: str):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise DocumentError(f"Reading this file needs {package}: pip install {package}") from exc


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("\n", " ").strip()


def read_table(path: Path, sheet: str | None = None) -> tuple[list[str], list[list[str]], list[str]]:
    """Return (header, rows, sheet names) from a CSV/TSV or Excel sheet."""
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        dialect: str | type[csv.Dialect] = "excel-tab" if suffix == ".tsv" else "excel"
        if suffix == ".csv" and text:
            try:
                dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
            except csv.Error:
                pass
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO(text), dialect)]
        sheets: list[str] = []
    elif suffix in {".xlsx", ".xlsm"}:
        openpyxl = _need("openpyxl", "openpyxl")
        book = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        sheets = list(book.sheetnames)
        name = sheet or sheets[0]
        if name not in sheets:
            raise DocumentError(f"No sheet called {name}. Sheets: {', '.join(sheets)}")
        rows = []
        for row in book[name].iter_rows(values_only=True):
            rows.append([_cell(v) for v in row])
            if len(rows) > MAX_SHEET_ROWS:
                break
        book.close()
    else:
        raise DocumentError("Tables can be read from .csv, .tsv, .xlsx or .xlsm files")
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return [], [], sheets
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    return rows[0], rows[1:], sheets


def extract(path: str | Path, max_chars: int | None = None) -> Extracted:
    p = Path(path)
    if not p.is_file():
        raise DocumentError(f"{p} doesn't exist")
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        pypdf = _need("pypdf", "pypdf")
        reader = pypdf.PdfReader(str(p))
        parts = [f"--- Page {i} ---\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages, 1)]
        meta = {k.strip("/"): str(v) for k, v in (reader.metadata or {}).items()} if reader.metadata else {}
        result = Extracted(str(p), "pdf", "\n\n".join(parts), pages=len(reader.pages), meta=meta)
        if not result.text.replace("--- Page", "").strip(" -0123456789\n"):
            result.meta["note"] = "No text found; this may be a scanned PDF that needs OCR."
    elif suffix == ".docx":
        docx = _need("docx", "python-docx")
        document = docx.Document(str(p))
        lines = []
        for para in document.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style.startswith("heading"):
                level = "".join(ch for ch in style if ch.isdigit()) or "1"
                lines.append("#" * int(level) + " " + text)
            elif style.startswith("list"):
                lines.append("- " + text)
            else:
                lines.append(text)
        for number, table in enumerate(document.tables, 1):
            lines.append(f"--- Table {number} ---")
            for row in table.rows:
                lines.append(" | ".join(_cell(c.text) for c in row.cells))
        props = document.core_properties
        meta = {"title": props.title or "", "author": props.author or ""}
        result = Extracted(str(p), "docx", "\n".join(lines), meta=meta)
    elif suffix in {".xlsx", ".xlsm"}:
        openpyxl = _need("openpyxl", "openpyxl")
        book = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
        sheets = list(book.sheetnames)
        book.close()
        parts = []
        for name in sheets:
            header, rows, _ = read_table(p, name)
            parts.append(f"--- Sheet {name} ({len(rows)} rows) ---")
            for row in [header, *rows][:500]:
                parts.append(" | ".join(row))
        result = Extracted(str(p), "xlsx", "\n".join(parts), sheets=sheets)
    elif suffix == ".pptx":
        pptx = _need("pptx", "python-pptx")
        deck = pptx.Presentation(str(p))
        parts = []
        for number, slide in enumerate(deck.slides, 1):
            texts = [shape.text_frame.text.strip() for shape in slide.shapes if shape.has_text_frame]
            parts.append(f"--- Slide {number} ---\n" + "\n".join(t for t in texts if t))
        result = Extracted(str(p), "pptx", "\n\n".join(parts), pages=len(deck.slides))
    elif suffix in {".csv", ".tsv"}:
        header, rows, _ = read_table(p)
        lines = [" | ".join(r) for r in [header, *rows][:1000]]
        result = Extracted(
            str(p), suffix[1:], "\n".join(lines), meta={"rows": len(rows), "columns": len(header)}
        )
    else:
        data = p.read_bytes()
        if b"\x00" in data[:4096]:
            raise DocumentError(f"{p.name} is a binary file type Aureon can't read")
        result = Extracted(str(p), suffix.lstrip(".") or "text", data.decode("utf-8", errors="replace"))
    if max_chars and len(result.text) > max_chars:
        result.meta["truncated_from"] = len(result.text)
        result.text = result.text[:max_chars]
    return result


def _number(value: str) -> float | None:
    cleaned = (
        value.replace(",", "").replace("₦", "").replace("$", "").replace("£", "").replace("€", "").strip()
    )
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    try:
        return float(cleaned)
    except ValueError:
        return None


def describe_table(header: list[str], rows: list[list[str]]) -> str:
    """Column-by-column summary: filled cells, and numbers' min/max/mean/sum or common values."""
    lines = [f"{len(rows)} rows, {len(header)} columns"]
    for index, name in enumerate(header):
        values = [r[index] for r in rows if index < len(r) and r[index] != ""]
        numbers = [n for n in (_number(v) for v in values) if n is not None]
        label = name or f"column {index + 1}"
        if values and len(numbers) >= 0.8 * len(values):
            total = sum(numbers)
            lines.append(
                f"- {label}: {len(values)} values, min {min(numbers):g}, max {max(numbers):g}, "
                f"mean {total / len(numbers):.4g}, sum {total:.6g}"
            )
        else:
            counts: dict[str, int] = {}
            for v in values:
                counts[v] = counts.get(v, 0) + 1
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
            common = ", ".join(f"{v[:30]} ({c})" for v, c in top)
            lines.append(f"- {label}: {len(values)} values, {len(counts)} different. Most common: {common}")
    return "\n".join(lines)
