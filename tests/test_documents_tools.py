import pytest

from aureon.documents import describe_table, extract
from aureon.memory import KnowledgeBase
from aureon.tools.documents import answer_from_document, make_document_tools
from aureon.tools.files import Workspace
from tests.conftest import FakeLLM
from tests.helpers import runner

docx = pytest.importorskip("docx")
openpyxl = pytest.importorskip("openpyxl")
pytest.importorskip("pypdf")


def make_pdf(path, text):
    """Write a tiny one-page PDF with real text, built by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "ws").mkdir()
    return Workspace(tmp_path / "ws")


def _docx(path):
    document = docx.Document()
    document.add_heading("Budget plan", level=1)
    document.add_paragraph("We spend 200 on rent.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Cost"
    table.cell(1, 0).text, table.cell(1, 1).text = "Rent", "200"
    document.save(str(path))


def test_extract_docx_xlsx_csv_and_pdf(ws):
    _docx(ws.root / "plan.docx")
    text = extract(ws.root / "plan.docx").text
    assert "# Budget plan" in text and "Rent | 200" in text

    book = openpyxl.Workbook()
    book.active.title = "Costs"
    book.active.append(["Item", "Cost"])
    book.active.append(["Rent", 200])
    book.save(str(ws.root / "costs.xlsx"))
    sheet = extract(ws.root / "costs.xlsx")
    assert sheet.sheets == ["Costs"] and "Rent | 200" in sheet.text

    (ws.root / "people.csv").write_text("name,age\nAda,36\nAlan,41\n")
    assert extract(ws.root / "people.csv").meta == {"rows": 2, "columns": 2}

    make_pdf(ws.root / "note.pdf", "Hello from a PDF")
    pdf = extract(ws.root / "note.pdf")
    assert pdf.pages == 1 and "Hello from a PDF" in pdf.text


def test_describe_table_summarises_numbers_and_text():
    summary = describe_table(["name", "age"], [["Ada", "36"], ["Alan", "41"], ["Ada", "30"]])
    assert "min 30, max 41" in summary and "Ada (2)" in summary


def test_document_tools_round_trip(ws):
    llm = FakeLLM(["The rent is 200."])
    run = runner(make_document_tools(ws, llm))
    assert run("write_document", path="out/report.docx", content="# Title\n- point one\nBody text").ok
    read = run("read_document", path="out/report.docx")
    assert read.ok and "# Title" in read.output and "- point one" in read.output

    saved = run(
        "write_spreadsheet", path="out/t.xlsx", rows=[["Item", "Cost"], ["Rent", "200"], ["Food", "50.5"]]
    )
    assert saved.ok
    cell = openpyxl.load_workbook(ws.root / "out" / "t.xlsx").active["B2"].value
    assert cell == 200  # numbers stay numbers
    assert "sum 250.5" in run("analyze_table", path="out/t.xlsx").output

    assert not run("write_spreadsheet", path="out/t.pdf", rows=[["a"]]).ok
    assert run("ask_document", path="out/report.docx", question="rent?").output == "The rent is 200."


def test_compare_documents(ws):
    (ws.root / "a.txt").write_text("one\ntwo\nthree\n")
    (ws.root / "b.txt").write_text("one\n2\nthree\n")
    out = runner(make_document_tools(ws, FakeLLM()))(
        "compare_documents", path_a="a.txt", path_b="b.txt"
    ).output
    assert "-two" in out and "+2" in out


def test_long_documents_use_map_reduce():
    llm = FakeLLM(["Final answer"], fast_reply="Rent is 200 [page 3]")
    text = "filler words here. " * 3000
    assert answer_from_document(llm, text, "rent?", "big.pdf") == "Final answer"
    fast_calls = [c for c in llm.calls if "Part " in c[-1].content]
    assert len(fast_calls) > 1
    assert "[Part 1] Rent is 200" in llm.calls[-1][-1].content


def test_long_document_with_nothing_relevant():
    llm = FakeLLM(["unused"], fast_reply="NONE")
    assert "doesn't seem" in answer_from_document(llm, "x " * 20000, "rent?", "big.pdf")


def test_knowledge_base_ingests_word_files(store, ws):
    _docx(ws.root / "plan.docx")
    kb = KnowledgeBase(store)
    assert kb.ingest_path(ws.root / "plan.docx").added
    assert any("rent" in hit.content.lower() for hit in kb.search("how much is rent"))
