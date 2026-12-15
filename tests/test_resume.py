"""Resume text extraction (in-memory, privacy-conscious)."""

from __future__ import annotations

import builtins
import io
import logging

import docx
import pytest

from jobscope.exceptions import ResumeParseError
from jobscope.nlp.resume import extract_resume_text

RESUME = "SYNTHETIC RESUME\nSkills: Python, R, SQL, Tableau\n"


def _minimal_pdf(text: str) -> bytes:
    """Build a tiny valid single-page PDF containing ``text`` (no external libraries)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()


def _docx_bytes(text: str) -> bytes:
    document = docx.Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Docker"
    table.rows[0].cells[1].text = "Kubernetes"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_txt(extractor):
    text = extract_resume_text("cv.txt", RESUME.encode("utf-8"))
    assert {"python", "r", "sql", "tableau"} <= set(extractor.extract_ids(text))


def test_docx_includes_tables(extractor):
    text = extract_resume_text("cv.DOCX", _docx_bytes(RESUME))
    assert {"python", "docker", "kubernetes"} <= set(extractor.extract_ids(text))


def test_pdf(extractor):
    text = extract_resume_text("cv.pdf", _minimal_pdf("Skills: Python, SQL, Tableau"))
    assert {"python", "sql", "tableau"} <= set(extractor.extract_ids(text))


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("cv.exe", b"MZ", "Unsupported file type"),
        ("cv", b"hello", "Unsupported file type"),
        ("cv.txt", b"", "empty"),
        ("cv.txt", b"   \n  ", "No text could be extracted"),
        ("cv.pdf", b"%PDF-1.4 garbage", "could not be read"),
        ("cv.docx", b"not a zip", "could not be read"),
    ],
)
def test_bad_inputs(name, data, message):
    with pytest.raises(ResumeParseError, match=message):
        extract_resume_text(name, data)


def test_size_limit():
    with pytest.raises(ResumeParseError, match="larger than"):
        extract_resume_text("cv.txt", b"a" * (1024 * 1024 + 1), max_mb=1)


def test_no_files_written_and_text_not_logged(monkeypatch, caplog):
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"resume processing attempted to write a file: {file}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    secret = "Confidential Person, 1 Secret Street, Python"
    logger = logging.getLogger("jobscope")
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.DEBUG, logger="jobscope"):
        extract_resume_text("cv.txt", secret.encode())
        extract_resume_text("cv.docx", _docx_bytes(secret))
    assert "Secret Street" not in caplog.text
    assert "resume_text_extracted" in caplog.text


def test_bounded_pdf_and_docx_extraction(monkeypatch):
    from jobscope.nlp import resume

    monkeypatch.setattr(resume, "MAX_TEXT_CHARS", 30)

    # Multi-paragraph + table DOCX whose total length far exceeds 30 chars.
    long_docx = _docx_bytes("Python SQL Tableau\n" + ("ExtraSkill " * 20))
    doc_text = extract_resume_text("long.docx", long_docx)
    assert len(doc_text) <= 30
    assert doc_text.startswith("Python SQL Tableau")

    # Multi-page PDF: only the first page(s) up to MAX_TEXT_CHARS should be extracted.
    pdf_bytes = _minimal_pdf("Page1 Python SQL " + ("X" * 40))
    pdf_text = extract_resume_text("long.pdf", pdf_bytes)
    assert len(pdf_text) <= 30
    assert pdf_text.startswith("Page1 Python SQL")
