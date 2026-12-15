"""In-memory resume text extraction (PDF, DOCX, TXT).

Privacy guarantees (enforced by design, covered by tests):
* Uploaded bytes are processed in memory only (``io.BytesIO``); nothing is written to disk.
* Neither the file contents nor the extracted text are logged — only sizes and counts.
* The caller (UI) keeps only the extracted *skill ids*, never the resume text, in session state.
"""

from __future__ import annotations

import io
import logging

from jobscope.exceptions import ResumeParseError
from jobscope.logging_setup import get_logger, log_event

logger = get_logger(__name__)

SUPPORTED_TYPES = ("pdf", "docx", "txt")
MAX_TEXT_CHARS = 200_000  # resumes are short; protects against pathological inputs


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        return text
    raise ResumeParseError(
        "Could not decode the text file."
    )  # pragma: no cover - latin-1 never fails


def _pdf_text(data: bytes, max_chars: int = MAX_TEXT_CHARS) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ResumeParseError("PDF support is not installed (pypdf).") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ResumeParseError(
                "This PDF is password-protected. Please upload an unlocked copy."
            )
        parts: list[str] = []
        total = 0
        for page in reader.pages:
            chunk = page.extract_text() or ""
            if chunk:
                parts.append(chunk[: max_chars - total])
                total += len(parts[-1])
                if total >= max_chars:
                    break
        return "\n".join(parts)[:max_chars]
    except ResumeParseError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise ResumeParseError("The PDF could not be read. It may be corrupted.") from exc


def _docx_text(data: bytes, max_chars: int = MAX_TEXT_CHARS) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ResumeParseError("DOCX support is not installed (python-docx).") from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types for bad files
        raise ResumeParseError("The DOCX file could not be read. It may be corrupted.") from exc
    parts: list[str] = []
    total = 0
    for p in document.paragraphs:
        if p.text:
            parts.append(p.text[: max_chars - total])
            total += len(parts[-1])
            if total >= max_chars:
                return "\n".join(parts)[:max_chars]
    for table in document.tables:
        for row in table.rows:
            line = " | ".join(cell.text for cell in row.cells)
            if line:
                parts.append(line[: max_chars - total])
                total += len(parts[-1])
                if total >= max_chars:
                    return "\n".join(parts)[:max_chars]
    return "\n".join(parts)[:max_chars]


def extract_resume_text(filename: str, data: bytes, max_mb: float = 5.0) -> str:
    """Extract plain text from an uploaded resume held in memory.

    Raises:
        ResumeParseError: unsupported type, oversize file, empty or unreadable document.
    """
    ext = _extension(filename)
    if ext not in SUPPORTED_TYPES:
        raise ResumeParseError(
            f"Unsupported file type '.{ext or '?'}'. Please upload a PDF, DOCX or TXT file."
        )
    if not data:
        raise ResumeParseError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise ResumeParseError(f"The file is larger than {max_mb:g} MB.")

    if ext == "pdf":
        text = _pdf_text(data, MAX_TEXT_CHARS)
    elif ext == "docx":
        text = _docx_text(data, MAX_TEXT_CHARS)
    else:
        text = _decode_text(data)

    text = text[:MAX_TEXT_CHARS]
    if not text.strip():
        raise ResumeParseError(
            "No text could be extracted. Scanned (image-only) PDFs are not supported — "
            "try a text-based PDF/DOCX or paste your skills instead."
        )
    log_event(
        logger,
        "resume_text_extracted",
        logging.INFO,
        file_type=ext,
        bytes=len(data),
        chars=len(text),
    )
    return text
