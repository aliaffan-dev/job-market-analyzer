"""Reading raw tabular files (CSV / Parquet) from disk or from uploaded bytes."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import pandas as pd

from jobscope.exceptions import DataValidationError
from jobscope.logging_setup import get_logger, log_event

logger = get_logger(__name__)

_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            return pd.read_csv(
                io.BytesIO(data),
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
                na_values=[""],
                on_bad_lines="error",
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError("The file is empty — no header row or data found.") from exc
        except (pd.errors.ParserError, csv.Error) as exc:
            raise DataValidationError(
                f"The CSV file is malformed and could not be parsed: {str(exc).splitlines()[0]}"
            ) from exc
    raise DataValidationError(f"Unsupported text encoding: {last_error}")


def read_table(source: Path | str | bytes, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet table.

    Args:
        source: a filesystem path, or raw bytes of an uploaded file.
        filename: original filename (required for bytes, used to pick the format).

    All CSV columns are read as strings; typing happens in the cleaning step so that bad
    values can be counted and reported instead of crashing the import.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path}")
        name = filename or path.name
        data = None
    else:
        if not filename:
            raise DataValidationError("A filename is required for uploaded data.")
        path, name, data = None, filename, source

    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix == "parquet":
        try:
            frame = pd.read_parquet(path if path is not None else io.BytesIO(data or b""))
        except Exception as exc:  # pyarrow raises several types for corrupt files
            raise DataValidationError(f"The Parquet file could not be read: {exc}") from exc
    elif suffix in ("csv", "txt"):
        raw = path.read_bytes() if path is not None else (data or b"")
        if not raw.strip():
            raise DataValidationError("The file is empty — no header row or data found.")
        frame = _read_csv_bytes(raw)
    else:
        raise DataValidationError(f"Unsupported file type '.{suffix}'. Use CSV or Parquet.")

    frame.columns = [str(c).strip() for c in frame.columns]
    log_event(logger, "table_read", file=name, rows=len(frame), columns=len(frame.columns))
    return frame
