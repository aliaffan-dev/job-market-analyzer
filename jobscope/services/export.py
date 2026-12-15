"""CSV export helpers."""

from __future__ import annotations

import io
import re
from datetime import UTC, datetime

import pandas as pd

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralize_formula(value: object) -> object:
    if isinstance(value, str) and value.lstrip().startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV (with BOM so Excel opens it correctly).

    String cells starting with formula triggers (``=``, ``+``, ``-``, ``@``, tab, CR)
    are prefixed with a single quote to prevent spreadsheet formula injection. Numeric
    columns are left untouched. Caveats (e.g. "salaries are reported USD only") are shown
    next to the download button rather than embedded as comment lines, which break many
    CSV readers.
    """
    safe = frame.copy()
    for col in safe.columns:
        series = safe[col]
        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            safe[col] = series.map(_neutralize_formula, na_action="ignore")
    buffer = io.StringIO()
    safe.to_csv(buffer, index=False)
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def export_filename(prefix: str) -> str:
    """Safe, timestamped filename such as ``jobscope_salary_by_role_20261114-0215.csv``."""
    slug = re.sub(r"[^a-z0-9]+", "_", prefix.lower()).strip("_") or "export"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    return f"jobscope_{slug}_{stamp}.csv"
