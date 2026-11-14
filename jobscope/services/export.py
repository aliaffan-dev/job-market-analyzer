"""CSV export helpers."""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone

import pandas as pd


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV (with BOM so Excel opens it correctly).

    Caveats (e.g. "salaries are reported USD only") are shown next to the download button
    rather than embedded as comment lines, which break many CSV readers.
    """
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def export_filename(prefix: str) -> str:
    """Safe, timestamped filename such as ``jobscope_salary_by_role_20261114-0215.csv``."""
    slug = re.sub(r"[^a-z0-9]+", "_", prefix.lower()).strip("_") or "export"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    return f"jobscope_{slug}_{stamp}.csv"
