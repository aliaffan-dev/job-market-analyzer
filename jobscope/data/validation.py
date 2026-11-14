"""Pre-cleaning validation of raw input frames.

Validation is *strict* about things that make an import meaningless (no rows, no title column,
all titles empty) and *lenient but reporting* about row-level problems, which are counted by
the cleaning step and surfaced in the data-quality report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from jobscope.exceptions import DataValidationError

NUMERIC_COLUMNS = ("salary_min", "salary_max", "salary_amount")


@dataclass
class ValidationReport:
    """Non-fatal findings from validating a standard input frame."""

    rows: int
    warnings: list[str] = field(default_factory=list)
    non_numeric_salary_values: dict[str, int] = field(default_factory=dict)
    unparseable_dates: int = 0


def validate_raw_frame(frame: pd.DataFrame) -> None:
    """Fatal checks on the raw frame (before adapting)."""
    if frame is None or frame.shape[1] == 0:
        raise DataValidationError("The file has no columns.")
    if frame.empty:
        raise DataValidationError("The file has a header row but no data rows.")
    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        raise DataValidationError(f"Duplicate column names: {', '.join(map(str, duplicated))}")


def validate_standard_frame(frame: pd.DataFrame) -> ValidationReport:
    """Validate an adapted frame. Raises on fatal problems, returns non-fatal findings."""
    report = ValidationReport(rows=len(frame))
    titles = frame["title"].astype("string").str.strip()
    if titles.isna().all() or titles.eq("").all():
        raise DataValidationError("Every job title is empty — nothing to import.")

    for col in NUMERIC_COLUMNS:
        values = frame[col]
        present = values.notna() & values.astype("string").str.strip().ne("")
        numeric = pd.to_numeric(
            values.astype("string").str.replace(r"[,$€£\s]", "", regex=True), errors="coerce"
        )
        bad = int((present & numeric.isna()).sum())
        if bad:
            report.non_numeric_salary_values[col] = bad
            report.warnings.append(f"{bad:,} non-numeric value(s) in '{col}' were treated as missing.")

    dates = frame["posted_date"]
    present_dates = dates.notna() & dates.astype("string").str.strip().ne("")
    if present_dates.any():
        parsed = pd.to_datetime(dates.where(present_dates), errors="coerce", format="mixed")
        report.unparseable_dates = int((present_dates & parsed.isna()).sum())
        if report.unparseable_dates:
            report.warnings.append(
                f"{report.unparseable_dates:,} posting date(s) could not be parsed and were set to missing."
            )
    return report
