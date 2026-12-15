"""Schema detection and conversion of raw frames to the standard input frame."""

from __future__ import annotations

import re

import pandas as pd

from jobscope.data.schema import (
    DATA_JOBS_SIGNATURE,
    GENERIC_ALIASES,
    REQUIRED_COLUMNS,
    STANDARD_COLUMNS,
)
from jobscope.exceptions import DataValidationError

DATA_JOBS = "data_jobs"
GENERIC = "generic"


def _norm_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def detect_format(frame: pd.DataFrame) -> str:
    """Return ``"data_jobs"`` or ``"generic"`` based on the column names."""
    if DATA_JOBS_SIGNATURE.issubset(set(frame.columns)):
        return DATA_JOBS
    return GENERIC


def adapt_data_jobs(frame: pd.DataFrame) -> pd.DataFrame:
    """Map the ``lukebarousse/data_jobs`` schema onto the standard input frame.

    The source provides averages (``salary_year_avg`` / ``salary_hour_avg``) and a
    ``salary_rate`` column; we keep the figure that corresponds to the stated rate.
    """
    raw_rate = frame["salary_rate"].astype("string").str.strip().str.lower()
    rate = raw_rate.mask(raw_rate.isin(["", "nan", "none", "null", "n/a", "na"]))
    year_avg = pd.to_numeric(frame["salary_year_avg"], errors="coerce")
    hour_col = frame.get("salary_hour_avg")
    hour_avg = (
        pd.to_numeric(hour_col, errors="coerce")
        if hour_col is not None
        else pd.Series(float("nan"), index=frame.index)
    )
    amount = year_avg.where(rate.eq("year"))
    amount = amount.fillna(hour_avg.where(rate.eq("hour")))
    # Rows where the stated rate is missing but salary_year_avg is filled: keep the
    # annual figure (the source only computes year/hour averages).
    missing_rate = rate.isna()
    amount = amount.fillna(year_avg.where(missing_rate))
    rate = rate.mask(missing_rate & year_avg.notna(), "year")

    out = pd.DataFrame(
        {
            "job_id": pd.NA,
            "title": frame["job_title"],
            "role": frame["job_title_short"],
            "company": frame.get("company_name"),
            "location": frame.get("job_location"),
            "country": frame.get("job_country"),
            "is_remote": frame.get("job_work_from_home"),
            "employment_type": frame.get("job_schedule_type"),
            "experience_level": pd.NA,
            "posted_date": frame.get("job_posted_date"),
            "source_platform": frame.get("job_via"),
            "salary_min": pd.NA,
            "salary_max": pd.NA,
            "salary_amount": amount,
            "salary_period": rate,
            "salary_currency": pd.NA,  # not provided by the source
            "skills": frame.get("job_skills"),
            "description": pd.NA,
            "degree_mentioned": _negate_bool(frame.get("job_no_degree_mention")),
            "health_insurance": frame.get("job_health_insurance"),
        }
    )
    return out[list(STANDARD_COLUMNS)]


def _negate_bool(series: pd.Series | None) -> pd.Series | None:
    """The source column is 'no degree mention'; we store 'degree mentioned'."""
    if series is None:
        return None
    parsed = series.astype("string").str.strip().str.lower().map(
        {"true": False, "false": True, "1": False, "0": True}
    )
    return parsed


def adapt_generic(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename recognised headers to standard names. Returns (frame, mapping used)."""
    normalised = {_norm_header(c): c for c in frame.columns}
    mapping: dict[str, str] = {}
    for target in STANDARD_COLUMNS:
        candidates = (target, *GENERIC_ALIASES.get(target, ()))
        for cand in candidates:
            original = normalised.get(cand)
            if original is not None and original not in mapping.values():
                mapping[target] = original
                break
    missing = [c for c in REQUIRED_COLUMNS if c not in mapping]
    if missing:
        accepted = ", ".join(("title", *GENERIC_ALIASES["title"]))
        raise DataValidationError(
            "Missing required column(s): "
            + ", ".join(missing)
            + f". A job-title column is required (accepted names: {accepted})."
        )
    out = pd.DataFrame({target: frame[src] for target, src in mapping.items()})
    for col in STANDARD_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[list(STANDARD_COLUMNS)], mapping


def to_standard_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, str, dict[str, str]]:
    """Detect the input format and return (standard frame, format name, column mapping)."""
    fmt = detect_format(frame)
    if fmt == DATA_JOBS:
        mapping = {
            "title": "job_title", "role": "job_title_short", "company": "company_name",
            "location": "job_location", "country": "job_country",
            "is_remote": "job_work_from_home", "employment_type": "job_schedule_type",
            "posted_date": "job_posted_date", "source_platform": "job_via",
            "salary_amount": "salary_year_avg | salary_hour_avg", "salary_period": "salary_rate",
            "skills": "job_skills", "degree_mentioned": "NOT job_no_degree_mention",
            "health_insurance": "job_health_insurance",
        }
        return adapt_data_jobs(frame), fmt, mapping
    standard, mapping = adapt_generic(frame)
    return standard, fmt, mapping
