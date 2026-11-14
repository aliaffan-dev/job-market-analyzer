"""Data-quality report built from cleaning statistics and the cleaned tables."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from jobscope.data.cleaning import CleaningStats
from jobscope.data.validation import ValidationReport
from jobscope.nlp.taxonomy import Taxonomy

KEY_COLUMNS = (
    "title", "role", "company", "location", "country", "employment_type", "posted_date",
    "salary_annual", "skills_text",
)


@dataclass
class QualityReport:
    """Serializable summary of an import."""

    input_format: str
    column_mapping: dict[str, str]
    source_rows: int
    output_rows: int
    dropped: dict[str, int]
    fixes: dict[str, int]
    missing_pct: dict[str, float]
    salary_status_counts: dict[str, int]
    salary_currency_counts: dict[str, int]
    salary_period_counts: dict[str, int]
    jobs_with_skills_pct: float
    distinct_skills: int
    unknown_skill_tokens: dict[str, int]
    low_quality_skill_rows: int
    date_min: str | None
    date_max: str | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QualityReport:
        return cls(**data)


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 2) if whole else 0.0


def build_quality_report(
    *,
    input_format: str,
    column_mapping: dict[str, str],
    validation: ValidationReport,
    stats: CleaningStats,
    jobs: pd.DataFrame,
    job_skills: pd.DataFrame,
    taxonomy: Taxonomy,
) -> QualityReport:
    """Assemble the quality report."""
    n = len(jobs)
    missing = {
        col: _pct(int(jobs[col].isna().sum()), n) for col in KEY_COLUMNS if col in jobs.columns
    }
    warnings = list(validation.warnings)
    with_skills = int((jobs["skill_count"] > 0).sum()) if n else 0
    low_q = taxonomy.low_quality_ids()
    low_rows = int(job_skills["skill_id"].isin(low_q).sum()) if len(job_skills) else 0

    salary_known = int(jobs["salary_status"].isin(["reported", "estimated"]).sum())
    if n and salary_known / n < 0.2:
        warnings.append(
            f"Only {_pct(salary_known, n)}% of postings include usable salary information; "
            "salary statistics describe that subset, not the whole market."
        )
    unknown_cur = int(
        (jobs["salary_status"].isin(["reported", "estimated"]) & jobs["salary_currency"].eq("UNKNOWN")).sum()
    )
    if unknown_cur:
        warnings.append(
            f"{unknown_cur:,} salaries have no verifiable currency and are excluded from "
            "salary comparisons."
        )
    if stats.unknown_skill_tokens:
        warnings.append(
            f"{len(stats.unknown_skill_tokens)} skill token(s) are not in the taxonomy and are "
            "shown as 'Uncategorised'."
        )
    if missing.get("posted_date", 0) > 50:
        warnings.append("More than half of the postings have no usable date; trends are limited.")

    dates = jobs["posted_date"].dropna()
    return QualityReport(
        input_format=input_format,
        column_mapping=column_mapping,
        source_rows=stats.input_rows,
        output_rows=n,
        dropped={
            "missing_title": stats.dropped_missing_title,
            "exact_duplicates": stats.dropped_exact_duplicates,
            "duplicate_title_company_location_date": stats.dropped_key_duplicates,
            "duplicate_job_id": stats.dropped_duplicate_ids,
        },
        fixes={
            "salary_range_min_max_swapped": stats.salary_range_swapped,
            "salary_marked_invalid": stats.salary_invalid,
            "currency_inferred_from_country": stats.currency_inferred,
            "role_inferred_from_title": stats.role_inferred,
            "seniority_inferred_from_title": stats.experience_inferred,
            "unparseable_dates_set_missing": stats.unparseable_dates,
        },
        missing_pct=missing,
        salary_status_counts={str(k): int(v) for k, v in jobs["salary_status"].value_counts().items()},
        salary_currency_counts={
            str(k): int(v)
            for k, v in jobs.loc[jobs["salary_status"].isin(["reported", "estimated"]), "salary_currency"]
            .value_counts()
            .items()
        },
        salary_period_counts={str(k): int(v) for k, v in jobs["salary_period"].value_counts().items()},
        jobs_with_skills_pct=_pct(with_skills, n),
        distinct_skills=int(job_skills["skill_id"].nunique()) if len(job_skills) else 0,
        unknown_skill_tokens={str(k): int(v) for k, v in stats.unknown_skill_tokens.items()},
        low_quality_skill_rows=low_rows,
        date_min=str(dates.min().date()) if len(dates) else None,
        date_max=str(dates.max().date()) if len(dates) else None,
        warnings=warnings,
    )
