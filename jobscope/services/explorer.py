"""Job explorer: filtered, paginated search with optional TF-IDF relevance ranking."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter
from jobscope.nlp.tfidf import rank_documents

DISPLAY_COLUMNS = [
    "job_id",
    "title",
    "role",
    "company",
    "location",
    "country",
    "is_remote",
    "employment_type",
    "experience_level",
    "posted_date",
    "salary_status",
    "salary_period",
    "salary_annual",
    "salary_currency",
    "currency_source",
    "skills_text",
    "source_platform",
]
SORTS = {
    "newest": "posted_date DESC NULLS LAST, job_id",
    "oldest": "posted_date ASC NULLS LAST, job_id",
    "salary_high": "salary_annual DESC NULLS LAST, job_id",
    "salary_low": "salary_annual ASC NULLS LAST, job_id",
    "title": "title, job_id",
}


@dataclass(frozen=True)
class SearchResult:
    rows: pd.DataFrame
    total: int
    ranked: bool  # True when TF-IDF relevance ordering was applied
    candidates_capped: bool = False


def count_jobs(db: Database, flt: JobFilter) -> int:
    where, params = flt.where("j")
    return int(db.scalar(f"SELECT count(*) FROM jobs j {where}", params) or 0)


def search_jobs(
    db: Database,
    flt: JobFilter,
    page: int = 1,
    page_size: int = 50,
    sort: str = "newest",
    relevance_query: str | None = None,
    candidate_limit: int = 5000,
) -> SearchResult:
    """Return one page of matching jobs.

    When ``relevance_query`` is given, up to ``candidate_limit`` filtered postings are re-ranked
    by TF-IDF cosine similarity between the query and "title + skills" (classical, explainable
    ranking — not semantic embeddings). Salary sorts only make sense within one currency, so
    results are labelled with their currency in the table.
    """
    page = max(1, int(page))
    columns = ", ".join(f"j.{c}" for c in DISPLAY_COLUMNS)
    where, params = flt.where("j")
    total = count_jobs(db, flt)

    if relevance_query and relevance_query.strip():
        candidates = db.query(
            f"SELECT {columns} FROM jobs j {where} ORDER BY {SORTS['newest']} LIMIT ?",
            [*params, candidate_limit],
        )
        docs = (
            candidates["title"].fillna("") + " " + candidates["skills_text"].fillna("")
        ).tolist()
        candidates["relevance"] = rank_documents(relevance_query, docs).round(4)
        ordered = candidates.sort_values(
            ["relevance", "posted_date", "job_id"], ascending=[False, False, True]
        )
        start = (page - 1) * page_size
        return SearchResult(
            ordered.iloc[start : start + page_size].reset_index(drop=True),
            total,
            ranked=True,
            candidates_capped=total > candidate_limit,
        )

    order = SORTS.get(sort, SORTS["newest"])
    rows = db.query(
        f"SELECT {columns} FROM jobs j {where} ORDER BY {order} LIMIT ? OFFSET ?",
        [*params, page_size, (page - 1) * page_size],
    )
    return SearchResult(rows, total, ranked=False)


def export_jobs(db: Database, flt: JobFilter, max_rows: int = 100_000) -> pd.DataFrame:
    """Rows for CSV export (capped to keep downloads reasonable)."""
    columns = ", ".join(f"j.{c}" for c in DISPLAY_COLUMNS)
    where, params = flt.where("j")
    return db.query(
        f"SELECT {columns} FROM jobs j {where} ORDER BY {SORTS['newest']} LIMIT ?",
        [*params, max_rows],
    )


def filter_options(db: Database) -> dict[str, list]:
    """Distinct values for filter widgets (most frequent first)."""

    def values(column: str, limit: int = 500) -> list:
        frame = db.query(
            f"SELECT {column} AS v, count(*) AS n FROM jobs WHERE {column} IS NOT NULL "
            "GROUP BY 1 ORDER BY n DESC, v LIMIT ?",
            [limit],
        )
        return frame["v"].tolist()

    dates = db.query("SELECT min(posted_date) AS lo, max(posted_date) AS hi FROM jobs").iloc[0]
    return {
        "roles": values("role"),
        "countries": values("country"),
        "locations": values("location", 300),
        "experience_levels": values("experience_level"),
        "employment_types": values("employment_type_primary"),
        "date_range": [dates["lo"], dates["hi"]],
    }
