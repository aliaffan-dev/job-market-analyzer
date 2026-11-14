"""NLP insights computed over the database (TF-IDF on job titles)."""

from __future__ import annotations

import pandas as pd

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter
from jobscope.nlp.tfidf import distinctive_terms


def title_terms(db: Database, flt: JobFilter, limit: int = 60_000, top_n: int = 8) -> pd.DataFrame:
    """Distinctive job-title terms per role (class-level TF-IDF on a reproducible sample)."""
    where, params = flt.where("j")
    titles = db.query(
        f"SELECT j.title, j.role FROM jobs j {where} USING SAMPLE reservoir({int(limit)} ROWS) REPEATABLE (42)",
        params,
    )
    return distinctive_terms(titles["title"].tolist(), titles["role"].tolist(), top_n=top_n)
