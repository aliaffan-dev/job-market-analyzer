"""Location intelligence (DuckDB SQL)."""

from __future__ import annotations

import pandas as pd

from jobscope.analytics.salary import REPORTED, salary_cte
from jobscope.db.database import Database
from jobscope.db.filters import JobFilter


def jobs_by_country(db: Database, flt: JobFilter, top: int = 25) -> pd.DataFrame:
    """Postings per country with remote share."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT coalesce(country, 'Not stated') AS country, count(*) AS jobs,
               count(*) / sum(count(*)) OVER () AS share,
               avg(CASE WHEN is_remote THEN 1.0 ELSE 0.0 END) AS remote_share
        FROM f GROUP BY 1 ORDER BY jobs DESC LIMIT ?""",
        [*params, top],
    )


def jobs_by_location(
    db: Database, flt: JobFilter, top: int = 25, include_remote: bool = False
) -> pd.DataFrame:
    """Postings per location string (city-level where available)."""
    cte, params = flt.cte()
    remote_clause = "" if include_remote else "AND NOT is_remote"
    return db.query(
        f"""{cte}
        SELECT location, any_value(country) AS country, count(*) AS jobs
        FROM f WHERE location IS NOT NULL {remote_clause}
        GROUP BY location ORDER BY jobs DESC LIMIT ?""",
        [*params, top],
    )


def jobs_by_us_state(db: Database, flt: JobFilter) -> pd.DataFrame:
    """Postings per US state (only rows with a resolvable state)."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT us_state, count(*) AS jobs FROM f
        WHERE us_state IS NOT NULL GROUP BY 1 ORDER BY jobs DESC""",
        params,
    )


def salary_by_us_state(
    db: Database, flt: JobFilter, statuses: tuple[str, ...] = REPORTED, min_n: int = 10
) -> pd.DataFrame:
    """Median USD salary per US state (states below ``min_n`` observations are dropped)."""
    cte, params = salary_cte(flt, "USD", statuses)
    return db.query(
        f"""{cte}
        SELECT us_state, count(*) AS n, median(salary_annual) AS median
        FROM s WHERE us_state IS NOT NULL GROUP BY 1 HAVING count(*) >= ?
        ORDER BY median DESC""",
        [*params, min_n],
    )


def remote_share_by_role(db: Database, flt: JobFilter) -> pd.DataFrame:
    """Share of remote postings per role."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT role, count(*) AS jobs, avg(CASE WHEN is_remote THEN 1.0 ELSE 0.0 END) AS remote_share
        FROM f GROUP BY role ORDER BY remote_share DESC""",
        params,
    )
