"""Salary intelligence (DuckDB SQL).

Honesty rules implemented here:
* Every statistic is computed for **one currency** at a time — never across currencies.
* By default only **reported** annual salaries are used; annualised hourly/daily/... pay
  (``estimated``) is included only when the caller opts in, and results say so.
* Groups with fewer than ``min_n`` observations are flagged (``enough_data = False``).
"""

from __future__ import annotations

import pandas as pd

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter

REPORTED = ("reported",)
REPORTED_AND_ESTIMATED = ("reported", "estimated")
GROUP_COLUMNS = {
    "role": "Role",
    "experience_level": "Seniority",
    "country": "Country",
    "us_state": "US state",
    "location": "Location",
    "employment_type_primary": "Employment type",
    "is_remote": "Remote",
    "source_platform": "Job board",
}


def salary_cte(
    flt: JobFilter, currency: str, statuses: tuple[str, ...]
) -> tuple[str, list[object]]:
    if not statuses:
        raise ValueError("At least one salary status is required")
    cte, params = flt.cte()
    placeholders = ", ".join("?" for _ in statuses)
    sql = (
        f"{cte}, s AS (SELECT * FROM f WHERE salary_currency = ? "
        f"AND salary_status IN ({placeholders}) AND salary_annual IS NOT NULL)"
    )
    return sql, [*params, currency, *statuses]


def currency_coverage(db: Database, flt: JobFilter) -> pd.DataFrame:
    """How many usable salaries exist per currency and how the currency was determined."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT salary_currency AS currency, currency_source, salary_status, count(*) AS jobs
        FROM f WHERE salary_status IN ('reported', 'estimated')
        GROUP BY ALL ORDER BY jobs DESC""",
        params,
    )


def available_currencies(db: Database, flt: JobFilter) -> list[str]:
    """Currencies with at least one usable salary, excluding UNKNOWN, most common first."""
    cov = currency_coverage(db, flt)
    if cov.empty:
        return []
    totals = cov[cov["currency"] != "UNKNOWN"].groupby("currency")["jobs"].sum()
    return totals.sort_values(ascending=False).index.tolist()


def salary_summary(
    db: Database, flt: JobFilter, currency: str, statuses: tuple[str, ...] = REPORTED
) -> dict[str, float | int | None]:
    """Count, mean, median, quartiles, min and max of annual salary."""
    cte, params = salary_cte(flt, currency, statuses)
    row = db.query(
        f"""{cte}
        SELECT count(*) AS n, avg(salary_annual) AS mean, median(salary_annual) AS median,
               quantile_cont(salary_annual, 0.25) AS p25, quantile_cont(salary_annual, 0.75) AS p75,
               min(salary_annual) AS min, max(salary_annual) AS max,
               count(*) FILTER (WHERE salary_status = 'estimated') AS n_estimated
        FROM s""",
        params,
    ).iloc[0]
    return {
        k: (None if pd.isna(v) else (int(v) if k in ("n", "n_estimated") else float(v)))
        for k, v in row.items()
    }


def salary_values(
    db: Database, flt: JobFilter, currency: str, statuses: tuple[str, ...] = REPORTED
) -> pd.DataFrame:
    """Individual salary observations (for histograms / box plots)."""
    cte, params = salary_cte(flt, currency, statuses)
    return db.query(
        f"""{cte}
        SELECT job_id, title, role, experience_level, country, us_state, location,
               employment_type_primary, is_remote, source_platform,
               salary_status, salary_period, salary_annual
        FROM s""",
        params,
    )


def group_series(values: pd.DataFrame, group: str) -> pd.Series:
    """Normalise a ``salary_values`` column to match ``salary_by_group`` string labels."""
    if group not in GROUP_COLUMNS:
        raise ValueError(f"Unsupported group column: {group}")
    col = values[group]
    if pd.api.types.is_bool_dtype(col) or group == "is_remote":
        return col.astype("string").str.lower()
    return col.astype("string")


def salary_by_group(
    db: Database,
    flt: JobFilter,
    group: str,
    currency: str,
    statuses: tuple[str, ...] = REPORTED,
    min_n: int = 10,
    limit: int = 30,
) -> pd.DataFrame:
    """Salary statistics per group, sorted by median (desc). Small groups are flagged."""
    if group not in GROUP_COLUMNS:
        raise ValueError(f"Unsupported group column: {group}")
    cte, params = salary_cte(flt, currency, statuses)
    frame = db.query(
        f"""{cte}
        SELECT CAST({group} AS VARCHAR) AS "group", count(*) AS n,
               median(salary_annual) AS median, avg(salary_annual) AS mean,
               quantile_cont(salary_annual, 0.25) AS p25, quantile_cont(salary_annual, 0.75) AS p75
        FROM s WHERE {group} IS NOT NULL
        GROUP BY 1 ORDER BY n DESC LIMIT ?""",
        [*params, limit],
    )
    frame["enough_data"] = frame["n"] >= min_n
    return frame.sort_values(["enough_data", "median"], ascending=[False, False]).reset_index(
        drop=True
    )


def skill_salary_premium(
    db: Database,
    flt: JobFilter,
    currency: str,
    statuses: tuple[str, ...] = REPORTED,
    min_n: int = 30,
    top: int = 20,
) -> pd.DataFrame:
    """Median salary of postings listing a skill vs those that don't (descriptive, not causal).

    Only postings that list at least one skill are considered so that "missing skill data" is
    not confused with "skill not required".
    """
    cte, params = salary_cte(flt, currency, statuses)
    frame = db.query(
        f"""{cte},
        sk AS (SELECT * FROM s WHERE skill_count > 0),
        overall AS (SELECT median(salary_annual) AS med_all, count(*) AS n_all FROM sk),
        per_skill AS (
            SELECT js.skill_id, k.name, k.category_label, count(*) AS n_with,
                   median(sk.salary_annual) AS median_with
            FROM sk JOIN job_skills js ON js.job_id = sk.job_id
            JOIN skills k ON k.skill_id = js.skill_id
            WHERE NOT k.low_quality
            GROUP BY ALL HAVING count(*) >= ?
            ORDER BY n_with DESC LIMIT ?
        )
        SELECT p.*, o.med_all AS median_all,
               (SELECT median(x.salary_annual) FROM sk x
                WHERE NOT EXISTS (SELECT 1 FROM job_skills y
                                  WHERE y.job_id = x.job_id AND y.skill_id = p.skill_id)
               ) AS median_without
        FROM per_skill p, overall o""",
        [*params, min_n, top],
    )
    if frame.empty:
        return frame
    frame["premium_pct"] = (frame["median_with"] / frame["median_without"] - 1.0) * 100.0
    return frame.sort_values("premium_pct", ascending=False).reset_index(drop=True)


def salary_trend(
    db: Database,
    flt: JobFilter,
    currency: str,
    statuses: tuple[str, ...] = REPORTED,
    min_n: int = 10,
) -> pd.DataFrame:
    """Monthly median salary (months with < min_n observations are dropped)."""
    cte, params = salary_cte(flt, currency, statuses)
    return db.query(
        f"""{cte}
        SELECT posted_month AS month, count(*) AS n, median(salary_annual) AS median
        FROM s WHERE posted_month IS NOT NULL GROUP BY 1 HAVING count(*) >= ? ORDER BY 1""",
        [*params, min_n],
    )
