"""Executive-dashboard KPIs and simple distributions (DuckDB SQL)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter


@dataclass(frozen=True)
class OverviewKpis:
    """Headline numbers for the current filter."""

    total_jobs: int
    roles: int
    companies: int
    locations: int
    countries: int
    remote_share: float | None
    jobs_with_salary: int
    salary_currency: str
    salary_n: int
    salary_median: float | None
    salary_mean: float | None
    jobs_with_skills: int
    avg_skills_per_job: float | None
    top_skill: str | None
    top_skill_share: float | None
    date_min: pd.Timestamp | None
    date_max: pd.Timestamp | None


def overview_kpis(db: Database, flt: JobFilter, currency: str = "USD") -> OverviewKpis:
    """Compute KPIs. Salary KPIs use *reported annual* salaries in ``currency`` only."""
    cte, params = flt.cte()
    row = db.query(
        f"""
        {cte}
        SELECT
            count(*)                                                   AS total_jobs,
            count(DISTINCT role)                                       AS roles,
            count(DISTINCT company)                                    AS companies,
            count(DISTINCT location) FILTER (WHERE NOT is_remote)      AS locations,
            count(DISTINCT country)                                    AS countries,
            avg(CASE WHEN is_remote THEN 1.0 ELSE 0.0 END)             AS remote_share,
            count(*) FILTER (WHERE salary_status IN ('reported','estimated')) AS jobs_with_salary,
            count(*) FILTER (WHERE salary_status = 'reported' AND salary_currency = ?) AS salary_n,
            median(salary_annual) FILTER (WHERE salary_status = 'reported' AND salary_currency = ?) AS salary_median,
            avg(salary_annual) FILTER (WHERE salary_status = 'reported' AND salary_currency = ?) AS salary_mean,
            count(*) FILTER (WHERE skill_count > 0)                    AS jobs_with_skills,
            avg(skill_count) FILTER (WHERE skill_count > 0)            AS avg_skills,
            min(posted_date) AS date_min, max(posted_date) AS date_max
        FROM f
        """,
        [*params, currency, currency, currency],
    ).iloc[0]
    top = db.query(
        f"""
        {cte}
        SELECT s.name, count(*) AS n
        FROM job_skills js JOIN f ON f.job_id = js.job_id JOIN skills s USING (skill_id)
        WHERE NOT s.low_quality
        GROUP BY s.name ORDER BY n DESC, s.name LIMIT 1
        """,
        params,
    )
    with_skills = int(row["jobs_with_skills"])

    def _f(value: object) -> float | None:
        return None if pd.isna(value) else float(value)  # type: ignore[arg-type]

    return OverviewKpis(
        total_jobs=int(row["total_jobs"]),
        roles=int(row["roles"]),
        companies=int(row["companies"]),
        locations=int(row["locations"]),
        countries=int(row["countries"]),
        remote_share=_f(row["remote_share"]),
        jobs_with_salary=int(row["jobs_with_salary"]),
        salary_currency=currency,
        salary_n=int(row["salary_n"]),
        salary_median=_f(row["salary_median"]),
        salary_mean=_f(row["salary_mean"]),
        jobs_with_skills=with_skills,
        avg_skills_per_job=_f(row["avg_skills"]),
        top_skill=None if top.empty else str(top.iat[0, 0]),
        top_skill_share=None
        if top.empty or not with_skills
        else float(top.iat[0, 1]) / with_skills,
        date_min=None if pd.isna(row["date_min"]) else pd.Timestamp(row["date_min"]),
        date_max=None if pd.isna(row["date_max"]) else pd.Timestamp(row["date_max"]),
    )


def jobs_by_role(db: Database, flt: JobFilter) -> pd.DataFrame:
    """Postings per role with share of total."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT role, count(*) AS jobs, count(*) / sum(count(*)) OVER () AS share
        FROM f GROUP BY role ORDER BY jobs DESC""",
        params,
    )


def jobs_over_time(db: Database, flt: JobFilter) -> pd.DataFrame:
    """Postings per month."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT posted_month AS month, count(*) AS jobs
        FROM f WHERE posted_month IS NOT NULL GROUP BY 1 ORDER BY 1""",
        params,
    )


def remote_distribution(db: Database, flt: JobFilter) -> pd.DataFrame:
    """Remote vs on-site/hybrid split."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT CASE WHEN is_remote THEN 'Remote' ELSE 'On-site / not stated' END AS work_mode,
               count(*) AS jobs, count(*) / sum(count(*)) OVER () AS share
        FROM f GROUP BY 1 ORDER BY jobs DESC""",
        params,
    )


def distribution(db: Database, flt: JobFilter, column: str, top: int = 15) -> pd.DataFrame:
    """Generic count distribution for a whitelisted column."""
    allowed = {"employment_type_primary", "experience_level", "source_platform", "country", "role"}
    if column not in allowed:
        raise ValueError(f"Unsupported column: {column}")
    cte, params = flt.cte()
    return db.query(
        f"""{cte}
        SELECT coalesce(CAST({column} AS VARCHAR), 'Not stated') AS value, count(*) AS jobs,
               count(*) / sum(count(*)) OVER () AS share
        FROM f GROUP BY 1 ORDER BY jobs DESC LIMIT ?""",
        [*params, top],
    )
