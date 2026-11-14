"""Skill intelligence: demand, categories, role profiles, co-occurrence and trends.

Shares are computed over postings that list **at least one skill** (``skill_count > 0``), since
postings with no extracted skills carry no information about skill demand.
"""

from __future__ import annotations

import pandas as pd

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter


def _quality_clause(exclude_low_quality: bool, alias: str = "k") -> str:
    return f"AND NOT {alias}.low_quality" if exclude_low_quality else ""


def top_skills(
    db: Database,
    flt: JobFilter,
    n: int = 20,
    exclude_low_quality: bool = True,
    category: str | None = None,
) -> pd.DataFrame:
    """Most demanded skills with share of postings (that list skills) mentioning each."""
    cte, params = flt.cte()
    cat_sql = "AND k.category = ?" if category else ""
    cat_params = [category] if category else []
    return db.query(
        f"""{cte},
        base AS (SELECT count(*) AS n_jobs FROM f WHERE skill_count > 0)
        SELECT k.skill_id, k.name, k.category, k.category_label, count(*) AS jobs,
               count(*) / max(base.n_jobs) AS share
        FROM f JOIN job_skills js ON js.job_id = f.job_id
        JOIN skills k ON k.skill_id = js.skill_id, base
        WHERE TRUE {_quality_clause(exclude_low_quality)} {cat_sql}
        GROUP BY ALL ORDER BY jobs DESC, k.name LIMIT ?""",
        [*params, *cat_params, n],
    )


def category_demand(db: Database, flt: JobFilter, exclude_low_quality: bool = True) -> pd.DataFrame:
    """Share of postings mentioning at least one skill from each category."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte},
        base AS (SELECT count(*) AS n_jobs FROM f WHERE skill_count > 0)
        SELECT k.category_label AS category, count(DISTINCT js.job_id) AS jobs,
               count(DISTINCT js.job_id) / max(base.n_jobs) AS share,
               count(DISTINCT k.skill_id) AS distinct_skills
        FROM f JOIN job_skills js ON js.job_id = f.job_id
        JOIN skills k ON k.skill_id = js.skill_id, base
        WHERE TRUE {_quality_clause(exclude_low_quality)}
        GROUP BY 1 ORDER BY jobs DESC""",
        params,
    )


def role_skill_shares(
    db: Database, flt: JobFilter, exclude_low_quality: bool = True, min_share: float = 0.0
) -> pd.DataFrame:
    """Per role: share of the role's postings (with skills) that mention each skill."""
    cte, params = flt.cte()
    return db.query(
        f"""{cte},
        role_base AS (SELECT role, count(*) AS role_jobs FROM f WHERE skill_count > 0 GROUP BY role)
        SELECT f.role, k.skill_id, k.name, k.category_label, count(*) AS jobs,
               max(rb.role_jobs) AS role_jobs, count(*) / max(rb.role_jobs) AS share
        FROM f JOIN job_skills js ON js.job_id = f.job_id
        JOIN skills k ON k.skill_id = js.skill_id
        JOIN role_base rb ON rb.role = f.role
        WHERE TRUE {_quality_clause(exclude_low_quality)}
        GROUP BY ALL HAVING count(*) / max(rb.role_jobs) >= ?
        ORDER BY f.role, share DESC""",
        [*params, min_share],
    )


def role_skill_matrix(
    db: Database, flt: JobFilter, top_n: int = 15, exclude_low_quality: bool = True
) -> pd.DataFrame:
    """Wide matrix (roles x top skills overall) of shares, for heatmaps."""
    shares = role_skill_shares(db, flt, exclude_low_quality)
    if shares.empty:
        return pd.DataFrame()
    top = top_skills(db, flt, n=top_n, exclude_low_quality=exclude_low_quality)["name"].tolist()
    wide = (
        shares[shares["name"].isin(top)]
        .pivot_table(index="role", columns="name", values="share", fill_value=0.0)
        .reindex(columns=top, fill_value=0.0)
    )
    return wide


def cooccurrence(
    db: Database,
    flt: JobFilter,
    top_n: int = 25,
    exclude_low_quality: bool = True,
    min_pair: int = 5,
) -> pd.DataFrame:
    """Skill pairs among the ``top_n`` skills with support, Jaccard index and lift.

    * ``jaccard`` = |A∩B| / |A∪B|
    * ``lift`` = P(A∩B) / (P(A)·P(B)) — values > 1 mean the skills appear together more often
      than if they were independent.
    """
    cte, params = flt.cte()
    return db.query(
        f"""{cte},
        base AS (SELECT count(*) AS n_jobs FROM f WHERE skill_count > 0),
        fs AS (
            SELECT js.job_id, js.skill_id, k.name
            FROM f JOIN job_skills js ON js.job_id = f.job_id
            JOIN skills k ON k.skill_id = js.skill_id
            WHERE TRUE {_quality_clause(exclude_low_quality)}
        ),
        top AS (SELECT skill_id, any_value(name) AS name, count(*) AS n
                FROM fs GROUP BY skill_id ORDER BY n DESC LIMIT ?),
        t AS (SELECT fs.job_id, fs.skill_id FROM fs JOIN top USING (skill_id)),
        pairs AS (
            SELECT a.skill_id AS a, b.skill_id AS b, count(*) AS n_ab
            FROM t a JOIN t b ON a.job_id = b.job_id AND a.skill_id < b.skill_id
            GROUP BY ALL HAVING count(*) >= ?
        )
        SELECT ta.name AS skill_a, tb.name AS skill_b, p.n_ab AS together,
               ta.n AS n_a, tb.n AS n_b,
               p.n_ab / (ta.n + tb.n - p.n_ab) AS jaccard,
               (p.n_ab * base.n_jobs) / (ta.n * tb.n) AS lift
        FROM pairs p JOIN top ta ON ta.skill_id = p.a JOIN top tb ON tb.skill_id = p.b
        CROSS JOIN base
        ORDER BY together DESC""",
        [*params, top_n, min_pair],
    )


def cooccurrence_matrix(pairs: pd.DataFrame, metric: str = "jaccard") -> pd.DataFrame:
    """Symmetric matrix from :func:`cooccurrence` output."""
    if pairs.empty:
        return pd.DataFrame()
    both = pd.concat(
        [
            pairs[["skill_a", "skill_b", metric]],
            pairs.rename(columns={"skill_a": "skill_b", "skill_b": "skill_a"})[
                ["skill_a", "skill_b", metric]
            ],
        ]
    )
    matrix = both.pivot_table(index="skill_a", columns="skill_b", values=metric, fill_value=0.0)
    order = matrix.sum(axis=1).sort_values(ascending=False).index
    return matrix.reindex(index=order, columns=order, fill_value=0.0)


def skill_trend(db: Database, flt: JobFilter, skill_ids: list[str]) -> pd.DataFrame:
    """Monthly share of postings (with skills) mentioning each selected skill."""
    if not skill_ids:
        return pd.DataFrame(columns=["month", "name", "share"])
    cte, params = flt.cte()
    placeholders = ", ".join("?" for _ in skill_ids)
    return db.query(
        f"""{cte},
        base AS (SELECT posted_month, count(*) AS n FROM f
                 WHERE skill_count > 0 AND posted_month IS NOT NULL GROUP BY 1)
        SELECT f.posted_month AS month, k.name, count(*) / max(base.n) AS share, max(base.n) AS month_jobs
        FROM f JOIN job_skills js ON js.job_id = f.job_id
        JOIN skills k ON k.skill_id = js.skill_id
        JOIN base ON base.posted_month = f.posted_month
        WHERE js.skill_id IN ({placeholders})
        GROUP BY ALL ORDER BY month""",
        [*params, *skill_ids],
    )


def all_skills(db: Database, exclude_low_quality: bool = False) -> pd.DataFrame:
    """Every skill in the database (for pickers), most common first."""
    clause = "WHERE NOT low_quality" if exclude_low_quality else ""
    return db.query(
        f"SELECT skill_id, name, category_label, low_quality, n_jobs FROM skills {clause} "
        "ORDER BY n_jobs DESC, name"
    )
