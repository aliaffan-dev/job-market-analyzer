"""Skill-gap analysis: compare a user's skills with the demand profile of each role.

Method (fully explainable):

1. **Role profile** — for each role, the share of its postings (that list skills) mentioning
   each skill. Skills are tiered as *core* (≥30 %), *common* (10–30 %) and *niche* (<10 %).
2. **Demand-weighted coverage** (ranking score) — over the role's top-K skills,
   ``sum(share of skills the user has) / sum(share of all top-K skills)``. A user with the
   role's most demanded skills scores high even without niche ones.
3. **Cosine similarity** between the user's binary skill vector and the role's share vector,
   reported as a secondary signal.
4. **Missing skills** are the role's top-K skills the user lacks, ordered by share.
5. **Fully-qualified postings** — share of the role's postings whose *every* listed skill is
   in the user's set (computed in SQL).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from jobscope.analytics.skills import role_skill_shares
from jobscope.db.database import Database
from jobscope.db.filters import JobFilter

CORE = "core"
COMMON = "common"
NICHE = "niche"


def tier(share: float, core: float = 0.30, common: float = 0.10) -> str:
    if share >= core:
        return CORE
    if share >= common:
        return COMMON
    return NICHE


@dataclass(frozen=True)
class RoleMatch:
    """Gap analysis result for one role."""

    role: str
    role_jobs: int
    coverage: float  # demand-weighted coverage of top-K skills (0..1)
    cosine: float
    matched: pd.DataFrame  # skill_id, name, share, tier
    missing: pd.DataFrame  # skill_id, name, share, tier


def role_profiles(db: Database, flt: JobFilter, exclude_low_quality: bool = True) -> pd.DataFrame:
    """Role skill-share profiles under the given filter (role filter is ignored)."""
    return role_skill_shares(db, flt.without("roles", "required_skills"), exclude_low_quality)


def analyze_gap(
    profiles: pd.DataFrame,
    user_skills: list[str] | set[str],
    top_k: int = 20,
    core: float = 0.30,
    common: float = 0.10,
) -> list[RoleMatch]:
    """Rank roles by demand-weighted coverage of their top-K skills."""
    user = {s for s in user_skills if s}
    results: list[RoleMatch] = []
    if profiles.empty:
        return results
    for role, group in profiles.groupby("role", sort=False):
        ordered = group.sort_values("share", ascending=False)
        top = ordered.head(top_k).copy()
        top["tier"] = top["share"].map(lambda s: tier(s, core, common))
        has = top["skill_id"].isin(user)
        total = float(top["share"].sum())
        coverage = float(top.loc[has, "share"].sum()) / total if total > 0 else 0.0
        shares = ordered["share"].to_numpy(dtype=float)
        user_vec = ordered["skill_id"].isin(user).to_numpy(dtype=float)
        denom = np.linalg.norm(shares) * np.linalg.norm(user_vec)
        cosine = float(shares @ user_vec / denom) if denom > 0 else 0.0
        cols = ["skill_id", "name", "share", "tier"]
        results.append(
            RoleMatch(
                role=str(role),
                role_jobs=int(group["role_jobs"].max()),
                coverage=coverage,
                cosine=cosine,
                matched=top.loc[has, cols].reset_index(drop=True),
                missing=top.loc[~has, cols].reset_index(drop=True),
            )
        )
    return sorted(results, key=lambda r: (-r.coverage, -r.cosine, r.role))


def ranking_table(matches: list[RoleMatch]) -> pd.DataFrame:
    """Flatten matches into a table for display/export."""
    return pd.DataFrame(
        [
            {
                "rank": i,
                "role": m.role,
                "coverage_pct": round(100 * m.coverage, 1),
                "cosine_similarity": round(m.cosine, 3),
                "matched_skills": ", ".join(m.matched["name"]),
                "missing_core_skills": ", ".join(m.missing.loc[m.missing["tier"] == CORE, "name"]),
                "missing_common_skills": ", ".join(
                    m.missing.loc[m.missing["tier"] == COMMON, "name"]
                ),
                "postings_analysed": m.role_jobs,
            }
            for i, m in enumerate(matches, start=1)
        ]
    )


def fully_qualified_share(
    db: Database,
    flt: JobFilter,
    role: str,
    user_skills: list[str] | tuple[str, ...],
    exclude_low_quality: bool = True,
) -> tuple[int, int]:
    """(postings where the user has every listed skill, postings with skills) for a role."""
    scoped = flt.without("roles", "required_skills")
    cte, params = scoped.cte()
    quality_join = "JOIN skills s USING (skill_id)" if exclude_low_quality else ""
    quality_filter = "AND NOT s.low_quality" if exclude_low_quality else ""
    if user_skills:
        placeholders = ", ".join("?" for _ in user_skills)
        lacking = f"js.skill_id NOT IN ({placeholders})"
    else:
        lacking = "TRUE"
    row = db.query(
        f"""{cte},
        r AS (
            SELECT DISTINCT js.job_id
            FROM f
            JOIN job_skills js ON js.job_id = f.job_id
            {quality_join}
            WHERE f.role = ? {quality_filter}
        ),
        lacking AS (
            SELECT DISTINCT js.job_id
            FROM job_skills js
            JOIN r USING (job_id)
            {quality_join}
            WHERE {lacking} {quality_filter}
        )
        SELECT (SELECT count(*) FROM r) - (SELECT count(*) FROM lacking) AS qualified,
               (SELECT count(*) FROM r) AS total""",
        [*params, role, *user_skills],
    ).iloc[0]
    return int(row["qualified"]), int(row["total"])
