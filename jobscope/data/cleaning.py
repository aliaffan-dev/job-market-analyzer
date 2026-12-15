"""Cleaning and normalisation: standard input frame -> canonical ``jobs`` + ``job_skills``.

Design principles:
* Never invent values. Anything inferred (role, seniority, currency, annualised salary) is
  flagged in a companion ``*_source`` / ``salary_status`` column.
* Count every change so the quality report can explain what happened to the data.
* Work on unique values where possible (titles, locations) so the full 786k-row dataset
  processes in well under a minute.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from jobscope.config import get_settings, load_yaml
from jobscope.data.geo import REMOTE_TOKENS, normalize_country, parse_location
from jobscope.data.schema import CANONICAL_COLUMNS
from jobscope.nlp.taxonomy import Taxonomy

_TRUE = {"true", "t", "yes", "y", "1", "remote", "wfh"}
_FALSE = {"false", "f", "no", "n", "0", "onsite", "on-site"}

_PERIOD_MAP = {
    "year": "year", "yearly": "year", "annual": "year", "annually": "year", "per year": "year",
    "yr": "year", "a year": "year", "per annum": "year", "pa": "year",
    "month": "month", "monthly": "month", "per month": "month", "mo": "month",
    "week": "week", "weekly": "week", "per week": "week", "wk": "week",
    "day": "day", "daily": "day", "per day": "day",
    "hour": "hour", "hourly": "hour", "per hour": "hour", "hr": "hour",
}
_EMPLOYMENT_MAP = {
    "full-time": "Full-time", "full time": "Full-time", "fulltime": "Full-time", "full_time": "Full-time",
    "part-time": "Part-time", "part time": "Part-time", "parttime": "Part-time", "part_time": "Part-time",
    "contractor": "Contractor", "contract": "Contractor", "freelance": "Contractor",
    "temp work": "Temp work", "temporary": "Temp work", "temp": "Temp work",
    "internship": "Internship", "intern": "Internship",
    "per diem": "Per diem", "volunteer": "Volunteer", "other": "Other",
    # Non-English labels observed in the data_jobs source (Indonesian)
    "pekerjaan tetap": "Full-time", "kontraktor": "Contractor", "paruh waktu": "Part-time",
    "magang": "Internship",
}
_EXPERIENCE_MAP = {
    "internship": "Intern", "intern": "Intern",
    "entry level": "Junior", "entry": "Junior", "junior": "Junior", "associate": "Junior",
    "mid-senior level": "Senior", "mid level": "Mid-level", "mid-level": "Mid-level", "mid": "Mid-level",
    "senior": "Senior", "lead": "Lead / Principal", "principal": "Lead / Principal",
    "director": "Manager / Director", "executive": "Manager / Director", "manager": "Manager / Director",
}
_SKILL_SPLIT = re.compile(r"\s*[;|,]\s*")
_QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_WS = re.compile(r"\s+")
_REMOTE_POS = re.compile(r"\b(?:remote|wfh|work\s+from\s+home)\b")
_REMOTE_NEG = re.compile(r"\b(?:not|non|no)[\s\-]+(?:remote|wfh|work\s+from\s+home)\b")


def _infer_remote_from_location(location: pd.Series) -> pd.Series:
    """Infer remote status from location text, ignoring negated phrases."""
    loc_lower = location.astype("string").str.strip().str.lower()
    has_pos = loc_lower.isin(REMOTE_TOKENS) | loc_lower.str.contains(_REMOTE_POS, na=False)
    has_neg = loc_lower.str.contains(_REMOTE_NEG, na=False)
    return (has_pos & ~has_neg).fillna(False)


@dataclass
class CleaningStats:
    """Counters describing what cleaning did. Serialised into the quality report."""

    input_rows: int = 0
    dropped_missing_title: int = 0
    dropped_exact_duplicates: int = 0
    dropped_key_duplicates: int = 0
    dropped_duplicate_ids: int = 0
    salary_range_swapped: int = 0
    salary_invalid: int = 0
    currency_inferred: int = 0
    role_inferred: int = 0
    experience_inferred: int = 0
    unparseable_dates: int = 0
    unknown_skill_tokens: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# ---------------------------------------------------------------- small helpers
def _clean_str(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    out = out.str.replace(_WS, " ", regex=True)
    return out.mask(out.eq("") | out.str.lower().isin(["nan", "none", "null", "n/a", "na"]))


def parse_bool(series: pd.Series) -> pd.Series:
    """Parse truthy/falsy strings into a nullable boolean series."""
    text = series.astype("string").str.strip().str.lower()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result[text.isin(_TRUE)] = True
    result[text.isin(_FALSE)] = False
    return result


def parse_number(series: pd.Series) -> pd.Series:
    """Parse numbers, tolerating currency symbols and thousands separators."""
    text = series.astype("string").str.replace(r"[,$€£\s]", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def normalize_period(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    return text.map(lambda v: _PERIOD_MAP.get(v) if isinstance(v, str) else None).astype("string")


def normalize_employment(value: Any) -> str | None:
    """Normalise an employment-type string, keeping combined types ("A and B")."""
    if not isinstance(value, str) or not value.strip():
        return None
    pieces = re.split(r"\s+and\s+|\s*[,/;|]\s*", value.strip().lower())
    labels = [_EMPLOYMENT_MAP.get(p.strip(), p.strip().capitalize()) for p in pieces if p.strip()]
    return " and ".join(dict.fromkeys(labels)) or None


def parse_skill_tokens(value: Any) -> list[str]:
    """Parse a skills cell: list objects, Python/JSON list literals, or delimited strings.

    List literals are parsed with a quote-aware regex (never ``eval``).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "[]"):
        return []
    if text.startswith("[") and text.endswith("]"):
        return [a or b for a, b in _QUOTED.findall(text) if (a or b).strip()]
    return [t for t in _SKILL_SPLIT.split(text) if t]


@lru_cache(maxsize=1)
def _role_rules() -> tuple[list[tuple[str, list[re.Pattern[str]]]], list[tuple[str, list[re.Pattern[str]]]]]:
    data = load_yaml(get_settings().path("roles"))
    roles = [(r["role"], [re.compile(p) for p in r["patterns"]]) for r in data.get("roles", [])]
    levels = [(s["level"], [re.compile(p) for p in s["patterns"]]) for s in data.get("seniority", [])]
    return roles, levels


def _first_rule_match(title: str, rules: list[tuple[str, list[re.Pattern[str]]]]) -> str | None:
    lowered = title.lower()
    for label, patterns in rules:
        if any(p.search(lowered) for p in patterns):
            return label
    return None


def infer_role(title: str) -> str | None:
    return _first_rule_match(title, _role_rules()[0])


def infer_seniority(title: str) -> str | None:
    return _first_rule_match(title, _role_rules()[1])


def _stable_id(*parts: Any) -> str:
    joined = "|".join("" if p is None or p is pd.NA else str(p) for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- main entry point
def clean_jobs(
    standard: pd.DataFrame, taxonomy: Taxonomy
) -> tuple[pd.DataFrame, pd.DataFrame, CleaningStats]:
    """Clean a standard input frame.

    Returns:
        jobs: canonical jobs table (columns of :data:`CANONICAL_COLUMNS`).
        job_skills: long table ``job_id, skill_id`` (one row per job and skill).
        stats: counters for the quality report.
    """
    settings = get_settings()
    stats = CleaningStats(input_rows=len(standard))
    df = standard.copy()

    # --- exact duplicates (all original columns) -------------------------------------
    hashable = df.astype("string")
    exact_dupes = hashable.duplicated(keep="first")
    stats.dropped_exact_duplicates = int(exact_dupes.sum())
    df = df.loc[~exact_dupes].reset_index(drop=True)

    # --- text columns -------------------------------------------------------------------
    for col in ("job_id", "title", "role", "company", "location", "country", "source_platform",
                "description", "salary_currency"):
        df[col] = _clean_str(df[col])
    missing_title = df["title"].isna()
    stats.dropped_missing_title = int(missing_title.sum())
    df = df.loc[~missing_title].reset_index(drop=True)
    df["source_platform"] = df["source_platform"].str.replace(r"^via\s+", "", regex=True)
    df["country"] = df["country"].map(normalize_country, na_action="ignore").astype("string")

    # --- role ----------------------------------------------------------------------------
    has_role = df["role"].notna()
    df["role_source"] = np.where(has_role, "source", "unknown")
    if (~has_role).any():
        unique_titles = df.loc[~has_role, "title"].unique()
        inferred = {t: infer_role(t) for t in unique_titles}
        df.loc[~has_role, "role"] = df.loc[~has_role, "title"].map(inferred)
        newly = ~has_role & df["role"].notna()
        df.loc[newly, "role_source"] = "inferred_from_title"
        stats.role_inferred = int(newly.sum())
        df["role"] = df["role"].fillna("Other")

    # --- seniority -----------------------------------------------------------------------
    reported_exp = _clean_str(df["experience_level"])
    reported_exp = reported_exp.str.lower().map(
        lambda v: _EXPERIENCE_MAP.get(v, v.title()) if isinstance(v, str) else None
    )
    titles_unique = df["title"].unique()
    inferred_exp_map = {t: infer_seniority(t) for t in titles_unique}
    inferred_exp = df["title"].map(inferred_exp_map)
    df["experience_level"] = reported_exp.fillna(inferred_exp).fillna("Not specified")
    df["experience_source"] = np.select(
        [reported_exp.notna(), inferred_exp.notna()], ["reported", "inferred_from_title"], "unknown"
    )
    stats.experience_inferred = int((reported_exp.isna() & inferred_exp.notna()).sum())

    # --- remote, employment, booleans ------------------------------------------------------
    remote = parse_bool(df["is_remote"])
    remote_from_loc = _infer_remote_from_location(df["location"])
    df["is_remote"] = remote.fillna(remote_from_loc).fillna(False).astype(bool)
    df["employment_type"] = df["employment_type"].map(normalize_employment).astype("string")
    df["employment_type_primary"] = df["employment_type"].str.split(" and ").str[0]
    df["degree_mentioned"] = parse_bool(df["degree_mentioned"])
    df["health_insurance"] = parse_bool(df["health_insurance"])

    # --- location --------------------------------------------------------------------------
    pairs = df[["location", "country"]].drop_duplicates()
    parsed = {
        (loc, ctry): parse_location(
            None if pd.isna(loc) else loc, None if pd.isna(ctry) else ctry
        )
        for loc, ctry in pairs.itertuples(index=False)
    }
    keys = list(zip(df["location"], df["country"], strict=True))
    loc_parts = pd.DataFrame([parsed[k] for k in keys], columns=["city", "region", "us_state"])
    df[["city", "region", "us_state"]] = loc_parts.astype("string").values
    df.loc[df["is_remote"] & df["location"].str.lower().isin(REMOTE_TOKENS), "location"] = "Remote"

    # --- dates -----------------------------------------------------------------------------
    raw_dates = df["posted_date"]
    present = raw_dates.notna() & raw_dates.astype("string").str.strip().ne("")
    posted = pd.to_datetime(raw_dates.where(present), errors="coerce", format="mixed")
    stats.unparseable_dates = int((present & posted.isna()).sum())
    if getattr(posted.dt, "tz", None) is not None:
        posted = posted.dt.tz_localize(None)
    df["posted_date"] = posted.dt.normalize()
    df["posted_month"] = posted.dt.to_period("M").dt.to_timestamp()

    # --- key duplicates & ids (before salary so salary counters describe kept rows) -------
    key = (
        df["title"].str.lower().fillna("") + "|" + df["company"].str.lower().fillna("") + "|"
        + df["location"].str.lower().fillna("") + "|" + df["posted_date"].astype("string").fillna("")
    )
    key_dupes = key.duplicated(keep="first") & df["company"].notna() & df["posted_date"].notna()
    stats.dropped_key_duplicates = int(key_dupes.sum())
    df = df.loc[~key_dupes].reset_index(drop=True)
    key = key.loc[~key_dupes].reset_index(drop=True)

    missing_id = df["job_id"].isna()
    if missing_id.any():
        ordinal = key.groupby(key).cumcount()
        generated = [_stable_id(k, o) for k, o in zip(key, ordinal, strict=True)]
        df.loc[missing_id, "job_id"] = pd.Series(generated, index=df.index)[missing_id]
    dup_ids = df["job_id"].duplicated(keep="first")
    stats.dropped_duplicate_ids = int(dup_ids.sum())
    df = df.loc[~dup_ids].reset_index(drop=True)

    # --- salary ----------------------------------------------------------------------------
    _clean_salary(df, settings, stats)

    # --- skills ----------------------------------------------------------------------------
    job_skills = _explode_skills(df, taxonomy, stats)
    names = job_skills.assign(name=job_skills["skill_id"].map(taxonomy.name_of))
    skills_text = names.groupby("job_id", sort=False)["name"].agg(", ".join)
    df["skills_text"] = df["job_id"].map(skills_text).astype("string")
    df["skill_count"] = df["job_id"].map(job_skills.groupby("job_id").size()).fillna(0).astype("int32")

    jobs = df[list(CANONICAL_COLUMNS)].copy()
    return jobs, job_skills, stats


def _clean_salary(df: pd.DataFrame, settings: Any, stats: CleaningStats) -> None:
    """Populate the salary_* columns in place."""
    salary_cfg = settings.salary
    factors: dict[str, float] = salary_cfg["annualization_factors"]
    lo_ok, hi_ok = salary_cfg["plausible_annual_min"], salary_cfg["plausible_annual_max"]
    checked_currencies = set(salary_cfg.get("plausibility_currencies", ["USD", "EUR", "GBP", "CAD", "AUD", "CHF"]))

    smin, smax = parse_number(df["salary_min"]), parse_number(df["salary_max"])
    swap = smin.notna() & smax.notna() & (smin > smax)
    stats.salary_range_swapped = int(swap.sum())
    smin, smax = smin.where(~swap, smax), smax.where(~swap, smin)
    amount = parse_number(df["salary_amount"])
    midpoint = (smin + smax) / 2
    amount = amount.fillna(midpoint).fillna(smin).fillna(smax)
    period = normalize_period(df["salary_period"])

    currency = df["salary_currency"].str.upper()
    currency = currency.where(currency.str.fullmatch(r"[A-Z]{3}", na=False))
    inferred_map: dict[str, str] = settings.currency.get("inferred_by_country", {})
    inferred = df["country"].map(inferred_map)
    use_inferred = currency.isna() & inferred.notna() & amount.notna()
    stats.currency_inferred = int(use_inferred.sum())
    df["currency_source"] = np.select(
        [currency.notna(), use_inferred], ["reported", "inferred_from_country"], "unknown"
    )
    currency = currency.fillna(inferred.where(use_inferred)).fillna("UNKNOWN")
    df["salary_currency"] = currency.astype("string")

    factor = period.map(lambda p: factors.get(p) if isinstance(p, str) else None).astype("float64")
    annual = amount * factor
    status = np.select(
        [amount.isna(), period.isna(), period.eq("year").fillna(False)],
        ["missing", "invalid", "reported"],
        "estimated",
    )
    issue = pd.Series(pd.NA, index=df.index, dtype="string")
    issue[amount.notna() & period.isna()] = "pay period unknown"
    non_positive = amount.notna() & (amount <= 0)
    implausible = (
        annual.notna() & currency.isin(checked_currencies) & ((annual < lo_ok) | (annual > hi_ok))
    )
    issue[non_positive] = "non-positive amount"
    issue[implausible & ~non_positive] = f"annual value outside plausible range [{lo_ok:,}–{hi_ok:,}]"
    bad = non_positive | implausible
    status = np.where(bad, "invalid", status)
    stats.salary_invalid = int((status == "invalid").sum())

    df["salary_period"] = period
    df["salary_amount"] = amount
    df["salary_min"] = smin
    df["salary_max"] = smax
    # Invalid values are kept for auditability; analytics only use 'reported'/'estimated'.
    df["salary_annual"] = annual
    df["salary_status"] = pd.Series(status, index=df.index, dtype="string")
    df["salary_issue"] = issue


def _explode_skills(df: pd.DataFrame, taxonomy: Taxonomy, stats: CleaningStats) -> pd.DataFrame:
    """Build the long job_skills table from the raw skills column."""
    unknown: dict[str, int] = {}
    job_ids: list[str] = []
    skill_ids: list[str] = []
    cache: dict[str, list[str]] = {}
    for job_id, raw in zip(df["job_id"], df["skills"], strict=True):
        if raw is None or raw is pd.NA or (isinstance(raw, float) and np.isnan(raw)):
            continue
        key = raw if isinstance(raw, str) else repr(raw)
        normalised = cache.get(key)
        if normalised is None:
            normalised = taxonomy.normalize_tokens(parse_skill_tokens(raw))
            cache[key] = normalised
        for sid in normalised:
            job_ids.append(job_id)
            skill_ids.append(sid)
            if sid not in taxonomy.skills:
                unknown[sid] = unknown.get(sid, 0) + 1
    stats.unknown_skill_tokens = dict(sorted(unknown.items(), key=lambda kv: -kv[1])[:50])
    return pd.DataFrame({"job_id": job_ids, "skill_id": skill_ids}, dtype="string")
