"""Cleaning & normalisation: salaries, currencies, duplicates, roles, skills."""

from __future__ import annotations

import pandas as pd
import pytest

from jobscope.data.adapters import to_standard_frame
from jobscope.data.cleaning import (
    clean_jobs,
    infer_role,
    infer_seniority,
    normalize_employment,
    parse_bool,
    parse_skill_tokens,
)
from jobscope.data.geo import parse_location
from jobscope.data.ingestion import read_table


def _clean(frame: pd.DataFrame, taxonomy):
    standard, _, _ = to_standard_frame(frame)
    return clean_jobs(standard, taxonomy)


@pytest.fixture(scope="module")
def dj(fixtures_dir, taxonomy):
    return _clean(read_table(fixtures_dir / "synthetic_data_jobs.csv"), taxonomy)


@pytest.fixture(scope="module")
def generic(fixtures_dir, taxonomy):
    return _clean(read_table(fixtures_dir / "synthetic_generic_multicurrency.csv"), taxonomy)


# ------------------------------------------------------------------ duplicates & counts
def test_row_accounting(dj):
    jobs, _, stats = dj
    assert stats.input_rows == 19
    assert stats.dropped_exact_duplicates == 1
    assert stats.dropped_missing_title == 1
    assert stats.dropped_key_duplicates == 1  # same title/company/location/day via another board
    assert len(jobs) == 16
    assert jobs["job_id"].is_unique


def test_job_ids_are_deterministic(fixtures_dir, taxonomy, dj):
    again, _, _ = _clean(read_table(fixtures_dir / "synthetic_data_jobs.csv"), taxonomy)
    assert again["job_id"].tolist() == dj[0]["job_id"].tolist()


def test_explicit_duplicate_ids_are_dropped(taxonomy):
    frame = pd.DataFrame({"id": ["1", "1"], "title": ["A", "B"], "company": ["X", "Y"]})
    jobs, _, stats = _clean(frame, taxonomy)
    assert len(jobs) == 1 and stats.dropped_duplicate_ids == 1


def test_key_dedupe_requires_company_and_date(taxonomy):
    # Same title/location but no company or date: not enough evidence of a duplicate.
    frame = pd.DataFrame(
        {
            "title": ["Data Analyst", "Data Analyst"],
            "location": ["Berlin", "Berlin"],
            "source": ["Board A", "Board B"],
        }
    )
    jobs, _, stats = _clean(frame, taxonomy)
    assert len(jobs) == 2 and stats.dropped_key_duplicates == 0


# ------------------------------------------------------------------ salary
def test_reported_and_estimated_salaries(dj):
    jobs, _, _ = dj
    by_status = jobs["salary_status"].value_counts().to_dict()
    assert by_status == {"missing": 4, "reported": 10, "estimated": 2}
    est = jobs[jobs["salary_status"] == "estimated"].sort_values("salary_annual")
    assert est["salary_annual"].tolist() == [104000.0, 124800.0]  # 50/h and 60/h x 2080
    assert set(est["salary_period"]) == {"hour"}


def test_currency_inferred_only_for_us(dj):
    jobs, _, stats = dj
    salaried = jobs[jobs["salary_status"].isin(["reported", "estimated"])]
    us = salaried[salaried["country"] == "United States"]
    assert (us["salary_currency"] == "USD").all()
    assert (us["currency_source"] == "inferred_from_country").all()
    de = salaried[salaried["country"] == "Germany"]
    assert de["salary_currency"].tolist() == ["UNKNOWN"]
    assert de["currency_source"].tolist() == ["unknown"]
    assert stats.currency_inferred == 11


def test_rate_without_amount_is_missing(dj):
    jobs, _, _ = dj
    paris = jobs[jobs["location"] == "Paris, France"].iloc[0]
    assert paris["salary_status"] == "missing"
    assert pd.isna(paris["salary_annual"])


def test_generic_salary_rules(generic):
    jobs, _, stats = generic
    rows = jobs.set_index("company")
    # range midpoint, reported currency
    assert rows.loc["Synthetic Co A", "salary_annual"] == 70000
    assert rows.loc["Synthetic Co A", "salary_currency"] == "EUR"
    assert rows.loc["Synthetic Co A", "currency_source"] == "reported"
    # swapped min/max is repaired
    assert stats.salary_range_swapped == 1
    assert rows.loc["Synthetic Co F", "salary_min"] == 70000
    assert rows.loc["Synthetic Co F", "salary_max"] == 90000
    # non-numeric min -> falls back to max only
    assert rows.loc["Synthetic Co E", "salary_annual"] == 100000
    # hourly -> estimated
    assert rows.loc["Synthetic Co G", "salary_status"] == "estimated"
    assert rows.loc["Synthetic Co G", "salary_annual"] == 50 * 2080
    # implausible USD annual salary flagged invalid, with a reason
    assert rows.loc["Synthetic Co I", "salary_status"] == "invalid"
    assert "plausible" in rows.loc["Synthetic Co I", "salary_issue"]
    # INR is outside the plausibility check list: not marked invalid
    assert rows.loc["Synthetic Co H", "salary_status"] == "reported"
    assert rows.loc["Synthetic Co H", "salary_currency"] == "INR"
    # no salary at all
    assert rows.loc["Synthetic Co D", "salary_status"] == "missing"


def test_amount_without_period_is_invalid(taxonomy):
    jobs, _, _ = _clean(pd.DataFrame({"title": ["X"], "salary": ["50000"]}), taxonomy)
    assert jobs.loc[0, "salary_status"] == "invalid"
    assert jobs.loc[0, "salary_issue"] == "pay period unknown"


def test_negative_salary_invalid(taxonomy):
    frame = pd.DataFrame(
        {"title": ["X"], "salary": ["-5"], "pay_period": ["year"], "currency": ["EUR"]}
    )
    jobs, _, _ = _clean(frame, taxonomy)
    assert jobs.loc[0, "salary_status"] == "invalid"


def test_currency_symbols_and_separators(taxonomy):
    frame = pd.DataFrame(
        {"title": ["X"], "salary": ["$85,000"], "pay_period": ["Yearly"], "currency": ["usd"]}
    )
    jobs, _, _ = _clean(frame, taxonomy)
    assert jobs.loc[0, "salary_annual"] == 85000
    assert jobs.loc[0, "salary_currency"] == "USD"


def test_invalid_currency_code_becomes_unknown(taxonomy):
    frame = pd.DataFrame(
        {
            "title": ["X"],
            "salary": ["100"],
            "pay_period": ["hour"],
            "currency": ["dollars"],
            "country": ["Canada"],
        }
    )
    jobs, _, _ = _clean(frame, taxonomy)
    assert jobs.loc[0, "salary_currency"] == "UNKNOWN"


# ------------------------------------------------------------------ roles, seniority, remote, location
def test_role_from_source_and_inferred(dj, generic):
    assert (dj[0]["role_source"] == "source").all()
    jobs, _, stats = generic
    assert stats.role_inferred == len(jobs)
    roles = dict(zip(jobs["company"], jobs["role"], strict=True))
    assert roles["Synthetic Co D"] == "Machine Learning Engineer"
    assert roles["Synthetic Co G"] == "Software Engineer"


@pytest.mark.parametrize(
    ("title", "role"),
    [
        ("Sr. Data Scientist", "Senior Data Scientist"),
        ("Data Analyst", "Data Analyst"),
        ("Gardener", None),
        ("Lead Data Engineer", "Senior Data Engineer"),
    ],
)
def test_infer_role(title, role):
    assert infer_role(title) == role


@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("Senior Data Analyst", "Senior"),
        ("Data Analyst Intern", "Intern"),
        ("Junior BI Dev", "Junior"),
        ("Head of Data", "Manager / Director"),
        ("Data Analyst", None),
        ("Principal Engineer", "Lead / Principal"),
    ],
)
def test_infer_seniority(title, level):
    assert infer_seniority(title) == level


def test_reported_experience_preferred(generic):
    jobs, _, _ = generic
    row = jobs.set_index("company").loc["Synthetic Co C"]
    assert row["experience_level"] == "Junior" and row["experience_source"] == "reported"


def test_remote_detection(dj, generic):
    jobs, _, _ = dj
    remote = jobs[jobs["is_remote"]]
    assert remote["location"].tolist() == ["Remote"]
    gjobs, _, _ = generic
    assert gjobs.set_index("company").loc["Synthetic Co G", "is_remote"]  # location "Remote"
    assert gjobs.set_index("company").loc["Synthetic Co B", "is_remote"]  # flag "yes"


def test_country_alias(generic):
    assert generic[0].set_index("company").loc["Synthetic Co D", "country"] == "United States"


@pytest.mark.parametrize(
    ("loc", "country", "expected"),
    [
        ("San Francisco, CA", "United States", ("San Francisco", "CA", "CA")),
        ("Bengaluru, Karnataka, India", "India", ("Bengaluru", "Karnataka", None)),
        ("London, UK", "United Kingdom", ("London", None, None)),
        ("Perth, WA, Australia", "Australia", ("Perth", "WA", None)),
        ("Texas", "United States", (None, "Texas", "TX")),
        ("Anywhere", "United States", (None, None, None)),
        ("Paris (+2 others)", "France", ("Paris", None, None)),
        (None, None, (None, None, None)),
    ],
)
def test_parse_location(loc, country, expected):
    assert parse_location(loc, country) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Full-time", "Full-time"),
        ("FULL_TIME", "Full-time"),
        ("Full-time and Part-time", "Full-time and Part-time"),
        ("contract", "Contractor"),
        ("Pekerjaan tetap", "Full-time"),
        ("", None),
        (None, None),
    ],
)
def test_normalize_employment(raw, expected):
    assert normalize_employment(raw) == expected


def test_parse_bool():
    out = parse_bool(pd.Series(["True", "no", "1", "maybe", None]))
    assert out.tolist()[:3] == [True, False, True]
    assert pd.isna(out.iloc[3]) and pd.isna(out.iloc[4])


# ------------------------------------------------------------------ skills
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("['python', 'sql']", ["python", "sql"]),
        ('["c++", "c#"]', ["c++", "c#"]),
        ("Python; SQL | Excel", ["Python", "SQL", "Excel"]),
        ("[]", []),
        (None, []),
        (float("nan"), []),
        (["a", "b"], ["a", "b"]),
        ("__import__('os').system('echo pwned')", ["__import__('os').system('echo pwned')"]),
    ],
)
def test_parse_skill_tokens(raw, expected):
    assert parse_skill_tokens(raw) == expected


def test_skills_are_normalised_and_unknown_tracked(dj, taxonomy):
    jobs, job_skills, stats = dj
    assert "go" in set(job_skills["skill_id"])  # from "golang"
    assert "power bi" in set(job_skills["skill_id"])  # from "powerbi"
    assert "golang" not in set(job_skills["skill_id"])
    assert stats.unknown_skill_tokens == {"foobar_tool": 1}
    assert not job_skills.duplicated().any()
    no_skills = jobs[jobs["company"] == "Synthetic Co 16"].iloc[0]
    assert no_skills["skill_count"] == 0 and pd.isna(no_skills["skills_text"])


def test_dates_parsed(dj, generic):
    jobs, _, _ = dj
    assert jobs["posted_date"].notna().all()
    assert jobs["posted_month"].min() == pd.Timestamp("2023-01-01")
    _, _, gstats = generic
    assert gstats.unparseable_dates == 1


def test_data_jobs_non_year_rate_does_not_annualize_year_avg(taxonomy):
    frame = pd.DataFrame(
        {
            "job_title_short": ["Data Analyst"] * 4,
            "job_title": ["Analyst A", "Analyst B", "Analyst C", "Analyst D"],
            "job_country": ["United States"] * 4,
            "salary_rate": ["month", "week", "day", "hour"],
            "salary_year_avg": ["90000", "90000", "90000", "90000"],
            "salary_hour_avg": ["", "", "", ""],
            "job_skills": ["['sql']"] * 4,
        }
    )
    jobs, _, _ = _clean(frame, taxonomy)
    assert (jobs["salary_status"] == "missing").all()
    assert jobs["salary_annual"].isna().all()


def test_data_jobs_whitespace_and_nan_rate_fall_back_to_year_avg(taxonomy):
    frame = pd.DataFrame(
        {
            "job_title_short": ["Data Analyst"] * 4,
            "job_title": ["Analyst 1", "Analyst 2", "Analyst 3", "Analyst 4"],
            "job_country": ["United States"] * 4,
            "salary_rate": ["   ", "nan", "NaN", "None"],
            "salary_year_avg": ["95000", "105000", "", "115000"],
            "job_skills": ["['sql']"] * 4,
        }
    )
    jobs, _, _ = _clean(frame, taxonomy)
    by_title = jobs.set_index("title")
    for title, expected in [
        ("Analyst 1", 95000.0),
        ("Analyst 2", 105000.0),
        ("Analyst 4", 115000.0),
    ]:
        assert by_title.loc[title, "salary_status"] == "reported"
        assert by_title.loc[title, "salary_period"] == "year"
        assert by_title.loc[title, "salary_annual"] == expected
    assert by_title.loc["Analyst 3", "salary_status"] == "missing"
    assert pd.isna(by_title.loc["Analyst 3", "salary_period"])


@pytest.mark.parametrize(
    ("is_remote_raw", "location", "expected"),
    [
        ("true", "Austin, TX", True),
        ("true", "Not remote - Austin, TX", True),
        ("false", "Remote", False),
        ("false", "Hybrid / Remote - New York, NY", False),
        ("", "Anywhere", True),
        ("", "Remote", True),
        ("", "Austin, TX (Remote)", True),
        ("", "Hybrid / Remote - Austin, TX", True),
        ("", "WFH", True),
        ("", "Not remote", False),
        ("", "Non-remote", False),
        ("", "Non remote - Seattle, WA", False),
        ("", "Not remote - New York, NY", False),
        ("", "Berlin, Germany", False),
        ("", None, False),
    ],
)
def test_remote_precedence_and_negated_locations(taxonomy, is_remote_raw, location, expected):
    frame = pd.DataFrame(
        {
            "title": ["Data Analyst"],
            "is_remote": [is_remote_raw],
            "location": [location],
        }
    )
    jobs, _, _ = _clean(frame, taxonomy)
    assert bool(jobs.loc[0, "is_remote"]) is expected
