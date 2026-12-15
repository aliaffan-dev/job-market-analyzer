"""Analytics on the synthetic database with hand-computed expectations."""

from __future__ import annotations

import pandas as pd
import pytest

from jobscope.analytics import kpis, locations, salary, skills
from jobscope.db.filters import JobFilter

ALL = JobFilter()


def test_overview_kpis(synthetic_db):
    k = kpis.overview_kpis(synthetic_db, ALL)
    assert k.total_jobs == 16
    assert k.roles == 4
    assert k.jobs_with_salary == 12
    # Reported USD salaries: 60,70,80,90,100,120,130,140,150k -> median 100k
    assert k.salary_n == 9
    assert k.salary_median == 100000
    assert k.salary_mean == pytest.approx(104444.44, rel=1e-4)
    assert k.remote_share == pytest.approx(1 / 16)
    assert k.top_skill in {"Python", "SQL"}


def test_kpis_on_empty_selection(synthetic_db):
    k = kpis.overview_kpis(synthetic_db, JobFilter(roles=("Nonexistent",)))
    assert k.total_jobs == 0
    assert k.salary_median is None and k.top_skill is None and k.top_skill_share is None


def test_salary_never_mixes_currencies(synthetic_db):
    usd = salary.salary_summary(synthetic_db, ALL, "USD")
    assert usd["n"] == 9  # the Germany salary (UNKNOWN currency) is excluded
    unknown = salary.salary_summary(synthetic_db, ALL, "UNKNOWN")
    assert unknown["n"] == 1 and unknown["median"] == 70000
    assert salary.available_currencies(synthetic_db, ALL) == ["USD"]


def test_estimated_salaries_only_on_opt_in(synthetic_db):
    reported = salary.salary_summary(synthetic_db, ALL, "USD", salary.REPORTED)
    both = salary.salary_summary(synthetic_db, ALL, "USD", salary.REPORTED_AND_ESTIMATED)
    assert reported["n_estimated"] == 0
    assert both["n"] == 11 and both["n_estimated"] == 2


def test_salary_by_role(synthetic_db):
    frame = salary.salary_by_group(synthetic_db, ALL, "role", "USD", min_n=1).set_index("group")
    assert frame.loc["Data Analyst", "median"] == 80000
    assert frame.loc["Data Scientist", "median"] == 135000
    assert frame.loc["Data Scientist", "n"] == 4


def test_small_groups_are_flagged(synthetic_db):
    frame = salary.salary_by_group(synthetic_db, ALL, "role", "USD", min_n=5).set_index("group")
    assert bool(frame.loc["Data Analyst", "enough_data"]) is True
    assert bool(frame.loc["Data Scientist", "enough_data"]) is False


def test_group_column_whitelist(synthetic_db):
    with pytest.raises(ValueError):
        salary.salary_by_group(synthetic_db, ALL, "salary_annual; DROP TABLE jobs", "USD")


def test_empty_status_rejected(synthetic_db):
    with pytest.raises(ValueError):
        salary.salary_summary(synthetic_db, ALL, "USD", ())


def test_skill_premium(synthetic_db):
    frame = salary.skill_salary_premium(synthetic_db, ALL, "USD", min_n=2).set_index("skill_id")
    # Python postings: 80,90,100,120,130,140,150k (median 120k); without: 60,70k (median 65k)
    assert frame.loc["python", "median_with"] == 120000
    assert frame.loc["python", "median_without"] == 65000
    assert frame.loc["python", "premium_pct"] == pytest.approx((120000 / 65000 - 1) * 100)


def test_top_skills_shares(synthetic_db):
    frame = skills.top_skills(synthetic_db, ALL, n=50, exclude_low_quality=False).set_index(
        "skill_id"
    )
    # 15 postings list skills; python appears in 11 of them
    assert frame.loc["python", "jobs"] == 11
    assert frame.loc["python", "share"] == pytest.approx(11 / 15)
    assert "flow" in frame.index


def test_low_quality_skills_hidden_by_default(synthetic_db):
    frame = skills.top_skills(synthetic_db, ALL, n=50)
    assert "flow" not in set(frame["skill_id"])


def test_cooccurrence_metrics(synthetic_db):
    pairs = skills.cooccurrence(synthetic_db, ALL, top_n=10, min_pair=1)
    row = pairs[(pairs[["skill_a", "skill_b"]].apply(set, axis=1)) == {"Python", "SQL"}].iloc[0]
    n_jobs = 15
    expected_lift = row["together"] * n_jobs / (row["n_a"] * row["n_b"])
    assert row["lift"] == pytest.approx(expected_lift)
    assert row["jaccard"] == pytest.approx(
        row["together"] / (row["n_a"] + row["n_b"] - row["together"])
    )
    matrix = skills.cooccurrence_matrix(pairs)
    assert (matrix.values == matrix.values.T).all()


def test_cooccurrence_matrix_empty():
    assert skills.cooccurrence_matrix(pd.DataFrame()).empty


def test_role_skill_matrix(synthetic_db):
    wide = skills.role_skill_matrix(synthetic_db, ALL, top_n=5)
    # 7 Data Analyst postings list skills (5 US + India + Paris); 6 of them list SQL
    assert wide.loc["Data Analyst", "SQL"] == pytest.approx(6 / 7)
    assert ((wide >= 0) & (wide <= 1)).all().all()


def test_skill_trend(synthetic_db):
    trend = skills.skill_trend(synthetic_db, ALL, ["python"])
    assert set(trend["name"]) == {"Python"}
    assert trend["share"].between(0, 1).all()
    assert skills.skill_trend(synthetic_db, ALL, []).empty


def test_locations(synthetic_db):
    countries = locations.jobs_by_country(synthetic_db, ALL).set_index("country")
    assert countries.loc["United States", "jobs"] == 12  # includes the remote posting
    states = locations.salary_by_us_state(synthetic_db, ALL, min_n=1).set_index("us_state")
    assert states.loc["CA", "median"] == 70000
    assert states.loc["NY", "n"] == 2
    locs = locations.jobs_by_location(synthetic_db, ALL)
    assert "Remote" not in set(locs["location"])


def test_distribution_whitelist(synthetic_db):
    assert not kpis.distribution(synthetic_db, ALL, "employment_type_primary").empty
    with pytest.raises(ValueError):
        kpis.distribution(synthetic_db, ALL, "title")


def test_jobs_over_time_and_remote(synthetic_db):
    assert kpis.jobs_over_time(synthetic_db, ALL)["jobs"].sum() == 16
    remote = kpis.remote_distribution(synthetic_db, ALL).set_index("work_mode")
    assert remote.loc["Remote", "jobs"] == 1


def test_salary_values_support_all_group_columns(synthetic_db):
    values = salary.salary_values(synthetic_db, ALL, "USD", salary.REPORTED_AND_ESTIMATED)
    for group in salary.GROUP_COLUMNS:
        assert group in values.columns
        by_group = salary.salary_by_group(
            synthetic_db, ALL, group, "USD", salary.REPORTED_AND_ESTIMATED, min_n=1
        )
        labels = salary.group_series(values, group).dropna()
        assert not labels.empty
        assert set(labels) == set(by_group["group"])


def test_group_series_rejects_unknown_column(synthetic_db):
    values = salary.salary_values(synthetic_db, ALL, "USD")
    with pytest.raises(ValueError):
        salary.group_series(values, "title")


def test_group_series_normalises_boolean_and_preserves_na():
    frame = pd.DataFrame({"is_remote": pd.Series([True, False, pd.NA], dtype="boolean")})
    out = salary.group_series(frame, "is_remote")
    assert out.iloc[:2].tolist() == ["true", "false"]
    assert pd.isna(out.iloc[2])
