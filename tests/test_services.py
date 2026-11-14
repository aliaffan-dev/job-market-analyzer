"""Explorer, skill-gap, export and TF-IDF services."""

from __future__ import annotations

import pandas as pd
import pytest

from jobscope.db.filters import JobFilter
from jobscope.nlp.tfidf import distinctive_terms, rank_documents
from jobscope.services import explorer, export, skill_gap


# ------------------------------------------------------------------ explorer
def test_pagination(synthetic_db):
    page1 = explorer.search_jobs(synthetic_db, JobFilter(), page=1, page_size=10)
    page2 = explorer.search_jobs(synthetic_db, JobFilter(), page=2, page_size=10)
    assert page1.total == 16 and len(page1.rows) == 10 and len(page2.rows) == 6
    assert set(page1.rows["job_id"]).isdisjoint(page2.rows["job_id"])


def test_salary_sort(synthetic_db):
    res = explorer.search_jobs(synthetic_db, JobFilter(), sort="salary_high", page_size=3)
    assert res.rows["salary_annual"].tolist() == [150000, 140000, 130000]


def test_relevance_ranking(synthetic_db):
    res = explorer.search_jobs(synthetic_db, JobFilter(), relevance_query="pytorch scientist")
    assert res.ranked
    assert res.rows.iloc[0]["title"] == "Senior Data Scientist"
    assert res.rows["relevance"].is_monotonic_decreasing


def test_export_and_options(synthetic_db):
    frame = explorer.export_jobs(synthetic_db, JobFilter(countries=("Germany",)))
    assert len(frame) == 1 and frame.iloc[0]["salary_currency"] == "UNKNOWN"
    opts = explorer.filter_options(synthetic_db)
    assert opts["roles"][0] == "Data Analyst"
    assert "United States" in opts["countries"]


def test_csv_export_bytes():
    data = export.to_csv_bytes(pd.DataFrame({"a": [1], "b": ["é"]}))
    assert data.startswith(b"\xef\xbb\xbf")
    assert "é" in data.decode("utf-8-sig")
    name = export.export_filename("Salary by Role!")
    assert name.startswith("jobscope_salary_by_role_") and name.endswith(".csv")


# ------------------------------------------------------------------ skill gap
@pytest.fixture()
def profiles() -> pd.DataFrame:
    rows = [
        ("Analyst", "sql", "SQL", 0.9),
        ("Analyst", "excel", "Excel", 0.6),
        ("Analyst", "tableau", "Tableau", 0.2),
        ("Analyst", "python", "Python", 0.05),
        ("Engineer", "python", "Python", 0.8),
        ("Engineer", "spark", "Spark", 0.5),
        ("Engineer", "sql", "SQL", 0.4),
        ("Engineer", "kafka", "Kafka", 0.15),
    ]
    frame = pd.DataFrame(rows, columns=["role", "skill_id", "name", "share"])
    frame["role_jobs"] = 100
    return frame


def test_gap_ranking(profiles):
    matches = skill_gap.analyze_gap(profiles, ["sql", "excel"])
    assert [m.role for m in matches] == ["Analyst", "Engineer"]
    analyst = matches[0]
    assert analyst.coverage == pytest.approx((0.9 + 0.6) / (0.9 + 0.6 + 0.2 + 0.05))
    assert analyst.missing["skill_id"].tolist() == ["tableau", "python"]
    assert analyst.missing["tier"].tolist() == ["common", "niche"]


def test_gap_all_skills_and_no_skills(profiles):
    full = skill_gap.analyze_gap(profiles, ["python", "spark", "sql", "kafka"])
    assert full[0].role == "Engineer" and full[0].coverage == pytest.approx(1.0)
    assert full[0].missing.empty
    none = skill_gap.analyze_gap(profiles, [])
    assert all(m.coverage == 0 and m.cosine == 0 for m in none)


def test_gap_top_k_limits_scope(profiles):
    matches = {m.role: m for m in skill_gap.analyze_gap(profiles, ["sql"], top_k=1)}
    assert matches["Analyst"].coverage == pytest.approx(1.0)
    assert matches["Engineer"].coverage == 0.0


def test_gap_empty_profiles():
    assert skill_gap.analyze_gap(pd.DataFrame(), ["sql"]) == []


def test_ranking_table(profiles):
    table = skill_gap.ranking_table(skill_gap.analyze_gap(profiles, ["sql"]))
    assert list(table["rank"]) == [1, 2]
    assert "SQL" in table.loc[0, "matched_skills"]


@pytest.mark.parametrize(
    ("share", "tier"), [(0.5, "core"), (0.3, "core"), (0.2, "common"), (0.01, "niche")]
)
def test_tiers(share, tier):
    assert skill_gap.tier(share) == tier


def test_gap_on_database(synthetic_db):
    profiles = skill_gap.role_profiles(synthetic_db, JobFilter(roles=("ignored",)))
    assert set(profiles["role"]) >= {"Data Analyst", "Data Scientist", "Data Engineer"}
    matches = skill_gap.analyze_gap(profiles, ["sql", "excel", "tableau"])
    assert matches[0].role == "Data Analyst"


def test_fully_qualified_share(synthetic_db):
    # Data Analyst postings with skills: 7. Fully covered by {sql, excel, tableau}: the two
    # US postings listing only sql/excel/tableau.
    qualified, total = skill_gap.fully_qualified_share(
        synthetic_db, JobFilter(), "Data Analyst", ["sql", "excel", "tableau"]
    )
    assert total == 7 and qualified == 2
    assert skill_gap.fully_qualified_share(synthetic_db, JobFilter(), "Data Analyst", [])[0] == 0


# ------------------------------------------------------------------ TF-IDF
def test_rank_documents():
    docs = ["data scientist python pytorch", "data analyst excel", "chef cooking"]
    scores = rank_documents("python scientist", docs)
    assert scores.argmax() == 0 and scores[2] == 0
    assert rank_documents("", docs).sum() == 0
    assert len(rank_documents("x", [])) == 0
    assert rank_documents("zzz", docs).sum() == 0


def test_rank_documents_keeps_special_tokens():
    scores = rank_documents("c++", ["c++ developer", "c developer"])
    assert scores[0] > scores[1]


def test_distinctive_terms():
    texts = ["data analyst excel"] * 5 + ["machine learning engineer pytorch"] * 5
    groups = ["A"] * 5 + ["B"] * 5
    terms = distinctive_terms(texts, groups, top_n=3, min_group_docs=5)
    top_b = terms[terms["group"] == "B"]["term"].tolist()
    assert "pytorch" in top_b and "excel" not in top_b


def test_distinctive_terms_needs_two_groups():
    assert distinctive_terms(["a b"] * 5, ["A"] * 5).empty
    assert distinctive_terms([], []).empty
