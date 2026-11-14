"""Skill extraction: true positives, false-match protection and ambiguous terms."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Skills: Python, R, SQL", ["python", "r", "sql"]),
        ("Go, Rust and Python", ["go", "rust", "python"]),
        ("Languages: Python | Go | Rust", ["python", "go", "rust"]),
        ("Proficient in C, C++ and Java", ["c", "c++", "java"]),
        ("C++ and C#", ["c++", "c#"]),
        ("Advanced Excel, SQL", ["excel", "sql"]),
        ("Apache Spark, Kafka", ["spark", "kafka"]),
        ("PostgreSQL and T-SQL", ["postgresql", "t-sql"]),
        ("SQL Server, SQL", ["sql server", "sql"]),
        ("Python-based ETL in PySpark", ["python", "pyspark"]),
        ("Experience with Node.js and nodejs", ["node.js"]),
        ("golang microservices on k8s", ["go", "kubernetes"]),
        ("Dashboards in PowerBI and Microsoft Excel.", ["power bi", "excel"]),
        ("scikit-learn, pandas and NumPy", ["scikit-learn", "pandas", "numpy"]),
    ],
)
def test_true_positives(extractor, text, expected):
    assert extractor.extract_ids(text) == expected


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("I will go to the store tomorrow.", "go"),
        ("python, Go home", "go"),
        ("I excel at communication", "excel"),
        ("She excels in teamwork, SQL and Python", "excel"),
        ("A spark of creativity with Python", "spark"),
        ("R&D lead using Python", "r"),
        ("JavaScript developer", "java"),
        ("PostgreSQL expert", "sql"),
        ("NoSQL stores", "sql"),
        ("C-level stakeholders, Python", "c"),
        ("The word count, Python", "word"),
        ("Go-to person for Python questions", "go"),
        ("Our workflow is great", "flow"),
        ("Swift delivery of Python projects", "swift"),
        ("Rust belt company, Python", "rust"),
    ],
)
def test_false_matches_are_rejected(extractor, text, forbidden):
    assert forbidden not in extractor.extract_ids(text)


def test_ambiguous_term_needs_a_confident_neighbour(extractor):
    # A bare "R" with no confident skill nearby is not enough evidence.
    assert extractor.extract_ids("Grade: R") == []


def test_ambiguous_terms_are_case_sensitive(extractor):
    assert "r" not in extractor.extract_ids("python, r, sql")
    assert "r" in extractor.extract_ids("Python, R, SQL")


def test_match_metadata_is_explainable(extractor):
    result = extractor.extract("Python, R and golang")
    by_id = {m.skill_id: m for m in result.matches}
    assert by_id["python"].method == "alias" and by_id["python"].confidence == "high"
    assert by_id["r"].method == "list_context" and by_id["r"].confidence == "medium"
    assert by_id["go"].matched_text == "golang"
    summary = {row["skill_id"]: row for row in result.summary()}
    assert summary["python"]["occurrences"] == 1


def test_occurrences_are_counted(extractor):
    summary = extractor.extract("Python here. Python there. SQL.").summary()
    assert {r["skill_id"]: r["occurrences"] for r in summary} == {"python": 2, "sql": 1}


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text(extractor, text):
    assert extractor.extract_ids(text) == []


def test_synthetic_resume(extractor, fixtures_dir):
    text = (fixtures_dir / "synthetic_resume.txt").read_text(encoding="utf-8")
    ids = extractor.extract_ids(text)
    assert set(ids) >= {"python", "r", "sql", "tableau", "excel", "git", "docker"}
    assert "go" not in ids  # "go to great lengths"
