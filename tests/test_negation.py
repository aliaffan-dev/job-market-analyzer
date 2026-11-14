"""Negation handling in skill extraction: negative, positive and mixed sentences."""

from __future__ import annotations

import pytest

from jobscope.nlp.negation import find_negations


def _split(extractor, text):
    result = extractor.extract(text)
    return result.skill_ids, [n.match.skill_id for n in result.negated]


# ------------------------------------------------------------------ negated mentions
@pytest.mark.parametrize(
    ("text", "negated"),
    [
        ("No Java experience", ["java"]),
        ("Not familiar with Python", ["python"]),
        ("Never used SQL", ["sql"]),
        ("Java experience is not required", ["java"]),
        ("No Java experience required", ["java"]),
        ("I don't know Docker or Kubernetes", ["docker", "kubernetes"]),
        ("Without any Tableau knowledge", ["tableau"]),
        ("Python is not needed for this role", ["python"]),
        ("SQL isn't strictly necessary", ["sql"]),
        ("Lacking AWS certification", ["aws"]),
        ("No Java, Python or Scala experience", ["java", "python", "scala"]),
        ("Java and Python are not required", ["java", "python"]),
        ("Have never worked with Snowflake/Databricks", ["snowflake", "databricks"]),
    ],
)
def test_negated_mentions_are_not_counted(extractor, text, negated):
    affirmed, found_negated = _split(extractor, text)
    assert affirmed == []
    assert found_negated == negated


# ------------------------------------------------------------------ positive mentions
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Java experience required", ["java"]),
        ("Python is preferred", ["python"]),
        ("Experience with SQL is essential", ["sql"]),
        ("Java or Python experience", ["java", "python"]),
        ("Not only Python but also SQL", ["python", "sql"]),
        ("Python, no doubt, is essential", ["python"]),
        ("Skills include, but are not limited to, Python and SQL", ["python", "sql"]),
        ("Notable projects in Python", ["python"]),  # "Notable" is not "not"
        ("Knowledge of Python and SQL", ["python", "sql"]),
    ],
)
def test_positive_mentions_are_kept(extractor, text, expected):
    affirmed, negated = _split(extractor, text)
    assert affirmed == expected
    assert negated == []


# ------------------------------------------------------------------ mixed sentences
@pytest.mark.parametrize(
    ("text", "affirmed", "negated"),
    [
        ("No Java experience, but strong Python skills", ["python"], ["java"]),
        ("No Java experience and strong Python skills", ["python"], ["java"]),
        ("Experience with SQL, not Java", ["sql"], ["java"]),
        ("Python required; Java is not required.", ["python"], ["java"]),
        ("Python is preferred and Java is not required", ["python"], ["java"]),
        ("SQL isn't necessary, but Tableau is", ["tableau"], ["sql"]),
        ("Never used Kafka. Daily work in Python and SQL.", ["python", "sql"], ["kafka"]),
        ("No relocation, Python required", ["python"], []),
        # Real data_jobs titles found by scanning the dataset (previously over-negated):
        (
            "W2 only no C2C - Senior Data Engineer with Spark, Scala, GCP",
            ["spark", "scala", "gcp"],
            [],
        ),
        ("NO C2C - Power BI Business/Data Analyst", ["power bi"], []),
        ("Data Analyst (1-2yrs exp/No Exp/VBA/SQL)", ["vba", "sql"], []),
        ("Not remote – Python and SQL required", ["python", "sql"], []),
        ("Data-driven team, no Java", [], ["java"]),
        ("No relocation and Python required", ["python"], []),
        ("No experience or interest in Python", [], ["python"]),
        ("No travel required, Python experience essential", ["python"], []),
        ("No visa sponsorship. Python required.", ["python"], []),
        ("Not familiar with Docker\nKubernetes administration", ["kubernetes"], ["docker"]),
        ("Not familiar with Java (Python is my main language)", ["python"], ["java"]),
        ("Never used Java whereas Python is daily", ["python"], ["java"]),
    ],
)
def test_mixed_sentences(extractor, text, affirmed, negated):
    assert _split(extractor, text) == (affirmed, negated)


def test_same_skill_negated_then_affirmed_counts_once(extractor):
    result = extractor.extract("No Java experience yet. Java is required.")
    assert result.skill_ids == ["java"]
    assert result.negated_skill_ids == []  # affirmed elsewhere
    assert len(result.negated) == 1


def test_negated_only_skills_are_reported(extractor):
    result = extractor.extract("Python daily. Never used Rust or Scala.")
    assert result.skill_ids == ["python"]
    # Bare "Rust" is ambiguous and not detected here, but the disjunction keeps Scala negated.
    assert result.negated_skill_ids == ["scala"]


# ------------------------------------------------------------------ ambiguity handling preserved
def test_ambiguous_terms_still_need_list_context(extractor):
    assert _split(extractor, "Skills: Python, R, SQL") == (["python", "r", "sql"], [])
    assert _split(extractor, "I will not go to the store") == ([], [])  # "go" never matched


def test_ambiguous_terms_in_negated_list(extractor):
    # Python anchors the list context for R and Go; the negation then covers the whole list.
    assert _split(extractor, "Not familiar with Python, R or Go") == ([], ["python", "r", "go"])


def test_negated_anchor_still_enables_list_context(extractor):
    affirmed, negated = _split(extractor, "No Java. Skills: Python, R")
    assert affirmed == ["python", "r"] and negated == ["java"]


# ------------------------------------------------------------------ API & explainability
def test_negation_metadata(extractor):
    result = extractor.extract("Java experience is not required; never used SQL")
    by_id = {n.match.skill_id: n.negation for n in result.negated}
    assert by_id["java"].cue == "not required" and by_id["java"].direction == "after"
    assert by_id["sql"].cue == "never" and by_id["sql"].direction == "before"


def test_summary_excludes_negated(extractor):
    summary = extractor.extract("Python and SQL. No Java.").summary()
    assert [row["skill_id"] for row in summary] == ["python", "sql"]


def test_detection_can_be_disabled(extractor):
    result = extractor.extract("No Java experience", detect_negation=False)
    assert result.skill_ids == ["java"] and result.negated == ()


def test_find_negations_with_no_matches():
    assert find_negations("No Java experience", []) == {}


def test_long_gap_between_cue_and_skill_is_not_negated(extractor):
    text = "No problem at all for our very friendly team to support Python"
    assert _split(extractor, text) == (["python"], [])


def test_resume_fixture_unaffected(extractor, fixtures_dir):
    text = (fixtures_dir / "synthetic_resume.txt").read_text(encoding="utf-8")
    result = extractor.extract(text)
    assert set(result.skill_ids) >= {"python", "r", "sql", "tableau", "excel", "git", "docker"}
    assert result.negated == ()
