"""Headless smoke tests: every page renders without exceptions and core controls work.

Uses Streamlit's AppTest against the SYNTHETIC fixture database (via JOBSCOPE_DB_PATH).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "jobscope" / "ui" / "pages"
PAGE_FILES = sorted(p.name for p in PAGES.glob("*.py") if p.name != "__init__.py")
TIMEOUT = 120


@pytest.fixture(autouse=True)
def _use_synthetic_db(monkeypatch, synthetic_build):
    monkeypatch.setenv("JOBSCOPE_DB_PATH", str(synthetic_build[1]))


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(PAGES / page), default_timeout=TIMEOUT)
    at.run()
    return at


def _assert_ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def test_all_pages_are_covered():
    assert set(PAGE_FILES) == {
        "about.py",
        "data_pipeline.py",
        "explorer.py",
        "locations.py",
        "overview.py",
        "salary.py",
        "salary_model.py",
        "skill_gap.py",
        "skills.py",
    }


@pytest.mark.parametrize("page", PAGE_FILES)
def test_page_renders(page):
    at = _run(page)
    _assert_ok(at)
    assert at.title, f"{page} has no title"


def test_entrypoint_runs():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT)
    at.run()
    _assert_ok(at)
    assert at.title[0].value == "Job market overview"


def test_overview_kpis_reflect_data():
    at = _run("overview.py")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Job postings"] == "16"
    assert metrics["Median salary (USD)"] == "$100,000"


def test_sidebar_role_filter_changes_kpis():
    at = _run("overview.py")
    role_box = next(w for w in at.sidebar.multiselect if w.label == "Role")
    role_box.set_value(["Data Analyst"]).run()
    _assert_ok(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Job postings"] == "7"
    assert metrics["Median salary (USD)"] == "$80,000"


def test_filter_with_no_results_shows_empty_state():
    at = _run("overview.py")
    at.sidebar.text_input[0].set_value("zzzz-no-such-job").run()
    _assert_ok(at)
    assert any("No postings match" in m.value for m in at.markdown)


def test_salary_estimated_toggle_and_grouping():
    at = _run("salary.py")
    assert {m.label: m.value for m in at.metric}["Salaries analysed"] == "9"
    at.toggle[0].set_value(True).run()
    _assert_ok(at)
    assert {m.label: m.value for m in at.metric}["Salaries analysed"] == "11"
    at.segmented_control[0].set_value("experience_level").run()
    _assert_ok(at)


def test_explorer_relevance_and_salary_filter():
    at = _run("explorer.py")
    at.selectbox(key="explorer_sort").set_value("relevance").run()
    at.text_input(key="explorer_query").set_value("pytorch").run()
    _assert_ok(at)
    at = _run("explorer.py")
    at.toggle(key="explorer_salary").set_value(True).run()
    _assert_ok(at)
    assert any("matching postings" in m.value for m in at.markdown)


def test_explorer_export_button():
    at = _run("explorer.py")
    at.button(key="explorer_prepare").click().run()
    _assert_ok(at)


def test_skill_gap_with_pasted_text():
    at = _run("skill_gap.py")
    at.text_area(key="gap_text").set_value("Skills: SQL, Excel, Tableau, Python").run()
    at.button(key="gap_extract_text").click().run()
    _assert_ok(at)
    assert set(at.session_state["gap_user_skills"]) >= {"sql", "excel", "tableau", "python"}
    assert any(m.label == "Coverage of top skills" for m in at.metric)


def test_skills_tabs_controls():
    at = _run("skills.py")
    at.toggle(key="skills_hide_low").set_value(False).run()
    _assert_ok(at)
    at.segmented_control(key="pairs_metric").set_value("lift").run()
    _assert_ok(at)


def test_salary_model_page_reports_untrainable_dataset():
    # The synthetic fixture has only 9 reported USD salaries: the page must explain, not crash.
    at = _run("salary_model.py")
    _assert_ok(at)
    assert any("cannot be trained" in m.value for m in at.markdown)
