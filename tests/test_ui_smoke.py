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
    at.number_input(key="salary_min_n").set_value(1).run()
    _assert_ok(at)
    for group in (
        "experience_level",
        "location",
        "employment_type_primary",
        "is_remote",
        "source_platform",
        "country",
        "us_state",
        "role",
    ):
        at.segmented_control[0].set_value(group).run()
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


def test_salary_model_page_trained_flow_and_estimator(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd

    from jobscope.data.pipeline import run_file_pipeline

    rng = np.random.default_rng(11)
    n = 220
    roles = rng.choice(["Data Analyst", "Data Scientist", "Data Engineer"], size=n)
    has_py = rng.random(n) < 0.6
    sal = np.where(roles == "Data Scientist", 130_000, 90_000) * np.where(has_py, 1.2, 1.0)
    raw = pd.DataFrame(
        {
            "job_title_short": roles,
            "job_title": [f"{r} {i}" for i, r in enumerate(roles)],
            "job_location": rng.choice(["San Francisco, CA", "New York, NY", "Austin, TX"], size=n),
            "job_via": "via Synthetic Board",
            "job_schedule_type": "Full-time",
            "job_work_from_home": rng.choice([True, False], size=n),
            "search_location": "United States",
            "job_posted_date": "2023-05-01 10:00:00",
            "job_no_degree_mention": False,
            "job_health_insurance": True,
            "job_country": "United States",
            "salary_rate": "year",
            "salary_year_avg": sal.round(0),
            "salary_hour_avg": "",
            "company_name": [f"Co {i}" for i in range(n)],
            "job_skills": ["['python', 'sql']" if p else "['sql', 'excel']" for p in has_py],
            "job_type_skills": "",
        }
    )
    csv_path = tmp_path / "train.csv"
    raw.to_csv(csv_path, index=False)
    db_path = tmp_path / "trained.duckdb"
    run_file_pipeline(
        csv_path, db_path, {"source_name": "trained_synth", "source_kind": "synthetic"}
    )

    monkeypatch.setenv("JOBSCOPE_DB_PATH", str(db_path))
    at = _run("salary_model.py")
    _assert_ok(at)
    metrics = {m.label: m.value for m in at.metric}
    assert "Mean absolute error" in metrics
    assert "R² (out-of-fold)" in metrics

    at.segmented_control(key="coef_group").set_value("Skill").run()
    _assert_ok(at)

    at.button[0].click().run()
    _assert_ok(at)
    metrics_after = {m.label: m.value for m in at.metric}
    assert "Estimated annual salary" in metrics_after
    assert "Lower bound (10th pct.)" in metrics_after
    assert "Upper bound (90th pct.)" in metrics_after


def test_data_pipeline_import_and_replace(monkeypatch, tmp_path, fixtures_dir, synthetic_build):
    import copy
    import shutil

    from jobscope.config import Settings, get_settings
    from jobscope.ui import state

    processed = tmp_path / "processed"
    processed.mkdir()
    shutil.copyfile(synthetic_build[1], processed / "seed_dataset.duckdb")

    raw_cfg = copy.deepcopy(get_settings().raw)
    raw_cfg["paths"]["processed_dir"] = str(processed)
    isolated = Settings(raw=raw_cfg)
    monkeypatch.delenv("JOBSCOPE_DB_PATH", raising=False)
    monkeypatch.setattr("jobscope.config.get_settings", lambda: isolated)
    monkeypatch.setattr("jobscope.services.datasets.get_settings", lambda: isolated)
    state.close_all_databases()

    try:
        csv_bytes = (fixtures_dir / "synthetic_generic_multicurrency.csv").read_bytes()
        at = _run("data_pipeline.py")
        _assert_ok(at)
        at.file_uploader[0].upload("custom.csv", csv_bytes, "text/csv")
        at.text_input[0].set_value("custom_ds")
        at.button[0].click().run()
        _assert_ok(at)
        assert (processed / "custom_ds.duckdb").exists()
        assert any("custom_ds" in s.value for s in at.success)

        # Now overwrite custom_ds while it is the active DB on Windows (tests close_all_databases).
        csv2 = (fixtures_dir / "synthetic_data_jobs.csv").read_bytes()
        at.file_uploader[0].upload("custom2.csv", csv2, "text/csv")
        at.text_input[0].set_value("custom_ds")
        at.checkbox[0].set_value(True)
        at.button[0].click().run()
        _assert_ok(at)
        assert any("16 postings" in s.value for s in at.success)
    finally:
        state.close_all_databases()


def test_explorer_salary_slider_uses_configured_max(monkeypatch, tmp_path):
    import pandas as pd

    from jobscope.config import get_settings
    from jobscope.data.pipeline import run_file_pipeline

    csv_path = tmp_path / "high_sal.csv"
    pd.DataFrame(
        {
            "title": ["Staff ML Engineer", "Data Analyst"],
            "country": ["United States", "United States"],
            "salary": ["750000", "90000"],
            "pay_period": ["year", "year"],
            "currency": ["USD", "USD"],
        }
    ).to_csv(csv_path, index=False)
    db_path = tmp_path / "high_sal.duckdb"
    run_file_pipeline(csv_path, db_path, {})

    monkeypatch.setenv("JOBSCOPE_DB_PATH", str(db_path))
    at = _run("explorer.py")
    at.toggle(key="explorer_salary").set_value(True).run()
    _assert_ok(at)
    slider = at.slider(key="explorer_range")
    assert slider.max == int(get_settings().salary["plausible_annual_max"])
    assert any("**2** matching postings" in m.value for m in at.markdown)


def test_histogram_supports_more_than_seven_markers():
    import pandas as pd

    from jobscope.ui import charts

    markers = {f"M{i}": 50_000 + i * 5_000 for i in range(10)}
    fig = charts.histogram(pd.Series([40_000, 80_000, 120_000]), markers=markers)
    assert len(fig.layout.shapes) == 10
