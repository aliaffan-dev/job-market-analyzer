"""Salary model on SYNTHETIC data with a known generating process."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jobscope.exceptions import JobScopeError
from jobscope.ml.salary_model import load_training_data, train_salary_model


def _synthetic_training(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Salary = 80k x role effect x 1.25 if python, with lognormal noise."""
    rng = np.random.default_rng(seed)
    roles = rng.choice(["Data Analyst", "Data Scientist"], size=n)
    has_python = rng.random(n) < 0.5
    base = np.where(roles == "Data Scientist", 120_000, 80_000)
    salary = base * np.where(has_python, 1.25, 1.0) * np.exp(rng.normal(0, 0.05, n))
    return pd.DataFrame(
        {
            "job_id": [f"s{i}" for i in range(n)],
            "role": roles,
            "experience_level": "Not specified",
            "employment_type_primary": "Full-time",
            "is_remote": False,
            "us_state": rng.choice(["CA", "NY", None], size=n),
            "salary_annual": salary,
            "skills": [{"python", "sql"} if p else {"sql"} for p in has_python],
        }
    )


@pytest.fixture(scope="module")
def model():
    return train_salary_model(_synthetic_training(), skill_names={"python": "Python", "sql": "SQL"})


def test_model_beats_baselines(model):
    metrics = model.report.metrics
    ours = metrics.loc["Ridge regression (this model)", "MAE"]
    assert ours < metrics.loc["Baseline: median per role", "MAE"]
    assert ours < metrics.loc["Baseline: overall median", "MAE"]
    assert metrics.loc["Ridge regression (this model)", "R²"] > 0.8


def test_model_recovers_known_effect(model):
    coefs = model.coefficients().set_index("feature")
    assert coefs.loc["Python", "effect_pct"] == pytest.approx(25, abs=3)
    assert coefs.loc["Python", "group"] == "skill"


def test_prediction_interval(model):
    pred = model.predict(
        "Data Scientist", "Not specified", "Full-time", False, "CA", ["python", "sql"]
    )
    assert pred["low"] < pred["estimate"] < pred["high"]
    assert pred["estimate"] == pytest.approx(150_000, rel=0.05)


def test_unseen_categories_do_not_crash(model):
    pred = model.predict("Astronaut", "Senior", "Volunteer", True, "ZZ", ["unknown-skill"])
    assert pred["estimate"] > 0


def test_too_little_data():
    with pytest.raises(JobScopeError, match="at least"):
        train_salary_model(_synthetic_training(n=50))


def test_load_training_data_uses_reported_usd_only(synthetic_db):
    data = load_training_data(synthetic_db, "USD")
    assert len(data) == 9  # 9 reported USD salaries; estimated and UNKNOWN excluded
    assert all(isinstance(s, set) for s in data["skills"])


def test_training_is_deterministic(synthetic_db):
    data = _synthetic_training(n=300, seed=3)
    pd.testing.assert_frame_equal(
        train_salary_model(data).report.metrics, train_salary_model(data).report.metrics
    )
    # Database rows come back in a fixed order, so CV folds are reproducible across runs.
    loaded = load_training_data(synthetic_db, "USD")
    assert loaded["job_id"].tolist() == sorted(loaded["job_id"].tolist())
