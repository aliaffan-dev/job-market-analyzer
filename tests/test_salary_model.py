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


def test_fold_feature_selection_has_no_test_leakage(monkeypatch):
    from jobscope.ml import salary_model as sm

    data = _synthetic_training(n=250, seed=7)
    # Give "leak_skill" 22 rows total, but fewer than 20 in at least one training fold.
    for i in range(22):
        data.at[i, "skills"] = set(data.at[i, "skills"]) | {"leak_skill"}

    seen_skill_cols: list[list[str]] = []
    real_build = sm._build_pipeline

    def spy_build(skill_cols: list[str]):
        seen_skill_cols.append(list(skill_cols))
        return real_build(skill_cols)

    monkeypatch.setattr(sm, "_build_pipeline", spy_build)
    fitted = sm.train_salary_model(data, folds=5, seed=7)
    fold_cols, final_cols = seen_skill_cols[:-1], seen_skill_cols[-1]
    # Because 22 rows are spread across folds, each 80% training split has <= 19 on average
    # (at least one fold must drop leak_skill), while the final model includes it (>= 20 total).
    assert any("skill::leak_skill" not in cols for cols in fold_cols)
    assert "skill::leak_skill" in final_cols
    assert "leak_skill" in fitted.skill_ids
    assert fitted.report.alpha > 0


def test_available_categories_excludes_infrequent_collapsed():
    data = _synthetic_training(n=220, seed=5)
    data.loc[0:1, "role"] = "Rare Quantum Analyst"
    data.loc[0:1, "employment_type_primary"] = "Temp work"
    fitted = train_salary_model(data)
    cats = fitted.available_categories()
    assert "Rare Quantum Analyst" not in cats["role"]
    assert "Temp work" not in cats["employment_type_primary"]
    assert {"Data Analyst", "Data Scientist"} <= set(cats["role"])


def test_coefficients_defensive_other_branch(model):
    import types

    prep = model.pipeline.named_steps["prep"]
    orig_names = prep.get_feature_names_out

    def patched_names():
        names = orig_names().tolist()
        names[0] = "cat__unmapped_feature"
        return np.array(names)

    model_copy = types.SimpleNamespace(
        pipeline=types.SimpleNamespace(
            named_steps={
                "prep": types.SimpleNamespace(get_feature_names_out=patched_names),
                "model": model.pipeline.named_steps["model"],
            }
        ),
        skill_names=model.skill_names,
    )
    from jobscope.ml.salary_model import SalaryModel

    coefs = SalaryModel.coefficients(model_copy)
    assert "unmapped_feature" in set(coefs["feature"])
    row = coefs.loc[coefs["feature"] == "unmapped_feature"].iloc[0]
    assert row["group"] == "other"
