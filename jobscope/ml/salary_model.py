"""Explainable salary estimation model (scikit-learn Ridge regression on log salary).

Scope and honesty:
* Trained only on **reported annual** salaries in **one currency** (USD by default — US
  postings, currency inferred from country). Estimated/annualised pay is excluded.
* Features: role, seniority (inferred from title), employment type, remote flag, US state
  (top states, others pooled) and multi-hot indicators for the most common skills.
* Evaluated with 5-fold cross-validation against two baselines (global median and per-role
  median computed inside each fold). Metrics are reported in currency units.
* Coefficients on the log scale translate into approximate % effects, holding other features
  fixed. They describe associations in this dataset — **not causal effects**.
* Prediction intervals come from the empirical distribution of out-of-fold residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from jobscope.db.database import Database
from jobscope.exceptions import JobScopeError

CATEGORICAL = ["role", "experience_level", "employment_type_primary", "state_bucket"]
MIN_TRAINING_ROWS = 200
TOP_STATES = 15
TOP_SKILLS = 60


@dataclass
class ModelReport:
    """Cross-validated performance of the model and the baselines."""

    n_train: int
    currency: str
    folds: int
    metrics: pd.DataFrame  # model x (MAE, MedAE, R2)
    alpha: float
    residual_quantiles: tuple[float, float]  # multiplicative 10% / 90% residual ratios


@dataclass
class SalaryModel:
    """Fitted pipeline plus metadata needed for prediction and explanation."""

    pipeline: Pipeline
    skill_ids: list[str]
    skill_names: dict[str, str]
    top_states: list[str]
    report: ModelReport

    def _frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        return feature_frame(rows, self.skill_ids, self.top_states)

    def predict(
        self,
        role: str,
        experience_level: str,
        employment_type: str,
        is_remote: bool,
        us_state: str | None,
        skills: list[str],
    ) -> dict[str, float]:
        """Point estimate and an empirical 80% interval (10th–90th percentile)."""
        row = pd.DataFrame(
            [
                {
                    "role": role,
                    "experience_level": experience_level,
                    "employment_type_primary": employment_type,
                    "is_remote": is_remote,
                    "us_state": us_state,
                    "skills": set(skills),
                }
            ]
        )
        log_pred = float(self.pipeline.predict(self._frame(row))[0])
        point = float(np.exp(log_pred))
        lo_ratio, hi_ratio = self.report.residual_quantiles
        return {"estimate": point, "low": point * lo_ratio, "high": point * hi_ratio}

    def available_categories(self) -> dict[str, list[str]]:
        """Non-collapsed categories per categorical feature for UI selectors."""
        encoder = self.pipeline.named_steps["prep"].named_transformers_["cat"]
        infrequent_lists = getattr(encoder, "infrequent_categories_", [None] * len(CATEGORICAL))
        result: dict[str, list[str]] = {}
        for col, cats, infreq in zip(
            CATEGORICAL, encoder.categories_, infrequent_lists, strict=True
        ):
            dropped = set(infreq) if infreq is not None else set()
            kept = [str(v) for v in cats if v not in dropped]
            result[col] = kept or [str(v) for v in cats]
        return result

    def coefficients(self) -> pd.DataFrame:
        """Feature effects: approx. % change in salary associated with each feature."""
        prep: ColumnTransformer = self.pipeline.named_steps["prep"]
        model: RidgeCV = self.pipeline.named_steps["model"]
        names = prep.get_feature_names_out()
        rows = []
        for name, coef in zip(names, model.coef_, strict=True):
            kind, _, value = name.partition("__")
            if kind == "cat":
                column = next((c for c in CATEGORICAL if value.startswith(c + "_")), None)
                if column is not None:
                    feature, group = value[len(column) + 1 :], column
                else:
                    feature, group = value, "other"
            elif value.startswith("skill::"):
                sid = value.removeprefix("skill::")
                feature, group = self.skill_names.get(sid, sid), "skill"
            else:
                feature, group = value, "other"
            rows.append(
                {
                    "group": group,
                    "feature": feature,
                    "coef_log": float(coef),
                    "effect_pct": float((np.exp(coef) - 1) * 100),
                }
            )
        return pd.DataFrame(rows).sort_values("effect_pct", ascending=False).reset_index(drop=True)


def feature_frame(rows: pd.DataFrame, skill_ids: list[str], top_states: list[str]) -> pd.DataFrame:
    """Add model features (state bucket, numeric remote flag, skill indicators) to ``rows``."""
    frame = rows.copy()
    frame["state_bucket"] = frame["us_state"].where(
        frame["us_state"].isin(top_states), "Other / unknown"
    )
    frame["state_bucket"] = frame["state_bucket"].fillna("Other / unknown")
    frame["is_remote"] = frame["is_remote"].astype(float)
    skill_matrix = {
        f"skill::{sid}": frame["skills"].map(lambda s, sid=sid: float(sid in s))
        for sid in skill_ids
    }
    return pd.concat([frame, pd.DataFrame(skill_matrix, index=frame.index)], axis=1)


def load_training_data(db: Database, currency: str = "USD") -> pd.DataFrame:
    """Reported annual salaries in one currency, with each posting's skill set."""
    frame = db.query(
        """
        SELECT j.job_id, j.role, j.experience_level, coalesce(j.employment_type_primary, 'Not stated')
                   AS employment_type_primary,
               j.is_remote, j.us_state, j.salary_annual,
               coalesce(list(js.skill_id) FILTER (WHERE js.skill_id IS NOT NULL), []) AS skills
        FROM jobs j LEFT JOIN job_skills js ON js.job_id = j.job_id
        WHERE j.salary_status = 'reported' AND j.salary_currency = ? AND j.salary_annual > 0
        GROUP BY ALL
        ORDER BY j.job_id
        """,
        [currency],
    )
    frame["skills"] = frame["skills"].map(lambda v: set(v) if v is not None else set())
    return frame


def _build_pipeline(skill_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
            ("num", "passthrough", ["is_remote", *skill_cols]),
        ]
    )
    return Pipeline([("prep", prep), ("model", RidgeCV(alphas=np.logspace(-2, 3, 12)))])


def _select_features(train_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Select frequent skills and top US states using a training split only."""
    skill_counts: dict[str, int] = {}
    for skills in train_df["skills"]:
        for s in skills:
            skill_counts[s] = skill_counts.get(s, 0) + 1
    skill_ids = [
        s for s, n in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= 20
    ][:TOP_SKILLS]
    top_states = train_df["us_state"].dropna().value_counts().head(TOP_STATES).index.tolist()
    return skill_ids, top_states


def train_salary_model(
    data: pd.DataFrame,
    currency: str = "USD",
    folds: int = 5,
    seed: int = 42,
    skill_names: dict[str, str] | None = None,
) -> SalaryModel:
    """Fit and cross-validate the model. Raises if there is too little data."""
    if len(data) < MIN_TRAINING_ROWS:
        raise JobScopeError(
            f"Only {len(data)} reported {currency} salaries are available — at least "
            f"{MIN_TRAINING_ROWS} are needed to train a meaningful model."
        )
    y = np.log(data["salary_annual"].to_numpy(dtype=float))
    y_true = data["salary_annual"].to_numpy(dtype=float)

    oof = np.zeros(len(data))
    base_global = np.zeros(len(data))
    base_role = np.zeros(len(data))
    kfold = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in kfold.split(data):
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        fold_skills, fold_states = _select_features(train)
        fold_skill_cols = [f"skill::{s}" for s in fold_skills]
        train_features = feature_frame(train, fold_skills, fold_states)
        test_features = feature_frame(test, fold_skills, fold_states)
        pipe = _build_pipeline(fold_skill_cols)
        pipe.fit(train_features, y[train_idx])
        oof[test_idx] = np.exp(pipe.predict(test_features))
        global_median = float(train["salary_annual"].median())
        role_median = train.groupby("role")["salary_annual"].median()
        base_global[test_idx] = global_median
        base_role[test_idx] = test["role"].map(role_median).fillna(global_median).to_numpy()

    def _metrics(pred: np.ndarray) -> dict[str, float]:
        return {
            "MAE": mean_absolute_error(y_true, pred),
            "Median AE": median_absolute_error(y_true, pred),
            "R²": r2_score(y_true, pred),
        }

    metrics = pd.DataFrame(
        {
            "Baseline: overall median": _metrics(base_global),
            "Baseline: median per role": _metrics(base_role),
            "Ridge regression (this model)": _metrics(oof),
        }
    ).T
    ratios = y_true / oof
    skill_ids, top_states = _select_features(data)
    features = feature_frame(data, skill_ids, top_states)
    skill_cols = [f"skill::{s}" for s in skill_ids]
    final = _build_pipeline(skill_cols)
    final.fit(features, y)
    report = ModelReport(
        n_train=len(data),
        currency=currency,
        folds=folds,
        metrics=metrics,
        alpha=float(final.named_steps["model"].alpha_),
        residual_quantiles=(float(np.quantile(ratios, 0.10)), float(np.quantile(ratios, 0.90))),
    )
    return SalaryModel(final, skill_ids, dict(skill_names or {}), top_states, report)


def train_for_database(db: Database, currency: str = "USD") -> SalaryModel:
    """Load training data from ``db`` and train the model (skill display names included)."""
    names = db.query("SELECT skill_id, name FROM skills")
    skill_names = dict(zip(names["skill_id"], names["name"], strict=True))
    return train_salary_model(load_training_data(db, currency), currency, skill_names=skill_names)
