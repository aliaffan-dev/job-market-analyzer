"""Explainable salary model: evaluation, feature effects and an estimator."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from jobscope.data.geo import US_STATES
from jobscope.exceptions import JobScopeError
from jobscope.ml.salary_model import CATEGORICAL, SalaryModel, train_for_database
from jobscope.ui import charts, state
from jobscope.ui.components import (
    chart,
    dataset_badge,
    download,
    empty_state,
    fmt_money,
    kpi,
    page_setup,
)
from jobscope.ui.theme import PRIMARY, SERIES


@st.cache_resource(show_spinner=False, max_entries=4)
def _model(db_path: str, mtime: float) -> SalaryModel:
    del mtime
    return train_for_database(state.database_for(db_path), "USD")


db = page_setup(
    "Salary model",
    "Machine learning",
    "A transparent regression model that estimates annual USD salary from role, seniority, "
    "location and skills — evaluated against simple baselines.",
)
if db is None:
    st.stop()
dataset_badge(db)

try:
    with st.spinner("Training and cross-validating the model (first load only)…"):
        model = _model(str(db.path), state.file_mtime(db.path))
except JobScopeError as exc:
    empty_state("The model cannot be trained on this dataset", str(exc))
    st.stop()

report = model.report
st.markdown(
    f"**Ridge regression on log(salary)** · trained on **{report.n_train:,} reported annual salaries in "
    f"{report.currency}** (US postings) · {report.folds}-fold cross-validation · regularisation "
    f"α = {report.alpha:.2f}. Estimated (annualised hourly) and unknown-currency salaries are excluded."
)

st.subheader("How good is it?")
metrics = report.metrics.copy()
ours = metrics.loc["Ridge regression (this model)"]
role_base = metrics.loc["Baseline: median per role"]
c = st.columns(3)
kpi(
    c[0],
    "Mean absolute error",
    fmt_money(ours["MAE"]),
    f"Out-of-fold. Baseline 'median per role': {fmt_money(role_base['MAE'])}.",
)
kpi(c[1], "Median absolute error", fmt_money(ours["Median AE"]))
kpi(
    c[2],
    "R² (out-of-fold)",
    f"{ours['R²']:.2f}",
    f"Share of salary variance explained. Baseline per role: {role_base['R²']:.2f}.",
)
st.dataframe(
    metrics.style.format({"MAE": "${:,.0f}", "Median AE": "${:,.0f}", "R²": "{:.3f}"}),
    width="stretch",
)
st.caption(
    "Baselines are computed inside each fold from the training part only, so the comparison is fair. "
    "An R² well below 1 means much of the salary variation (company, exact location, negotiation, "
    "job content) is not captured by these features — treat estimates as rough ranges."
)

st.subheader("What drives the estimate?")
coefs = model.coefficients()
group_labels = {
    "role": "Role",
    "experience_level": "Seniority",
    "employment_type_primary": "Employment",
    "state_bucket": "US state",
    "skill": "Skill",
    "other": "Other",
}
coefs["label"] = (
    coefs["group"].map(group_labels).fillna(coefs["group"]) + ": " + coefs["feature"].astype(str)
)
show = (
    st.segmented_control(
        "Feature group", ["All", *group_labels.values()], default="All", key="coef_group"
    )
    or "All"
)
subset = coefs if show == "All" else coefs[coefs["group"].map(group_labels) == show]
subset = subset.reindex(subset["effect_pct"].abs().sort_values(ascending=False).index).head(30)
subset = subset.sort_values("effect_pct")
fig = go.Figure(
    go.Bar(
        x=subset["effect_pct"],
        y=subset["label"],
        orientation="h",
        marker={"color": [PRIMARY if v >= 0 else SERIES[7] for v in subset["effect_pct"]]},
        hovertemplate="<b>%{y}</b><br>Associated difference: %{x:+.1f}%<extra></extra>",
    )
)
fig.update_xaxes(
    title="Approx. % difference in salary, other features held fixed", ticksuffix="%", showgrid=True
)
chart(charts.finish(fig, max(320, 24 * len(subset) + 90), "Largest feature effects"), key="coefs")
st.caption(
    "Effects are exp(coefficient) − 1 on the log-salary scale, relative to the reference levels absorbed "
    "by the intercept. They are associations in this dataset — not causal effects (e.g. a skill can "
    "proxy for a better-paid employer)."
)
download(
    coefs.drop(columns=["label"]).round(4), "salary_model_coefficients", "Export coefficients (CSV)"
)

st.subheader("Estimate a salary")
with st.form("estimator"):
    levels = {c: [] for c in CATEGORICAL}
    prep = model.pipeline.named_steps["prep"]
    encoder = prep.named_transformers_["cat"]
    for col, cats in zip(CATEGORICAL, encoder.categories_, strict=True):
        levels[col] = [str(v) for v in cats]
    f1, f2, f3 = st.columns(3)
    role = f1.selectbox("Role", levels["role"])
    level = f2.selectbox(
        "Seniority",
        levels["experience_level"],
        index=levels["experience_level"].index("Not specified")
        if "Not specified" in levels["experience_level"]
        else 0,
    )
    employment = f3.selectbox(
        "Employment type",
        levels["employment_type_primary"],
        index=levels["employment_type_primary"].index("Full-time")
        if "Full-time" in levels["employment_type_primary"]
        else 0,
    )
    g1, g2 = st.columns([1, 2])
    state_code = g1.selectbox(
        "US state",
        ["(other / unknown)", *sorted(US_STATES)],
        format_func=lambda s: s if s.startswith("(") else f"{s} — {US_STATES[s]}",
    )
    remote = g1.checkbox("Remote position")
    skill_ids = model.skill_ids
    skills = g2.multiselect(
        "Skills (the model uses the most common skills only)",
        skill_ids,
        format_func=lambda s: model.skill_names.get(s, s),
    )
    submitted = st.form_submit_button("Estimate", type="primary", icon=":material/calculate:")
if submitted:
    pred = model.predict(
        role,
        level,
        employment,
        remote,
        None if state_code.startswith("(") else state_code,
        list(skills),
    )
    r = st.columns(3)
    kpi(r[0], "Estimated annual salary", fmt_money(pred["estimate"]))
    kpi(r[1], "Lower bound (10th pct.)", fmt_money(pred["low"]))
    kpi(r[2], "Upper bound (90th pct.)", fmt_money(pred["high"]))
    st.caption(
        "The range comes from the model's out-of-fold errors: about 80% of real salaries fell within it "
        "during cross-validation. States outside the 15 most common are pooled as “other”. "
        "This is an estimate from 2023 postings, not salary advice."
    )
