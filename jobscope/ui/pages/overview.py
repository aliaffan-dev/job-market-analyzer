"""Executive dashboard."""

from __future__ import annotations

import streamlit as st

from jobscope.analytics import kpis, skills
from jobscope.ui import charts, state
from jobscope.ui.components import (
    chart,
    dataset_badge,
    download,
    fmt_int,
    fmt_money,
    fmt_pct,
    kpi,
    no_results,
    page_setup,
    table_view,
)

db = page_setup(
    "Job market overview",
    "Executive dashboard",
    "Headline numbers for the postings that match the sidebar filters.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db)

with st.spinner("Computing KPIs…"):
    k = state.run(db, kpis.overview_kpis, flt, "USD")
if k.total_jobs == 0:
    no_results(flt)
    st.stop()

row1 = st.columns(4)
kpi(row1[0], "Job postings", fmt_int(k.total_jobs), "After cleaning and de-duplication.")
kpi(row1[1], "Roles", fmt_int(k.roles), "Standardised role families.")
kpi(row1[2], "Companies", fmt_int(k.companies))
kpi(row1[3], "Countries", fmt_int(k.countries), f"{k.locations:,} distinct non-remote locations.")
row2 = st.columns(4)
kpi(
    row2[0], "Remote share", fmt_pct(k.remote_share), "Postings flagged as remote / work from home."
)
kpi(
    row2[1],
    "Median salary (USD)",
    fmt_money(k.salary_median),
    f"Median of {k.salary_n:,} reported annual salaries in USD (US postings; currency inferred "
    "from country). Estimated and unknown-currency salaries are excluded.",
)
kpi(
    row2[2],
    "Postings with salary",
    fmt_pct(k.jobs_with_salary / k.total_jobs if k.total_jobs else None),
    f"{k.jobs_with_salary:,} postings carry reported or estimated pay in any currency.",
)
kpi(
    row2[3],
    "Top skill",
    k.top_skill or "—",
    f"Mentioned in {fmt_pct(k.top_skill_share)} of postings that list skills."
    if k.top_skill
    else "No skill data for this selection.",
)
if k.date_min is not None:
    st.caption(
        f"Postings dated {k.date_min:%d %b %Y} – {k.date_max:%d %b %Y}. "
        f"{fmt_pct(k.jobs_with_skills / k.total_jobs)} of postings list at least one skill "
        f"(average {k.avg_skills_per_job or 0:.1f} skills)."
    )

left, right = st.columns(2)
with left:
    roles = state.run(db, kpis.jobs_by_role, flt)
    chart(
        charts.bar_h(
            roles.assign(share_label=(roles["share"] * 100).round(1).astype(str) + "%"),
            "jobs",
            "role",
            title="Postings by role",
            x_title="Postings",
            hover={"share_label": "Share"},
        ),
        key="roles",
    )
    table_view(
        roles.assign(share=(roles["share"] * 100).round(1)).rename(columns={"share": "share_%"}),
        "Role table",
    )
with right:
    monthly = state.run(db, kpis.jobs_over_time, flt)
    if len(monthly) > 1:
        chart(
            charts.line(monthly, "month", "jobs", title="Postings per month", y_title="Postings"),
            key="monthly",
        )
    else:
        st.info("Not enough dated postings to show a monthly trend.")
    table_view(monthly, "Monthly table")

left, right = st.columns(2)
with left:
    top = state.run(db, skills.top_skills, flt, 15)
    if top.empty:
        st.info("No skill data for this selection.")
    else:
        chart(
            charts.bar_h(
                top.assign(share_pct=(top["share"] * 100).round(1)),
                "share",
                "name",
                title="Most requested skills",
                x_title="Share of postings",
                x_format=".0%",
                hover={"jobs": "Postings", "category_label": "Category"},
            ),
            key="skills",
        )
with right:
    types = state.run(db, kpis.distribution, flt, "employment_type_primary", 8)
    chart(
        charts.bar_h(types, "jobs", "value", title="Employment type", x_title="Postings"),
        key="types",
    )
    levels = state.run(db, kpis.distribution, flt, "experience_level", 10)
    chart(
        charts.bar_h(
            levels,
            "jobs",
            "value",
            title="Seniority (mostly inferred from titles)",
            x_title="Postings",
        ),
        key="levels",
    )

st.divider()
download(roles, "overview_roles", "Export role summary (CSV)")
st.caption(
    "Salary figures describe only postings that disclose pay. Seniority is inferred from job-title "
    "keywords when the source has no seniority field (“Not specified” = no keyword found)."
)
