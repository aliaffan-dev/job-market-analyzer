"""Job explorer: search, filter, inspect and export postings."""

from __future__ import annotations

import math
from dataclasses import replace

import pandas as pd
import streamlit as st

from jobscope.analytics.skills import all_skills
from jobscope.config import get_settings
from jobscope.services import explorer
from jobscope.ui import state
from jobscope.ui.components import dataset_badge, download, fmt_money, no_results, page_setup

db = page_setup(
    "Job explorer",
    "Search postings",
    "Search and filter individual postings. Combine sidebar filters with the options below.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db)
cfg = get_settings().analysis

skill_table = state.run(db, all_skills, False)
skill_names = dict(zip(skill_table["skill_id"], skill_table["name"], strict=True))

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 1, 1])
    required = c1.multiselect(
        "Must list all of these skills",
        options=skill_table["skill_id"].tolist(),
        format_func=lambda s: skill_names.get(s, s),
        placeholder="Any skills",
        key="explorer_skills",
    )
    sort_labels = {
        "newest": "Newest first",
        "oldest": "Oldest first",
        "salary_high": "Salary: high → low",
        "salary_low": "Salary: low → high",
        "title": "Title A–Z",
        "relevance": "Relevance (TF-IDF)",
    }
    sort = c2.selectbox(
        "Sort by",
        list(sort_labels),
        format_func=sort_labels.get,
        key="explorer_sort",
        help="Relevance ranks postings by TF-IDF similarity between your query and title + skills.",
    )
    query = ""
    if sort == "relevance":
        query = c3.text_input(
            "Relevance query",
            key="explorer_query",
            placeholder="e.g. machine learning pytorch",
            max_chars=200,
        )
    use_salary = (
        c3.toggle(
            "USD salary only",
            key="explorer_salary",
            help="Reported or estimated annual pay in USD (US postings).",
        )
        if sort != "relevance"
        else False
    )
    salary_range = None
    if use_salary:
        max_salary = int(get_settings().salary["plausible_annual_max"])
        salary_range = st.slider(
            "Annual salary range (USD)",
            0,
            max_salary,
            (0, max_salary),
            step=5_000,
            key="explorer_range",
            format="$%d",
        )

flt = replace(flt, required_skills=tuple(required))
if salary_range is not None:
    flt = replace(
        flt,
        salary_min=float(salary_range[0]),
        salary_max=float(salary_range[1]),
        salary_currency="USD",
    )
if sort.startswith("salary") and salary_range is None:
    st.caption(
        "Salary sorting orders by the annual amount whatever its currency (each row shows its "
        "currency). Enable “USD salary only” for a like-for-like ordering."
    )

page_size = int(cfg["explorer_page_size"])
total = state.run(db, explorer.count_jobs, flt)
if total == 0:
    no_results(flt)
    st.stop()
pages = max(1, math.ceil(total / page_size))
if st.session_state.get("explorer_page", 1) > pages:
    st.session_state["explorer_page"] = 1
top = st.columns([3, 1])
page = top[1].number_input(
    "Page", min_value=1, max_value=pages, value=1, step=1, key="explorer_page"
)

with st.spinner("Searching…"):
    result = state.run(
        db,
        explorer.search_jobs,
        flt,
        int(page),
        page_size,
        "newest" if sort == "relevance" else sort,
        query if sort == "relevance" else None,
        int(cfg["explorer_candidate_limit"]),
    )
top[0].markdown(f"**{result.total:,}** matching postings · page {int(page)} of {pages}")
if result.ranked and result.candidates_capped:
    st.caption(
        f"Relevance ranking was applied to the {cfg['explorer_candidate_limit']:,} most recent "
        "matching postings. Add filters to narrow the candidate set."
    )
if sort == "relevance" and not query:
    st.info("Type a relevance query to rank postings.")

rows = result.rows.copy()
rows["salary"] = [
    "—" if pd.isna(v) else f"{fmt_money(v, c)}{' (est.)' if s == 'estimated' else ''}"
    for v, c, s in zip(
        rows["salary_annual"], rows["salary_currency"], rows["salary_status"], strict=True
    )
]
columns = [
    "title",
    "company",
    "role",
    "location",
    "country",
    "is_remote",
    "employment_type",
    "experience_level",
    "posted_date",
    "salary",
    "skills_text",
]
if "relevance" in rows:
    columns.insert(0, "relevance")
event = st.dataframe(
    rows[columns],
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    key="explorer_table",
    column_config={
        "title": st.column_config.TextColumn("Title", width="large"),
        "company": "Company",
        "role": "Role",
        "location": "Location",
        "country": "Country",
        "is_remote": st.column_config.CheckboxColumn("Remote"),
        "employment_type": "Employment",
        "experience_level": "Seniority",
        "posted_date": st.column_config.DateColumn("Posted", format="YYYY-MM-DD"),
        "salary": st.column_config.TextColumn(
            "Annual salary",
            help="'(est.)' = annualised from hourly/daily pay. Currency shown when not USD.",
        ),
        "skills_text": st.column_config.TextColumn("Skills", width="large"),
        "relevance": st.column_config.ProgressColumn(
            "Relevance", min_value=0.0, max_value=1.0, format="%.2f"
        ),
    },
)

selected = event.selection.rows if event and hasattr(event, "selection") else []
if selected:
    job = rows.iloc[selected[0]]
    with st.container(border=True):
        st.subheader(job["title"])
        st.markdown(
            f"**{job['company'] or 'Unknown company'}** · {job['location'] or '—'} · {job['country'] or '—'}"
        )
        d1, d2, d3 = st.columns(3)
        d1.markdown(f"**Role:** {job['role']}  \n**Seniority:** {job['experience_level']}")
        d2.markdown(
            f"**Employment:** {job['employment_type'] or '—'}  \n**Remote:** {'Yes' if job['is_remote'] else 'No'}"
        )
        status = job["salary_status"]
        salary_note = {
            "reported": "reported annual figure",
            "estimated": f"estimated — annualised from {job['salary_period']}ly pay",
            "invalid": "present but unusable",
            "missing": "not disclosed",
        }.get(status, status)
        d3.markdown(
            f"**Salary:** {job['salary']}  \n*{salary_note}; currency "
            f"{job['salary_currency']} ({job['currency_source'].replace('_', ' ')})*"
        )
        st.markdown(f"**Skills:** {job['skills_text'] or '— none listed —'}")
        st.caption(
            f"Job board: {job['source_platform'] or '—'} · Posted {job['posted_date']:%Y-%m-%d}"
            if pd.notna(job["posted_date"])
            else f"Job board: {job['source_platform'] or '—'}"
        )
else:
    st.caption("Select a row to see posting details.")

st.divider()
max_rows = 100_000
if st.button(
    "Prepare CSV export of all matching postings", icon=":material/table:", key="explorer_prepare"
):
    with st.spinner("Preparing export…"):
        export = state.run(db, explorer.export_jobs, flt, max_rows)
    download(
        export,
        "job_postings",
        f"Download {len(export):,} postings (CSV)",
        note=f"Capped at {max_rows:,} rows. Salaries keep their currency and status columns.",
        key="explorer_download",
    )
