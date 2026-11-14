"""Skill intelligence: demand, role profiles, co-occurrence, trends and distinctive terms."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from jobscope.analytics import skills
from jobscope.analytics.text_insights import title_terms
from jobscope.ui import charts, state
from jobscope.ui.components import (
    chart,
    dataset_badge,
    download,
    no_results,
    page_setup,
    table_view,
)

db = page_setup(
    "Skill intelligence",
    "Skills demand",
    "Which skills employers ask for, how they combine, and how demand differs by role.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db)

with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    hide_low = c1.toggle(
        "Hide low-confidence skill tokens",
        value=True,
        key="skills_hide_low",
        help="Source tokens such as 'flow', 'word' or 'wire' are frequently false positives in the "
        "data_jobs skill lists; they are flagged in the taxonomy.",
    )
    top_n = c2.slider("Number of skills to show", 5, 40, 20, key="skills_top_n")

top = state.run(db, skills.top_skills, flt, top_n, hide_low)
if top.empty:
    no_results(flt)
    st.stop()

tab_demand, tab_roles, tab_pairs, tab_trend, tab_terms = st.tabs(
    ["Demand", "By role", "Co-occurrence", "Trends", "Title terms (TF-IDF)"]
)

with tab_demand:
    left, right = st.columns([3, 2])
    with left:
        chart(
            charts.bar_h(
                top,
                "share",
                "name",
                title="Share of postings mentioning each skill",
                x_title="Share of postings with skills",
                x_format=".0%",
                hover={"jobs": "Postings", "category_label": "Category"},
            ),
            key="top_skills",
        )
    with right:
        cats = state.run(db, skills.category_demand, flt, hide_low)
        chart(
            charts.bar_h(
                cats,
                "share",
                "category",
                title="Skill categories",
                x_title="Share of postings",
                x_format=".0%",
                hover={"jobs": "Postings", "distinct_skills": "Distinct skills"},
            ),
            key="cats",
        )
    st.caption("Shares use postings that list at least one skill as the denominator.")
    table_view(top.assign(share=(top["share"] * 100).round(1)), "Skill demand table")
    download(top, "top_skills", "Export skill demand (CSV)")

with tab_roles:
    matrix = state.run(db, skills.role_skill_matrix, flt, min(top_n, 20), hide_low)
    if matrix.empty:
        st.info("No role/skill data for this selection.")
    else:
        chart(
            charts.heatmap(matrix, title="Share of each role's postings mentioning a skill"),
            key="heat",
        )
        table_view((matrix * 100).round(1).reset_index(), "Role × skill table (%)")
        download((matrix * 100).round(2).reset_index(), "role_skill_matrix", "Export matrix (CSV)")
    shares = state.run(db, skills.role_skill_shares, flt, hide_low, 0.05)
    roles = sorted(shares["role"].unique()) if not shares.empty else []
    if roles:
        role = st.selectbox("Role profile", roles, key="skills_role")
        profile = shares[shares["role"] == role].head(top_n)
        chart(
            charts.bar_h(
                profile,
                "share",
                "name",
                title=f"Top skills for {role}",
                x_title="Share of postings",
                x_format=".0%",
                hover={"jobs": "Postings"},
            ),
            key="role_profile",
        )

with tab_pairs:
    pairs = state.run(db, skills.cooccurrence, flt, min(top_n, 25), hide_low, 5)
    if pairs.empty:
        st.info("Not enough co-occurring skills in this selection.")
    else:
        metric = (
            st.segmented_control(
                "Measure",
                ["jaccard", "lift"],
                default="jaccard",
                key="pairs_metric",
                format_func={"jaccard": "Jaccard (overlap)", "lift": "Lift (vs. independence)"}.get,
                help="Jaccard = postings with both / postings with either. Lift > 1 = appear together more "
                "often than if unrelated.",
            )
            or "jaccard"
        )
        matrix = skills.cooccurrence_matrix(pairs, metric)
        chart(
            charts.heatmap(
                matrix,
                title=f"Skill co-occurrence ({metric})",
                value_label=metric.title(),
                z_format=".2f",
            ),
            key="cooc",
        )
        names = sorted(set(pairs["skill_a"]) | set(pairs["skill_b"]))
        focus = st.selectbox("Skills most often paired with…", names, key="pairs_focus")
        partners = pd.concat(
            [
                pairs[pairs["skill_a"] == focus].rename(columns={"skill_b": "partner"}),
                pairs[pairs["skill_b"] == focus].rename(columns={"skill_a": "partner"}),
            ]
        ).sort_values("together", ascending=False)[["partner", "together", "jaccard", "lift"]]
        st.dataframe(partners.round(3), hide_index=True)
        download(pairs.round(4), "skill_pairs", "Export skill pairs (CSV)")

with tab_trend:
    options = top["skill_id"].tolist()
    names = dict(zip(top["skill_id"], top["name"], strict=True))
    picked = st.multiselect(
        "Skills (up to 6)",
        options,
        default=options[:3],
        max_selections=6,
        format_func=names.get,
        key="trend_skills",
    )
    trend = state.run(db, skills.skill_trend, flt, list(picked))
    if trend.empty:
        st.info("Pick at least one skill (trends need dated postings).")
    else:
        chart(
            charts.line(
                trend,
                "month",
                "share",
                color="name",
                title="Monthly share of postings",
                y_title="Share of postings",
                y_format=".0%",
            ),
            key="trend",
        )
        st.caption("Months with few postings are noisier; check the month totals in the table.")
        table_view(trend.round(4), "Trend table")

with tab_terms:
    st.caption(
        "Class-based TF-IDF on job titles: *tf* = share of a role's titles containing the word, "
        "*idf* = log(number of roles ÷ roles where the word is common). Words shared by every role "
        "(e.g. “data”) score zero, so the list shows what distinguishes each role. Computed on up to "
        "60,000 sampled titles. Classical NLP — no language model involved. Percentages = share of "
        "the role's titles containing the word."
    )
    with st.spinner("Computing TF-IDF…"):
        terms = state.run(db, title_terms, flt)
    if terms.empty:
        st.info("Need at least two roles with five or more postings.")
    else:
        wide = terms.assign(
            label=terms["term"]
            + " ("
            + (terms["share"] * 100).round(0).astype(int).astype(str)
            + "%)"
        ).pivot_table(index="rank", columns="group", values="label", aggfunc="first")
        st.dataframe(wide, hide_index=False)
        download(terms.round(4), "title_terms_tfidf", "Export title terms (CSV)")
