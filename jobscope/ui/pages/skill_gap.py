"""Skill gap analyzer: compare your skills with role demand profiles."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from jobscope.analytics.skills import all_skills
from jobscope.config import get_settings
from jobscope.exceptions import ResumeParseError
from jobscope.nlp.extractor import get_extractor
from jobscope.nlp.resume import extract_resume_text
from jobscope.services import skill_gap
from jobscope.ui import charts, state
from jobscope.ui.components import (
    chart,
    dataset_badge,
    download,
    empty_state,
    fmt_pct,
    kpi,
    page_setup,
)
from jobscope.ui.theme import PRIMARY, SERIES

USER_SKILLS = "gap_user_skills"  # only skill ids are kept in session — never resume text
UPLOAD_NONCE = "gap_upload_nonce"
EXTRACTION = "gap_last_extraction"

db = page_setup(
    "Skill gap analyzer",
    "Career tool",
    "Enter your skills (or extract them from a resume) to see which roles fit best and what to learn next.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db, show_roles=False)
cfg = get_settings()

catalog = state.run(db, all_skills, True)
names = dict(zip(catalog["skill_id"], catalog["name"], strict=True))
taxonomy_names = {s.skill_id: s.name for s in get_extractor().taxonomy.skills.values()}
st.session_state.setdefault(USER_SKILLS, [])
st.session_state.setdefault(UPLOAD_NONCE, 0)


def add_skills(found: list[str], source: str) -> None:
    current = list(st.session_state[USER_SKILLS])
    new = [s for s in found if s not in current]
    st.session_state[USER_SKILLS] = current + new
    st.session_state["gap_picker"] = st.session_state[USER_SKILLS]
    st.toast(
        f"Added {len(new)} skill(s) from {source}." if new else f"No new skills found in {source}."
    )


st.subheader("1 · Your skills")
tab_pick, tab_text, tab_file = st.tabs(["Pick from list", "Paste text", "Upload resume"])
with tab_text:
    text = st.text_area(
        "Paste a skills section, CV text or LinkedIn summary",
        height=150,
        key="gap_text",
        max_chars=20_000,
        placeholder="e.g. Skills: Python, SQL, Power BI, AWS, Docker",
    )
    if st.button(
        "Extract skills from text", key="gap_extract_text", icon=":material/auto_awesome:"
    ):
        result = get_extractor().extract(text or "")
        st.session_state[EXTRACTION] = result.summary()
        add_skills(result.skill_ids, "your text")
with tab_file:
    st.caption(
        ":material/lock: **Privacy:** the file is read in memory only to extract skill names. It is "
        "not saved to disk, not logged and is discarded right after extraction — only the list of "
        "detected skills is kept for this browser session."
    )
    upload_error = st.session_state.pop("gap_upload_error", None)
    if upload_error:
        st.error(upload_error, icon=":material/error:")
    upload = st.file_uploader(
        "Resume (PDF, DOCX or TXT, max 5 MB)",
        type=cfg.upload["allowed_resume_types"],
        key=f"gap_upload_{st.session_state[UPLOAD_NONCE]}",
        help="Scanned/image-only PDFs contain no text and cannot be read.",
    )
    if upload is not None:
        try:
            with st.spinner("Reading resume…"):
                resume_text = extract_resume_text(
                    upload.name, upload.getvalue(), cfg.upload["max_resume_mb"]
                )
                result = get_extractor().extract(resume_text)
            del resume_text
            st.session_state[EXTRACTION] = result.summary()
            add_skills(result.skill_ids, "your resume")
        except ResumeParseError as exc:
            st.session_state["gap_upload_error"] = str(exc)
        finally:
            st.session_state[UPLOAD_NONCE] += 1  # drop the uploaded file from the session
        st.rerun()

with tab_pick:
    options = sorted(
        set(names) | set(st.session_state[USER_SKILLS]),
        key=lambda s: names.get(s, taxonomy_names.get(s, s)).lower(),
    )
    st.session_state.setdefault("gap_picker", st.session_state[USER_SKILLS])
    picked = st.multiselect(
        "Skills you have",
        options,
        key="gap_picker",
        format_func=lambda s: names.get(s, taxonomy_names.get(s, s)),
        placeholder="Start typing, e.g. Python",
    )
    st.session_state[USER_SKILLS] = list(picked)

extraction = st.session_state.get(EXTRACTION)
if extraction:
    with st.expander("How were these skills detected?", expanded=False):
        st.caption(
            "Rule-based matching against the skill taxonomy (not an AI model). *alias* = an unambiguous "
            "name or alias was found; *list_context* = an ambiguous term (e.g. “R”, “Go”) was accepted "
            "because it appeared in a list next to other skills. Review and edit the list above."
        )
        st.dataframe(pd.DataFrame(extraction), hide_index=True)
        if st.button("Forget extraction details", key="gap_forget"):
            st.session_state.pop(EXTRACTION, None)
            st.rerun()

user_skills = list(st.session_state[USER_SKILLS])
if not user_skills:
    empty_state(
        "Add a few skills to start", "Pick skills from the list, paste text or upload a resume."
    )
    st.stop()

st.subheader("2 · Role fit")
c1, c2 = st.columns([1, 2])
top_k = c1.slider(
    "Skills per role profile (top-K)",
    5,
    40,
    20,
    key="gap_topk",
    help="Coverage is measured against each role's K most demanded skills.",
)
c2.caption(
    "**Coverage** = demand-weighted share of a role's top-K skills you have (a skill required by 60% "
    "of postings counts more than one required by 5%). **Cosine** compares your skill vector with the "
    "role's full demand profile. Sidebar filters (country, seniority…) change the postings analysed."
)
with st.spinner("Comparing with role profiles…"):
    profiles = state.run(db, skill_gap.role_profiles, flt, True)
    matches = skill_gap.analyze_gap(
        profiles,
        user_skills,
        top_k=top_k,
        core=cfg.analysis["core_skill_share"],
        common=cfg.analysis["common_skill_share"],
    )
if not matches:
    empty_state("No role profiles for this selection", "Broaden the sidebar filters.")
    st.stop()

ranking = skill_gap.ranking_table(matches)
fig = go.Figure(
    go.Bar(
        x=ranking["coverage_pct"],
        y=ranking["role"],
        orientation="h",
        marker={"color": PRIMARY},
        customdata=ranking[["cosine_similarity", "postings_analysed"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>Coverage: %{x:.1f}%<br>Cosine: %{customdata[0]:.2f}"
        "<br>Postings analysed: %{customdata[1]:,}<extra></extra>",
    )
)
fig.update_xaxes(title="Demand-weighted coverage of top skills (%)", range=[0, 100], showgrid=True)
fig.update_yaxes(autorange="reversed")
chart(
    charts.finish(fig, max(300, 30 * len(ranking) + 80), "Roles ranked by skill coverage"),
    key="gap_rank",
)
download(ranking, "skill_gap_role_ranking", "Export role ranking (CSV)")

st.subheader("3 · Gap for a specific role")
role = st.selectbox("Role", [m.role for m in matches], key="gap_role")
match = next(m for m in matches if m.role == role)
qualified, total = state.run(db, skill_gap.fully_qualified_share, flt, role, tuple(user_skills))
k1, k2, k3 = st.columns(3)
kpi(k1, "Coverage of top skills", f"{100 * match.coverage:.0f}%")
kpi(
    k2,
    "Matched / top-K skills",
    f"{len(match.matched)} / {len(match.matched) + len(match.missing)}",
)
kpi(
    k3,
    "Postings you fully match",
    fmt_pct(qualified / total if total else None),
    f"{qualified:,} of {total:,} {role} postings list only skills you have.",
)

profile = pd.concat(
    [match.matched.assign(status="You have it"), match.missing.assign(status="Missing")]
).sort_values("share")
fig = go.Figure()
for status, color in (("You have it", PRIMARY), ("Missing", SERIES[1])):
    part = profile[profile["status"] == status]
    fig.add_trace(
        go.Bar(
            x=part["share"],
            y=part["name"],
            orientation="h",
            name=status,
            marker={"color": color},
            customdata=part[["tier"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>In %{x:.0%} of postings<br>Tier: %{customdata[0]}<extra>"
            + status
            + "</extra>",
        )
    )
fig.update_xaxes(
    title="Share of role postings mentioning the skill", tickformat=".0%", showgrid=True
)
fig.update_yaxes(categoryorder="array", categoryarray=profile["name"].tolist())
charts.finish(fig, max(320, 24 * len(profile) + 100), f"Top {top_k} skills for {role}")
fig.update_layout(
    showlegend=True, legend={"orientation": "h", "y": -0.12, "x": 0}, barmode="overlay"
)
chart(fig, key="gap_profile")

missing = match.missing.assign(share_pct=(match.missing["share"] * 100).round(1))
if missing.empty:
    st.success(
        f"You have all of the top {top_k} skills for {role}.", icon=":material/check_circle:"
    )
else:
    st.markdown("**What to learn next** (most demanded first):")
    for tier, label in (
        ("core", "Core (≥30% of postings)"),
        ("common", "Common (10–30%)"),
        ("niche", "Niche (<10%)"),
    ):
        items = missing[missing["tier"] == tier]
        if not items.empty:
            st.markdown(
                f"- *{label}:* "
                + ", ".join(
                    f"{n} ({p:.0f}%)"
                    for n, p in zip(items["name"], items["share_pct"], strict=True)
                )
            )
    download(
        missing[["name", "share_pct", "tier"]], f"skill_gap_{role}", "Export missing skills (CSV)"
    )
st.caption(
    "Demand shares come from postings in the current dataset and filters. They describe what "
    "employers listed in 2023 postings, not a guarantee of hiring outcomes."
)
