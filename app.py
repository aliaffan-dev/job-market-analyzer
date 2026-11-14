"""JobScope — Streamlit entry point.

Run locally:   streamlit run app.py
Streamlit Community Cloud: set the main file to ``app.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # make the local package importable on any host
    sys.path.insert(0, str(ROOT))

from jobscope.logging_setup import configure_logging  # noqa: E402

configure_logging()

st.set_page_config(
    page_title="JobScope — Job Market Analyzer",
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "JobScope — explainable job-market analytics (Streamlit + DuckDB)."},
)

PAGES = ROOT / "jobscope" / "ui" / "pages"
navigation = st.navigation(
    {
        "Market": [
            st.Page(
                PAGES / "overview.py", title="Overview", icon=":material/dashboard:", default=True
            ),
            st.Page(PAGES / "explorer.py", title="Job explorer", icon=":material/search:"),
            st.Page(PAGES / "salary.py", title="Salary intelligence", icon=":material/payments:"),
            st.Page(PAGES / "skills.py", title="Skill intelligence", icon=":material/psychology:"),
            st.Page(
                PAGES / "locations.py", title="Location intelligence", icon=":material/public:"
            ),
        ],
        "Tools": [
            st.Page(PAGES / "skill_gap.py", title="Skill gap analyzer", icon=":material/target:"),
            st.Page(
                PAGES / "salary_model.py", title="Salary model", icon=":material/model_training:"
            ),
        ],
        "Data": [
            st.Page(PAGES / "data_pipeline.py", title="Data pipeline", icon=":material/database:"),
            st.Page(PAGES / "about.py", title="Methods & about", icon=":material/info:"),
        ],
    }
)
st.sidebar.caption("JobScope · explainable job-market analytics")
navigation.run()
