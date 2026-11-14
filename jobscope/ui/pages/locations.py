"""Location intelligence."""

from __future__ import annotations

import streamlit as st

from jobscope.analytics import locations, salary
from jobscope.config import get_settings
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
    "Location intelligence",
    "Geography",
    "Where postings are, how remote they are, and how pay differs across US states.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db)

countries = state.run(db, locations.jobs_by_country, flt, 20)
if countries.empty or countries["jobs"].sum() == 0:
    no_results(flt)
    st.stop()

left, right = st.columns(2)
with left:
    chart(
        charts.bar_h(
            countries.assign(
                remote_pct=(countries["remote_share"] * 100).round(1).astype(str) + "%"
            ),
            "jobs",
            "country",
            title="Postings by country (top 20)",
            x_title="Postings",
            hover={"remote_pct": "Remote share"},
        ),
        key="countries",
    )
with right:
    cities = state.run(db, locations.jobs_by_location, flt, 20)
    if cities.empty:
        st.info("No non-remote locations in this selection.")
    else:
        chart(
            charts.bar_h(
                cities,
                "jobs",
                "location",
                title="Top locations (excluding remote)",
                x_title="Postings",
                hover={"country": "Country"},
            ),
            key="cities",
        )
st.caption(
    "Country comes from the source's country field; for remote (“Anywhere”) postings it reflects the "
    "country the posting was collected for, not where the employer is."
)
table_view(countries, "Country table")
download(countries, "postings_by_country", "Export country table (CSV)")

st.subheader("United States")
states = state.run(db, locations.jobs_by_us_state, flt)
if states.empty:
    st.info("No US postings with a resolvable state in this selection.")
else:
    c1, c2 = st.columns(2)
    with c1:
        chart(
            charts.us_states_map(
                states,
                "us_state",
                "jobs",
                title="Postings by state",
                value_label="Postings",
                value_format=",",
            ),
            key="map_jobs",
        )
    with c2:
        min_n = st.slider(
            "Minimum salaries per state",
            3,
            100,
            int(get_settings().salary["min_group_size"]),
            key="loc_min_n",
        )
        include_est = st.toggle("Include estimated salaries", value=False, key="loc_est")
        statuses = salary.REPORTED_AND_ESTIMATED if include_est else salary.REPORTED
        pay = state.run(db, locations.salary_by_us_state, flt, statuses, int(min_n))
        if pay.empty:
            st.info("No state reaches the minimum number of salaries.")
        else:
            chart(
                charts.us_states_map(
                    pay,
                    "us_state",
                    "median",
                    title="Median annual salary (USD)",
                    value_label="Median USD",
                    hover_n="n",
                ),
                key="map_pay",
            )
            table_view(pay.round(0), "State salary table")
            download(
                pay,
                "salary_by_us_state",
                "Export state salaries (CSV)",
                note="USD inferred from US location. Basis follows the include-estimated toggle.",
            )
    st.caption(
        "Salary comparison across countries is intentionally not shown: the source dataset does not "
        "state the currency of non-US salaries, so they cannot be compared without guessing."
    )

st.subheader("Remote work by role")
remote = state.run(db, locations.remote_share_by_role, flt)
chart(
    charts.bar_h(
        remote,
        "remote_share",
        "role",
        title="Share of remote postings by role",
        x_title="Remote share",
        x_format=".0%",
        hover={"jobs": "Postings"},
    ),
    key="remote_roles",
)
