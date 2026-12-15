"""Salary intelligence — one currency at a time, reported vs estimated made explicit."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from jobscope.analytics import salary
from jobscope.config import get_settings
from jobscope.ui import charts, state
from jobscope.ui.components import (
    chart,
    dataset_badge,
    download,
    empty_state,
    fmt_int,
    fmt_money,
    kpi,
    page_setup,
    table_view,
)
from jobscope.ui.theme import PRIMARY, SERIES

db = page_setup(
    "Salary intelligence",
    "Compensation",
    "Distributions and comparisons of annual pay. Statistics are always computed within a "
    "single currency.",
)
if db is None:
    st.stop()
dataset_badge(db)
flt = state.sidebar_filters(db)
min_n_default = int(get_settings().salary["min_group_size"])

coverage = state.run(db, salary.currency_coverage, flt)
currencies = state.run(db, salary.available_currencies, flt)
if not currencies:
    empty_state(
        "No salaries with a verifiable currency in this selection",
        "Salaries without a currency cannot be compared honestly. Broaden the filters "
        "(e.g. include United States postings) or import a dataset with a currency column.",
    )
    if not coverage.empty:
        table_view(coverage, "Salary coverage by currency")
    st.stop()

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 2, 1])
    currency = c1.selectbox(
        "Currency",
        currencies,
        key="salary_currency",
        help="Only currencies that are reported, or inferred from a documented country rule, appear here.",
    )
    include_est = c2.toggle(
        "Include estimated salaries (annualised hourly/daily pay)",
        value=False,
        key="salary_est",
        help="Estimated = reported hourly × 2080 (or daily × 260, …). Off = reported annual figures only.",
    )
    min_n = c3.number_input(
        "Min. observations per group",
        min_value=1,
        max_value=500,
        value=min_n_default,
        step=1,
        key="salary_min_n",
        help="Groups with fewer salaries are shown greyed out and not ranked.",
    )
statuses = salary.REPORTED_AND_ESTIMATED if include_est else salary.REPORTED
basis = "reported + estimated" if include_est else "reported only"

summary = state.run(db, salary.salary_summary, flt, currency, statuses)
if not summary["n"]:
    empty_state(
        "No salaries for this selection", "Try including estimated salaries or broadening filters."
    )
    st.stop()

cols = st.columns(4)
kpi(
    cols[0],
    "Salaries analysed",
    fmt_int(summary["n"]),
    f"{summary['n_estimated'] or 0:,} of them estimated."
    if include_est
    else "Reported annual figures only.",
)
kpi(cols[1], "Median", fmt_money(summary["median"], currency))
kpi(
    cols[2], "Mean", fmt_money(summary["mean"], currency), "The mean is pulled up by high outliers."
)
kpi(
    cols[3],
    f"Middle 50% ({currency})",
    f"{summary['p25'] / 1000:,.0f}k – {summary['p75'] / 1000:,.0f}k",
    f"25th to 75th percentile: {fmt_money(summary['p25'], currency)} to {fmt_money(summary['p75'], currency)}.",
)

unknown = coverage[coverage["currency"] == "UNKNOWN"]["jobs"].sum()
note = (
    f"Basis: {basis}, currency {currency}. "
    + (
        f"{unknown:,} salaries in this selection have no verifiable currency and are excluded. "
        if unknown
        else ""
    )
    + (
        "USD for this dataset is inferred from the posting country (United States); the source has "
        "no currency column."
        if currency == "USD"
        else ""
    )
)
st.caption(note)

values = state.run(db, salary.salary_values, flt, currency, statuses)
chart(
    charts.histogram(
        values["salary_annual"],
        title=f"Distribution of annual salary ({currency})",
        x_title=f"Annual salary ({currency})",
        markers={"Median": summary["median"], "Mean": summary["mean"]},
    ),
    key="hist",
)

st.subheader("Compare groups")
group_labels = salary.GROUP_COLUMNS
group = st.segmented_control(
    "Compare by",
    list(group_labels),
    format_func=group_labels.get,
    default="role",
    key="salary_group",
)
group = group or "role"
by_group = state.run(db, salary.salary_by_group, flt, group, currency, statuses, int(min_n), 25)
if by_group.empty:
    st.info("No groups to compare for this selection.")
else:
    enough = by_group[by_group["enough_data"]]
    left, right = st.columns([3, 2])
    with left:
        if enough.empty:
            st.info(
                f"No group has at least {min_n} salaries. Lower the minimum to see small groups."
            )
        else:
            fig = charts.bar_h(
                enough,
                "median",
                "group",
                title=f"Median annual salary by {group_labels[group].lower()}",
                x_title=f"Median ({currency})",
                hover={"n": "Salaries", "p25": "25th pct", "p75": "75th pct"},
            )
            chart(fig, key="group_bar")
    with right:
        order = enough.sort_values("median", ascending=False)["group"].head(12).tolist()
        if order:
            subset = values.assign(group=salary.group_series(values, group))
            chart(
                charts.box_by_group(
                    subset[subset["group"].isin(order)],
                    "salary_annual",
                    "group",
                    order=order,
                    title="Spread (box = middle 50%)",
                    x_title=f"Annual salary ({currency})",
                ),
                key="group_box",
            )
    small = by_group[~by_group["enough_data"]]
    if not small.empty:
        st.caption(
            f"{len(small)} group(s) have fewer than {min_n} salaries and are not ranked: "
            + ", ".join(
                f"{g} (n={n})" for g, n in list(zip(small["group"], small["n"], strict=True))[:10]
            )
        )
    table = by_group.round({"median": 0, "mean": 0, "p25": 0, "p75": 0})
    table_view(table, "Group statistics table")
    download(
        table,
        f"salary_by_{group}",
        "Export group statistics (CSV)",
        note=f"Currency {currency}; basis: {basis}.",
    )

st.subheader("Skills associated with higher pay")
st.caption(
    "Median salary of postings that list a skill vs. postings (with skills) that don't. This is a "
    "descriptive association — skills cluster with roles and seniority, so it is not a causal effect. "
    "See **Salary model** for an estimate that controls for role, seniority and location."
)
premium = state.run(
    db, salary.skill_salary_premium, flt, currency, statuses, max(int(min_n), 20), 20
)
if premium.empty:
    st.info("Not enough salaries per skill for this selection.")
else:
    data = premium.sort_values("premium_pct")
    colors = [PRIMARY if v >= 0 else SERIES[7] for v in data["premium_pct"]]
    fig = go.Figure(
        go.Bar(
            x=data["premium_pct"],
            y=data["name"],
            orientation="h",
            marker={"color": colors},
            customdata=data[["n_with", "median_with", "median_without"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>Difference: %{x:+.1f}%<br>Postings with skill: %{customdata[0]:,}"
            "<br>Median with: %{customdata[1]:,.0f}<br>Median without: %{customdata[2]:,.0f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Median salary difference (%)", ticksuffix="%", showgrid=True)
    chart(
        charts.finish(
            fig, max(320, 26 * len(data) + 80), "Pay difference for postings listing each skill"
        ),
        key="premium",
    )
    table_view(premium.round(1), "Skill premium table")
    download(premium.round(2), "skill_salary_premium", "Export skill premium (CSV)")

trend = state.run(db, salary.salary_trend, flt, currency, statuses, int(min_n))
if len(trend) > 1:
    chart(
        charts.line(
            trend,
            "month",
            "median",
            title=f"Monthly median salary ({currency})",
            y_title=f"Median ({currency})",
        ),
        key="trend",
    )
