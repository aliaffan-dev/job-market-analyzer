"""Reusable UI building blocks: page setup, headers, KPI tiles, empty states, exports."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter
from jobscope.services.export import export_filename, to_csv_bytes
from jobscope.ui import state
from jobscope.ui.theme import inject_css


def page_setup(title: str, eyebrow: str, intro: str | None = None) -> Database | None:
    """Common page preamble: CSS, header, dataset picker. Returns the active DB or None."""
    inject_css()
    st.markdown(f'<div class="js-eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    if intro:
        st.caption(intro)
    state.dataset_selector()
    with st.spinner("Loading dataset…"):
        db = state.active_database()
    if db is None:
        empty_state(
            "No dataset available yet",
            "Import a CSV on the **Data pipeline** page, or build the bundled dataset with "
            "`python scripts/build_database.py --sample`.",
        )
    return db


def dataset_badge(db: Database) -> None:
    """Small provenance line under the header."""
    meta = state.run(db, _metadata)
    prov = meta.get("provenance", {})
    source = prov.get("source_name", db.path.stem)
    sample = prov.get("sample")
    parts = [f"Source: **{source}**"]
    if prov.get("license"):
        parts.append(f"License: {prov['license']}")
    if sample:
        parts.append(f"{int(sample['fraction'] * 100)}% random sample")
    st.caption(" · ".join(parts))


def _metadata(db: Database) -> dict:
    return db.metadata()


def metadata(db: Database) -> dict:
    return state.run(db, _metadata)


def empty_state(title: str, hint: str) -> None:
    st.markdown(
        f'<div class="js-empty" role="status"><h4>{html.escape(title)}</h4></div>',
        unsafe_allow_html=True,
    )
    st.info(hint, icon=":material/info:")


def no_results(flt: JobFilter) -> None:
    """Empty state for a filter that matches nothing."""
    empty_state(
        "No postings match the current filters",
        "Try removing a filter in the sidebar or use **Reset filters**."
        if not flt.is_empty()
        else "This dataset contains no postings.",
    )


def fmt_int(value: float | int | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{int(value):,}"


def fmt_money(value: float | None, currency: str = "USD") -> str:
    if value is None or pd.isna(value):
        return "—"
    symbol = {"USD": "$", "EUR": "€", "GBP": "£"}.get(currency, "")
    return f"{symbol}{value:,.0f}" + ("" if symbol else f" {currency}")


def fmt_pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}%"


def kpi(
    col: st.delta_generator.DeltaGenerator, label: str, value: str, help_text: str | None = None
) -> None:
    col.metric(label, value, help=help_text, border=True)


def chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, theme="streamlit", key=key, config={"displaylogo": False})


def download(
    frame: pd.DataFrame,
    name: str,
    label: str = "Export CSV",
    note: str | None = None,
    key: str | None = None,
) -> None:
    """CSV download button with an optional caveat shown next to it."""
    if frame is None or frame.empty:
        return
    st.download_button(
        label,
        data=to_csv_bytes(frame),
        file_name=export_filename(name),
        mime="text/csv",
        icon=":material/download:",
        key=key or f"dl_{name}",
        help=note,
    )


def table_view(frame: pd.DataFrame, label: str = "Show data table", **kwargs: object) -> None:
    """Collapsible accessible table alternative for a chart."""
    with st.expander(label):
        st.dataframe(frame, hide_index=True, **kwargs)
