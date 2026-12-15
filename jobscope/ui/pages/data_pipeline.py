"""Data pipeline: provenance, data-quality report and CSV import."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from jobscope.config import get_settings
from jobscope.data.pipeline import PROCESSING_STEPS, run_file_pipeline, safe_dataset_name
from jobscope.data.quality import QualityReport
from jobscope.data.schema import CANONICAL_COLUMNS, GENERIC_ALIASES, STANDARD_COLUMNS
from jobscope.exceptions import JobScopeError
from jobscope.services import datasets
from jobscope.services.export import to_csv_bytes
from jobscope.ui import state
from jobscope.ui.components import fmt_int, kpi, metadata, page_setup

settings = get_settings()
RESERVED = {settings.dataset["name"], f"{settings.dataset['name']}_sample"}
IMPORT_RESULT = "import_result"


def render_report(report: QualityReport, provenance: dict) -> None:
    """Show a quality report and provenance."""
    c = st.columns(4)
    kpi(c[0], "Rows in source", fmt_int(report.source_rows))
    kpi(c[1], "Postings kept", fmt_int(report.output_rows))
    kpi(c[2], "With skills", f"{report.jobs_with_skills_pct:.1f}%")
    usable = sum(
        v for k, v in report.salary_status_counts.items() if k in ("reported", "estimated")
    )
    kpi(c[3], "With usable salary", f"{100 * usable / max(report.output_rows, 1):.1f}%")
    for warning in report.warnings:
        st.warning(warning, icon=":material/warning:")
    left, right = st.columns(2)
    with left:
        st.markdown("**Rows removed**")
        st.dataframe(
            pd.DataFrame(
                [(k.replace("_", " "), v) for k, v in report.dropped.items()],
                columns=["reason", "rows"],
            ),
            hide_index=True,
        )
        st.markdown("**Corrections & inferences (flagged in the data)**")
        st.dataframe(
            pd.DataFrame(
                [(k.replace("_", " "), v) for k, v in report.fixes.items()],
                columns=["step", "rows"],
            ),
            hide_index=True,
        )
    with right:
        st.markdown("**Missing values after cleaning (%)**")
        st.dataframe(
            pd.DataFrame(list(report.missing_pct.items()), columns=["column", "missing_%"]),
            hide_index=True,
        )
        st.markdown("**Salary status**")
        st.dataframe(
            pd.DataFrame(list(report.salary_status_counts.items()), columns=["status", "rows"]),
            hide_index=True,
        )
        if report.salary_currency_counts:
            st.markdown("**Usable salaries by currency**")
            st.dataframe(
                pd.DataFrame(
                    list(report.salary_currency_counts.items()), columns=["currency", "rows"]
                ),
                hide_index=True,
            )
    if report.unknown_skill_tokens:
        with st.expander(f"Skill tokens not in the taxonomy ({len(report.unknown_skill_tokens)})"):
            st.dataframe(
                pd.DataFrame(list(report.unknown_skill_tokens.items()), columns=["token", "rows"]),
                hide_index=True,
            )
    with st.expander("Column mapping used"):
        st.caption(f"Detected input format: **{report.input_format}**")
        st.dataframe(
            pd.DataFrame(
                list(report.column_mapping.items()), columns=["JobScope field", "source column"]
            ),
            hide_index=True,
        )
    with st.expander("Provenance record"):
        st.json(provenance, expanded=False)


db = page_setup(
    "Data pipeline",
    "Data engineering",
    "Where the data comes from, what the pipeline did to it, and how to import your own CSV.",
)

finished = st.session_state.pop(IMPORT_RESULT, None)
if finished:
    stem, report_dict, _ = finished
    st.success(
        f"Dataset **{stem}** imported ({report_dict['output_rows']:,} postings) and is now active. "
        "Its quality report is shown under *Current dataset*; the other pages now analyse it.",
        icon=":material/check_circle:",
    )

tab_current, tab_import, tab_schema = st.tabs(["Current dataset", "Import a CSV", "Schema & steps"])

with tab_current:
    if db is not None:
        meta = metadata(db)
        prov = meta.get("provenance", {})
        if prov.get("source_kind") == "public_dataset":
            st.info(
                f"**{prov.get('source_name')}** — license **{prov.get('license')}**. "
                f"{prov.get('attribution', '')} [Dataset page]({prov.get('source_page')})",
                icon=":material/verified:",
            )
        elif prov.get("source_kind") == "user_upload":
            st.info(
                f"User-imported dataset **{prov.get('source_name')}** (file: {prov.get('file_name')}).",
                icon=":material/upload_file:",
            )
        st.caption(
            f"Processed {prov.get('processed_at', '?')} · pipeline v{prov.get('pipeline_version', '?')} · "
            f"{prov.get('processing_seconds', '?')} s"
        )
        if "quality_report" in meta:
            render_report(QualityReport.from_dict(meta["quality_report"]), prov)

with tab_import:
    st.markdown(
        "Upload a CSV (or Parquet) of job postings. JobScope detects the **data_jobs** format "
        "automatically; any other file needs at least a **job title** column — other columns are "
        "matched by name (see *Schema & steps*). Nothing is uploaded to external services."
    )
    template = pd.DataFrame(columns=list(STANDARD_COLUMNS))
    st.download_button(
        "Download CSV template",
        to_csv_bytes(template),
        "jobscope_template.csv",
        "text/csv",
        icon=":material/description:",
        key="template",
    )
    if not datasets.get_settings().path("processed_dir").exists():
        datasets.get_settings().path("processed_dir").mkdir(parents=True, exist_ok=True)
    with st.form("import_form", clear_on_submit=False):
        upload = st.file_uploader("Job postings file", type=["csv", "parquet"], key="import_file")
        name = st.text_input("Dataset name", placeholder="e.g. my_postings_2024", max_chars=60)
        replace_existing = st.checkbox("Replace an existing imported dataset with the same name")
        submitted = st.form_submit_button(
            "Validate & import", type="primary", icon=":material/upload:"
        )
    st.caption(
        "On Streamlit Community Cloud imported datasets live on temporary storage and disappear when the "
        "app restarts. Run locally for permanent storage."
    )
    if submitted:
        max_mb = float(settings.upload["max_csv_mb"])
        try:
            if upload is None:
                raise JobScopeError("Choose a file first.")
            data = upload.getvalue()
            if len(data) > max_mb * 1024 * 1024:
                raise JobScopeError(f"The file is larger than {max_mb:g} MB.")
            stem = safe_dataset_name(name or upload.name.rsplit(".", 1)[0])
            if stem in RESERVED:
                raise JobScopeError(
                    f"'{stem}' is reserved for the bundled dataset. Choose another name."
                )
            # Note: uploaded DuckDB files share data/processed/ across concurrent sessions.
            target = settings.path("processed_dir") / f"{stem}.duckdb"
            if target.exists() and not replace_existing:
                raise JobScopeError(
                    f"A dataset named '{stem}' already exists. Tick “Replace…” to overwrite it."
                )
            if target.exists():
                state.close_all_databases()  # release file handles before replacing (Windows)
            with st.status("Importing…", expanded=True) as status:
                st.write("Reading, validating and cleaning…")
                result = run_file_pipeline(
                    data,
                    target,
                    {
                        "source_name": stem,
                        "source_kind": "user_upload",
                        "license": "provided by user",
                    },
                    filename=upload.name,
                )
                status.update(
                    label=f"Imported {result.report.output_rows:,} postings in {result.seconds}s",
                    state="complete",
                )
            state.close_all_databases()
            state.request_dataset_switch(target)
            st.session_state[IMPORT_RESULT] = (stem, result.report.to_dict(), result.provenance)
            st.rerun()
        except JobScopeError as exc:
            st.error(str(exc), icon=":material/error:")

with tab_schema:
    st.markdown("**Processing steps** (identical for the bundled dataset and uploads)")
    st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(PROCESSING_STEPS, start=1)))
    st.markdown("**Accepted input columns** (generic format, case-insensitive)")
    st.dataframe(
        pd.DataFrame(
            [
                {"field": f, "accepted names": ", ".join((f, *GENERIC_ALIASES.get(f, ())))}
                for f in STANDARD_COLUMNS
            ]
        ),
        hide_index=True,
    )
    st.markdown("**Processed schema** (DuckDB table `jobs`)")
    st.dataframe(
        pd.DataFrame(list(CANONICAL_COLUMNS.items()), columns=["column", "description"]),
        hide_index=True,
    )
