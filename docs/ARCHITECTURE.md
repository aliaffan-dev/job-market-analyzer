# Architecture

JobScope is a modular Python application: a reproducible **data pipeline** writes a **DuckDB**
database per dataset; **analytics**, **NLP**, **ML** and **service** modules query it; a
**Streamlit** multipage UI presents the results. There is no separate API server — Streamlit
calls the Python modules directly, which keeps deployment to a single process (no FastAPI needed).

## Diagram

```mermaid
flowchart LR
    subgraph Sources
        HF[(Hugging Face<br/>data_jobs.csv<br/>Apache-2.0)]
        SAMPLE[(data/sample<br/>10% Parquet sample)]
        UP[/User CSV / Parquet upload/]
    end

    subgraph Pipeline["jobscope/data — pipeline"]
        ING[ingestion.py<br/>read CSV/Parquet,<br/>encodings, errors]
        VAL[validation.py<br/>structure & row checks]
        ADP[adapters.py<br/>format detection,<br/>column mapping]
        CLN[cleaning.py<br/>normalise, dedupe,<br/>salary/currency rules,<br/>skills via taxonomy]
        QR[quality.py<br/>data-quality report]
    end

    TAX[[config/skills_taxonomy.yaml<br/>config/roles.yaml]]
    DB[(DuckDB file<br/>jobs · job_skills ·<br/>skills · metadata)]

    subgraph Logic["Query & logic layer"]
        FIL[db/filters.py<br/>parameterised WHERE]
        AN[analytics/*<br/>KPIs · salary ·<br/>skills · locations ·<br/>TF-IDF title terms]
        NLP[nlp/*<br/>extractor · resume ·<br/>tfidf]
        ML[ml/salary_model.py<br/>Ridge + CV]
        SV[services/*<br/>explorer · skill gap ·<br/>export · datasets]
    end

    UI[Streamlit UI<br/>app.py + ui/pages/*<br/>cached queries]

    HF -->|scripts/download_data.py<br/>SHA-256 verified| ING
    SAMPLE --> ING
    UP --> ING
    ING --> VAL --> ADP --> CLN --> QR
    TAX --> CLN
    QR -->|db/database.py<br/>atomic write| DB
    DB --> FIL --> AN & SV & ML
    TAX --> NLP
    NLP --> SV
    AN & SV & ML & NLP --> UI
```

## Layers and responsibilities

| Layer | Modules | Responsibility |
|---|---|---|
| Configuration | `jobscope/config.py`, `config/*.yaml`, `.streamlit/config.toml` | Settings, paths (relative to project root), taxonomy, role/seniority rules |
| Logging & errors | `logging_setup.py`, `exceptions.py` | Structured `key=value` logs; user-facing exception hierarchy (`JobScopeError`) |
| Ingestion | `data/ingestion.py` | Read CSV (encoding fallback, malformed detection) or Parquet from path or bytes |
| Validation | `data/validation.py` | Fatal structural checks; non-fatal row-level findings reported, not hidden |
| Adaptation | `data/adapters.py`, `data/schema.py` | Detect `data_jobs` vs generic format, map columns to the standard frame |
| Cleaning | `data/cleaning.py`, `data/geo.py` | Normalisation, de-duplication, salary/currency rules, role/seniority inference, skill normalisation |
| Quality | `data/quality.py` | Counts of every removal, fix and inference; missing-value profile; warnings |
| Persistence | `db/database.py` | Atomic DuckDB build (temp file + rename), read-only thread-safe query access |
| Query building | `db/filters.py` | `JobFilter` → parameterised SQL (no string interpolation of user input) |
| Analytics | `analytics/*.py` | DuckDB SQL: KPIs, salary statistics, skill demand, co-occurrence (Jaccard, lift), locations |
| NLP | `nlp/taxonomy.py`, `nlp/extractor.py`, `nlp/resume.py`, `nlp/tfidf.py` | Controlled-vocabulary skill extraction, in-memory resume parsing, TF-IDF ranking and class-based TF-IDF |
| ML | `ml/salary_model.py` | Ridge regression on log salary, cross-validated against baselines |
| Services | `services/*.py` | Explorer search/pagination/export, skill-gap scoring, dataset discovery/bootstrap, CSV export |
| UI | `app.py`, `ui/*.py`, `ui/pages/*.py` | Navigation, shared filters, caching, charts, empty/loading/error states |

## Key design decisions

1. **DuckDB, one file per dataset.** Columnar SQL on 775k postings answers every dashboard query
   in well under a second, with no server to run. Each import produces a new self-describing file
   (`metadata` table holds provenance and the quality report).
2. **Atomic writes.** Databases are built in `*.building.duckdb` and renamed into place, so a
   failed import never corrupts an existing dataset (tested).
3. **Read-only, cursor-per-query access.** The UI opens databases read-only; each query uses a new
   cursor created under a lock, which is safe across Streamlit's per-session threads.
4. **Caching keyed by file mtime.** `ui/state.run()` caches analytics results by
   `(db path, mtime, function, args)`, so rebuilding a database invalidates its cache automatically.
5. **Honesty enforced in code, not only in prose.** Salary functions require a single currency;
   estimated salaries need an explicit opt-in; small groups are flagged; inferred values carry a
   `*_source` column.
6. **Explainable NLP/ML.** Rules and linear models whose behaviour can be inspected and tested,
   instead of opaque models or paid APIs.
7. **No FastAPI.** The app has a single consumer (the Streamlit UI). An HTTP API would add a
   second process and deployment target without a current need. The service layer is plain
   Python and could be wrapped by an API later without changes.

## Runtime data flow on Streamlit Community Cloud

1. `app.py` starts; `services/datasets.ensure_default_dataset()` finds no database in
   `data/processed/` (git-ignored).
2. It builds `data_jobs_sample.duckdb` from the committed `data/sample/data_jobs_sample.parquet`
   with the same pipeline (~7 s), then serves it.
3. Uploaded datasets are written to the container's ephemeral disk and are lost on restart.
