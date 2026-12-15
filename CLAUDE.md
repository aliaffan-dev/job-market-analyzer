# CLAUDE.md — development instructions for JobScope

## Environment
- Python **3.11–3.12** (requires >=3.11; verified on 3.12.8, Windows). Use the project venv: `.venv\Scripts\python` (Windows) / `.venv/bin/python`.
- Install: `pip install -r requirements-dev.txt`. Pins live in `requirements.txt`; update both together and re-run tests.
- On Windows, always open text files with `encoding="utf-8"` (the default is cp1252 and breaks on non-ASCII).

## Commands
- Run app: `streamlit run app.py`
- Tests: `python -m pytest -q` (must stay green; never skip or delete failing tests to pass)
- Lint/format: `ruff check .` and `ruff format .` (CI-equivalent: `ruff format --check .`)
- Data: `python scripts/download_data.py`, `python scripts/build_database.py [--sample | --input FILE --name NAME]`, `python scripts/make_sample.py`

## Architecture rules
- Layers: `data/` (pipeline) → `db/` (DuckDB + filters) → `analytics/`, `nlp/`, `ml/`, `services/` → `ui/`. The UI never builds SQL itself; analytics functions take `(db, JobFilter, ...)`.
- All user input reaches SQL **only as bound parameters**. Column names used in SQL must come from whitelists (`GROUP_COLUMNS`, `distribution`).
- UI pages call analytics via `ui.state.run(db, fn, *args)` (cached by db path + mtime). Arguments must be hashable (use tuples, not lists). Functions passed to `run` must live in an importable module, not in a page script.
- Never write to a widget's session-state key after the widget rendered; use `state.request_dataset_switch()` + `st.rerun()` patterns.
- Database writes go through `db.database.write_database` (atomic temp-file + rename).

## Data honesty rules (do not weaken)
- Never compare salaries across currencies. `UNKNOWN` currency is never used in comparisons.
- Currency inference only via `config/settings.yaml: currency.inferred_by_country` and always flagged (`currency_source`).
- Estimated (annualised) salaries are opt-in and labelled; reported-only is the default.
- Inferred values (role, seniority) carry a `*_source` column. Don't invent data or metrics.
- Test fixtures are synthetic and must stay labelled as such (`tests/fixtures/README.md`).
- Do not describe rule-based extraction or TF-IDF as an LLM/AI understanding.

## Privacy
- Resume bytes are processed in memory only (`nlp/resume.py`); never write them to disk, log their content, or keep resume text in session state (only skill ids).

## Extending
- New skills/aliases: edit `config/skills_taxonomy.yaml` (ambiguous terms need `ambiguous: true` + `context_terms`), add extractor tests for true and false matches, then rebuild databases.
- New input column aliases: `jobscope/data/schema.py::GENERIC_ALIASES` + a test in `tests/test_ingestion_validation.py`.
- New page: add `jobscope/ui/pages/<name>.py`, register it in `app.py`, and add it to `tests/test_ui_smoke.py`.

## Git
- `data/raw/`, `data/processed/`, `.env`, `.venv/` are ignored. Only the licensed 10 % sample in `data/sample/` (with LICENSE + NOTICE) is committed.
- Keep `DEVELOPMENT_LOG.md` updated per phase (what changed, test results, blockers, next steps).
