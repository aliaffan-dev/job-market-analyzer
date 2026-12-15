# JobScope — Development Log

Concise record of phases, decisions, test results, blockers and next steps.
AI coding agents (Claude Code) assisted with implementation; the project owner is responsible
for review, validation and final decisions.

## Phase 0 — Environment inspection & plan (2026-11-14)

**Environment:** Windows 11, Python 3.10.11, Git 2.47.1. Target folder existed and was empty
(no user files at risk). Isolated virtualenv created at `.venv/`.

**Dataset selection (verified):**
- `lukebarousse/data_jobs` on Hugging Face — 785,741 real 2023 data-job postings, 17 columns,
  license declared as **Apache-2.0** on the dataset card. Downloaded over plain HTTPS
  (no login, no scraping by us). SHA-256 `635241ed…062436c` recorded in `config/settings.yaml`.
- Profiling findings that shaped the design:
  - No currency column → currency inferred only for US postings (labelled *inferred*);
    all other salaries are `UNKNOWN` currency and excluded from comparisons.
  - Salary present for ~2.8 % (annual) / ~1.4 % (hourly) of rows; hourly → annual is
    labelled *estimated* (×2080).
  - No job-description text → NLP works on titles + skill lists + user-provided text.
  - Source skill lists contain aliases (`golang`/`go`, `powerbi`/`power bi`) and likely
    false positives (`flow`, `word`, `wire`, `unify`…) → handled by the taxonomy.
  - 101 exact duplicate rows, 844 duplicates on (title, company, location, posted date).

**Plan (phases):**
1. Scaffold, config, logging, exceptions.
2. Data pipeline: ingestion → schema detection/validation → cleaning/normalisation →
   dedupe → quality report → DuckDB persistence (+ provenance metadata).
3. NLP: YAML skill taxonomy, rule-based extractor with ambiguity handling, resume text
   extraction (in-memory only), TF-IDF utilities.
4. Analytics (DuckDB SQL), skill-gap service, salary model (Ridge, cross-validated vs baseline).
5. Streamlit UI (9 pages), shared filters, exports, empty/loading/error states.
6. Docs, deployment prep, git init (commit contents shown before commit), final verification.

**Acceptance criteria:** all pages load against real & synthetic data; pytest + ruff pass;
pipeline reproducible from `scripts/`; README/architecture/data-dictionary complete; no
fabricated metrics.

## Phase 1 — Scaffold (done)
`pyproject.toml` (ruff/pytest config), pinned `requirements*.txt`, `.gitignore`, `.env.example`,
`config/settings.yaml`, `jobscope/config.py`, `logging_setup.py` (key=value logs), `exceptions.py`.

## Phase 2 — Data pipeline (done)
`jobscope/data/*` (ingestion, schema, adapters, validation, cleaning, geo, quality, pipeline),
`jobscope/db/database.py` (atomic DuckDB writes, read-only thread-safe reads), `db/filters.py`
(parameterised SQL), `scripts/download_data.py`, `build_database.py`, `make_sample.py`.
- Full build: 785,741 → 775,252 postings in ~65 s processing / ~85 s total, peak RAM 1.93 GB (measured).
- Committed sample: 10 % uniform random (78,574 rows, 4.1 MB Parquet) + Apache-2.0 text + NOTICE.
- Decisions: dedupe on (title, company, location, posting **day**) — removes 10,387 cross-board
  reposts; currency inferred only for US (flagged); salary/inference counters computed after dedupe.

## Phase 3 — NLP (done)
YAML taxonomy (~250 skills, 13 categories, aliases, ambiguity + low-quality flags), rule-based
extractor with list-context rule for ambiguous terms, in-memory resume reader (PDF/DOCX/TXT),
TF-IDF ranking and class-based TF-IDF (replaced a first version whose output was dominated by
generic words/numbers).

## Phase 4 — Analytics, services, ML (done)
DuckDB SQL analytics (KPIs, salary by group/premium/trend, skills demand/role matrix/co-occurrence/
trend, locations), explorer (pagination, TF-IDF relevance, export), skill-gap scoring, Ridge salary
model with 5-fold CV vs. baselines. Fixed non-deterministic CV folds (DuckDB GROUP BY order) by
ordering training rows by `job_id`. Full data: MAE $26,079 / R² 0.389 vs per-role-median $30,470 / 0.188.

## Phase 5 — Streamlit UI (done)
9 pages, shared persistent sidebar filters, cached queries keyed by DB mtime, validated
colour-blind-aware palette, table views + CSV exports, empty/loading/error states.
Verified headless (AppTest, synthetic + full data, all pages 0.3–4.3 s uncached) and visually in a
real browser (Playwright screenshots). Browser testing found and fixed: LaTeX rendering of "$…$"
in a KPI, overlapping histogram labels/outlier bin, clipped header, truncated labels, and a
session-state crash when switching dataset after import.

## Phase 6 — Docs, deployment prep, verification (done)
README, `docs/ARCHITECTURE.md` (Mermaid), `DATA_DICTIONARY.md`, `DATASET.md`, `METHODS.md`,
project `CLAUDE.md`. Git repository initialised (branch `main`), **no commit made** — proposed
contents (95 files) listed for owner review; raw CSV, DuckDB files, `.venv`, `.env` excluded.

**Test results (2026-11-14, actually run):**
- Project venv: `pytest` → **222 passed**; `ruff check .` → all checks passed; `ruff format --check .` → 65 files formatted.
- Clean venv (fresh `python -m venv`, `pip install -r requirements-dev.txt`, Python 3.10.11): `pip check` OK, **222 passed**, ruff passed.

## Remaining / next steps (owner decisions)
1. Review and make the first commit (`git add -A && git commit`), then push to GitHub (not done — needs approval).
2. Deploy on Streamlit Community Cloud (main file `app.py`, Python 3.10) — **not deployed**; nothing is live.
3. Choose a license for the code (none added on the owner's behalf).
4. Replace README screenshot placeholders with real captures (`docs/screenshots/`).
5. Optional improvements: negation handling in skill extraction; dark-mode-specific chart steps;
   GitHub Actions CI running pytest + ruff.

**Blockers:** none.

## Phase 7 — Release preparation (2026-11-14, after owner approval of license/screenshots/prep)
- **License:** MIT `LICENSE` for original code (copyright holder: aliaffan-dev, set by the owner);
  dataset sample stays Apache-2.0 with its LICENSE + NOTICE; README documents the split.
- **Screenshots:** real captures of the running app on the full dataset (Playwright, 1440×1000):
  `docs/images/overview.png`, `explorer.png`, `salary.png`, `skills.png`, `skill_gap.png`
  (skill gap after pasting a fictional skills list). One capture retaken because it caught the
  app mid-render. README placeholders replaced.
- **Deployment prep (not deployed):** Linux cp310 wheel resolution for all pins OK; staged tree
  exported with `git checkout-index` and run with a clean venv → 222 tests passed, first-run
  bootstrap built the sample DB in 10.7 s, all pages OK, real server healthy, salary-model page
  matched documented sample metrics.
- **Git:** `.gitattributes` added (LF normalisation, binary data). 102 files staged; **no commit
  made** — awaiting owner approval. Audit: no secrets, no personal info/absolute paths, no
  caches/venv/databases/raw data staged; largest file = 4.1 MB licensed sample.

### Remaining (owner decisions)
1. Approve and create the first commit.
2. Push to GitHub and deploy to Streamlit Community Cloud — only after explicit approval.
3. Optional: CI workflow (pytest + ruff), negation handling in skill extraction, dark-mode-specific chart steps.

## Phase 8 — Publication (2026-11-14, each step approved by the owner)
- Commit `5cdd998` "Initial release: JobScope AI-Powered Job Market Analyzer" (102 files),
  author aliaffan-dev; pushed to https://github.com/aliaffan-dev/job-market-analyzer (`main`,
  normal push to an empty remote).
- Deployed by the owner to Streamlit Community Cloud on **Python 3.11**:
  https://job-market-analyzer-cfbthyiqf47cx5happ5mhti.streamlit.app/
- Pre-check: all pins resolve to Linux cp311 wheels. Live check (browser): all 9 pages load with no
  errors; Overview 78,460 postings / median $117,015; Salary model MAE $27,323, R² 0.33 (matches
  docs); skill-gap extraction works. Not exercised live: resume upload, CSV import.
- Docs updated: live URL, Python 3.10–3.11 support note.

### Remaining (optional)
- Run the test suite on Python 3.11 (only 3.10 tested locally) — e.g. a GitHub Actions matrix.
- Dark-mode-specific chart steps.

## Phase 9 — Negation handling, CI & DevContainer (committed)
- `3b6977f`: Added `.devcontainer/devcontainer.json`.
- `6f9fec6`: Recorded Streamlit Community Cloud deployment and live URL in `README.md`.
- `c17bf3f`: Added `.github/workflows/ci.yml` (Ruff lint/format check + pytest matrix).
- `4f5540e`: Added `jobscope/nlp/negation.py` (clause-scoped, NegEx-style rules integrated into `extractor.py`) and `tests/test_negation.py`.
- `dc8210b`: Updated `README.md` test count (275 tests).

## Phase 10 — Code Quality Audit Remediation (2026-12-15, uncommitted)
- **Audit Phase 1 (High severity):**
  - Fixed `Salary intelligence` (`jobscope/analytics/salary.py`, `jobscope/ui/pages/salary.py`) `KeyError` on `location`, `employment_type_primary`, and `source_platform` groupings, plus `is_remote` boolean label casing mismatch (`"true"`/`"false"` vs `"True"`/`"False"`).
  - Fixed `adapt_data_jobs` (`jobscope/data/adapters.py`) unconditional `salary_year_avg` fallback and whitespace/`"nan"` `salary_rate` normalization.
- **Audit Phase 2 (Medium severity):**
  - Hardened `Database` connection lifecycle (`jobscope/db/database.py`, `jobscope/ui/state.py`, `jobscope/ui/pages/data_pipeline.py`) with `Condition`-guarded close/lazy-reopen, `OSError` wrapping, `WeakSet` tracking, and cached metadata reads (shared `data/processed/` upload directory remains documented for single-user/demo scope).
  - Eliminated CV feature-selection leakage in `train_salary_model` (`jobscope/ml/salary_model.py`) by selecting top skills and states inside each training fold.
  - Added CSV formula-injection neutralization for string columns (`jobscope/services/export.py`), restored default Streamlit XSRF/CORS in `.devcontainer/devcontainer.json`, aligned `fully_qualified_share` `low_quality` exclusion (`jobscope/services/skill_gap.py`), bounded PDF/DOCX extraction (`jobscope/nlp/resume.py`), and added `AppTest` coverage for trained salary model and dataset import/replace.
- **Audit Phase 3 (Low severity & CI/Packaging M8):**
  - Enforced explicit `is_remote` precedence and negated-location handling (`jobscope/data/cleaning.py`), configured Explorer USD slider max from `plausible_annual_max` and added `job_id` relevance tie-breaker (`jobscope/ui/pages/explorer.py`, `jobscope/services/explorer.py`), exposed `SalaryModel.available_categories()` filtering infrequent-collapsed categories and fixed `"other"` coefficient slicing + `charts.histogram` marker indexing (`jobscope/ml/salary_model.py`, `jobscope/ui/pages/salary_model.py`, `jobscope/ui/charts.py`).
  - Completed `pyproject.toml` (`[build-system]` requiring `setuptools>=77`, SPDX `license = "MIT"`, `dynamic = ["dependencies"]` from `requirements.txt`, `requires-python = ">=3.11,<3.13"`), `MANIFEST.in`, pinned GitHub Actions to commit SHAs with `persist-credentials: false`, updated CI matrix to Python `3.11`–`3.12`, added `pypa/gh-action-pip-audit` CI job, `.github/dependabot.yml`, and `pytest-cov==7.1.0` (`--cov-fail-under=90`).
  - Remediated 42 transitive Pillow `12.3.0` advisories by upgrading `streamlit` (`1.65.0` → `1.68.0`) and pinning `pillow==13.0.0` (verified 0 `pip-audit` vulnerabilities).
  - Updated `docs/DATA_DICTIONARY.md`, `docs/METHODS.md` (re-measured post-M2 metrics), `README.md`, and `DEVELOPMENT_LOG.md`.
  - Deferred: Finding 11 (`skill_salary_premium` correlated subquery optimization).
