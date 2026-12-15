# JobScope — AI-Powered Job Market Analyzer

JobScope analyzes **785,741 real 2023 data-job postings** to show salary trends, in-demand skills,
locations and personal skill gaps. Every number traces back to a documented, tested pipeline,
and the "AI" is **explainable classical NLP and machine learning**: rule-based skill extraction,
TF-IDF and a cross-validated regression model. No LLMs, API keys or paid services are involved.

> **Live demo:** [Open JobScope on Streamlit Cloud](https://job-market-analyzer-cfbthyiqf47cx5happ5mhti.streamlit.app/) (Streamlit Community Cloud, 10% data sample, Python 3.11).
> Verified working on 2026-11-14. Tests and lint pass (see [Testing](#testing)). The app may take a
> few seconds to wake up if it has been idle.

---

## Features

| Page | What it does |
|---|---|
| **Overview** | KPIs (postings, roles, companies, countries, remote share, median reported USD salary, salary coverage, top skill), postings by role, by month, top skills, employment type, seniority |
| **Job explorer** | Keyword search plus filters (role, country, seniority, employment type, remote, dates, required skills, USD salary range), sorting, **TF-IDF relevance ranking**, posting detail view, paginated table, CSV export |
| **Salary intelligence** | Distribution, median/mean/quartiles, comparisons by role, seniority, country, US state, employment type, remote and job board. Pick one currency at a time; estimated salaries are opt-in; small groups are flagged. Also: skill pay differences and monthly trend |
| **Skill intelligence** | Demand ranking, category demand, role × skill heatmap, role profiles, co-occurrence (Jaccard, lift), monthly skill trends, distinctive title terms per role (class-based TF-IDF) |
| **Location intelligence** | Postings by country and city, US state maps (postings, median USD salary), remote share by role |
| **Skill gap analyzer** | Pick skills, paste text or upload a resume (PDF/DOCX/TXT, processed in memory). Skills are extracted with explanations, roles are ranked by demand-weighted coverage, and missing skills are tiered core/common/niche. Also shows the share of postings you fully match |
| **Salary model** | Ridge regression evaluated against baselines with 5-fold CV, feature effects, and an estimator with an empirical 80% range |
| **Data pipeline** | Provenance, data-quality report and CSV/Parquet import with validation (stored as a new DuckDB dataset), plus the schema reference and a template |
| **Methods & about** | Methods, limitations, privacy and the AI-assistance disclosure |

Every chart has a table view, and most views export to CSV.

## Screenshots

These are real captures of the running app (`streamlit run app.py`) on the **full dataset**
(775,252 postings), taken on 2026-11-14 at 1440×1000. The hosted demo uses the 10% sample, so
its counts are about a tenth of these.

**Overview:** headline KPIs, postings by role and by month.
![Overview page](docs/images/overview.png)

**Job explorer:** filters, sorting, TF-IDF relevance ranking and the postings table.
![Job explorer page](docs/images/explorer.png)

**Salary intelligence:** reported USD salaries only by default, with median and mean marked.
![Salary intelligence page](docs/images/salary.png)

**Skill intelligence:** skill demand and category demand (low-confidence tokens hidden).
![Skill intelligence page](docs/images/skills.png)

**Skill gap analyzer:** roles ranked for the pasted skills “Python, SQL, Excel, Tableau, Power BI, Git”.
![Skill gap analyzer page](docs/images/skill_gap.png)

## Architecture

```mermaid
flowchart LR
    RAW[(data_jobs.csv<br/>or upload)] --> P[Pipeline<br/>ingest → validate → adapt →<br/>clean → quality report]
    TAX[[Skill taxonomy<br/>YAML]] --> P
    P --> DB[(DuckDB<br/>jobs · job_skills · skills · metadata)]
    DB --> A[Analytics SQL] & S[Services<br/>explorer · skill gap] & M[Salary model]
    TAX --> N[NLP<br/>extractor · resume · TF-IDF]
    A & S & M & N --> UI[Streamlit multipage UI]
```

The full diagram and design decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
job-market-analyzer/
├── app.py                     # Streamlit entry point (navigation)
├── config/                    # settings.yaml, skills_taxonomy.yaml, roles.yaml
├── jobscope/
│   ├── data/                  # ingestion, schema, adapters, validation, cleaning, geo, quality, pipeline
│   ├── db/                    # DuckDB persistence + parameterised filters
│   ├── analytics/             # KPIs, salary, skills, locations, TF-IDF title terms (SQL)
│   ├── nlp/                   # taxonomy, skill extractor, resume reader, TF-IDF
│   ├── ml/                    # salary model
│   ├── services/              # explorer, skill gap, export, dataset discovery
│   └── ui/                    # theme, charts, components, state, pages/*
├── scripts/                   # download_data.py, build_database.py, make_sample.py
├── data/raw/                  # downloaded raw data (git-ignored)
├── data/processed/            # DuckDB databases (git-ignored)
├── data/sample/               # 10% Apache-2.0 sample + LICENSE + NOTICE (committed)
├── tests/                     # pytest suite; tests/fixtures = SYNTHETIC data only
└── docs/                      # architecture, data dictionary, dataset, methods
```

## Technology stack

Python 3.11–3.12 · Streamlit 1.68 · pandas 2.3 · NumPy 2.2 · scikit-learn 1.7 · Plotly 7.1 ·
DuckDB 1.5 · PyArrow · PyYAML · pypdf · python-docx · pytest 9 · Ruff. Exact pins are in
`requirements.txt` and `requirements-dev.txt`.

## Dataset

* **Source:** [`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs)
  by Luke Barousse on Hugging Face, **Apache-2.0** license.
* 785,741 postings, 2023-01-01 to 2023-12-31. According to the dataset card, the author collected
  them from Google job search results. JobScope downloads the published file and does not scrape anything.
* After cleaning: **775,252 postings**. Removed: 101 exact duplicates, 10,387 same-day cross-board
  duplicates and 1 posting without a title.
* **Salary honesty:** about 4% of postings disclose pay. The source has **no currency column**, so
  USD is inferred only for US postings and flagged as inferred. Other salaries are marked
  `UNKNOWN` and never compared. Pay reported by the hour or day is labelled *estimated* when
  annualised, and it's excluded unless you opt in.
* The repo includes a **10% random sample** (`data/sample/`, 4.1 MB) with the Apache-2.0 license
  text and a NOTICE describing the changes, so the app runs anywhere without downloading 231 MB.

See [docs/DATASET.md](docs/DATASET.md) for provenance and checksums, and
[docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) for every column and rule.

## Setup (Python 3.11–3.12)

```bash
git clone <your-repo-url> job-market-analyzer
cd job-market-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt     # or requirements.txt for runtime only
```

No API keys or secrets are needed. `.env.example` lists the optional environment variables.

## Running

```bash
streamlit run app.py
```

On first start, if no database exists, the app builds `data/processed/data_jobs_sample.duckdb`
from the bundled sample (about 10 s).

**To use the full dataset:**

```bash
python scripts/download_data.py          # downloads 231 MB and verifies its SHA-256
python scripts/build_database.py         # builds data/processed/data_jobs.duckdb (~1.5 min, ~2 GB RAM peak)
streamlit run app.py                     # the full dataset is now the default; switch in the sidebar
```

**To import your own data:** use *Data pipeline → Import a CSV* in the app, or run
`python scripts/build_database.py --input file.csv --name my_dataset`. A job-title column is
required. Other columns are matched by name, and a template is available in the app.

## Testing

```bash
pytest            # 308 tests: unit, integration and headless UI smoke tests
ruff check .      # lint
ruff format --check .
```

The suite covers:
- Ingestion edge cases: empty files, header-only files, missing columns, malformed CSV, encodings, corrupt Parquet.
- Cleaning: duplicates, null and invalid salaries, multiple currencies, swapped ranges, implausible values, role and seniority inference, location parsing.
- Skill extraction: true positives, 15 false-match cases and ambiguous terms.
- Resume parsing: PDF, DOCX and TXT, errors, and a no-disk-write / no-logging privacy check.
- Database: atomic writes, read-only access and SQL-injection inertness.
- Analytics checked against hand-computed values, the skill gap scoring, and the salary model recovering a known synthetic effect and beating baselines.
- Every Streamlit page and its main controls (`streamlit.testing.AppTest`).

All test data is **synthetic** and labelled as such in `tests/fixtures/`.

## ML & NLP methods (summary)

* **Skill extraction:** controlled vocabulary from a YAML taxonomy, using token boundaries and
  longest-match resolution. Ambiguous terms (R, Go, C, Excel, Spark…) are accepted only inside
  lists next to other skills, and every match shows how it was found. Clause-scoped negation
  rules drop negated mentions (“No Java experience”, “Never used SQL”, “Java is not required”)
  and keep positive mentions in the same sentence (“No Java experience, but strong Python skills”).
  *Limitation:* the negation rules are short-range (distant or implicit negation is missed),
  and proficiency levels aren't extracted.
* **TF-IDF:** ranks explorer results by query similarity, and a class-based TF-IDF finds the
  distinctive title words for each role.
* **Skill gap:** demand-weighted coverage of each role's top-K skills, plus cosine similarity.
  This is a transparent rule, not a trained model.
* **Salary model:** Ridge regression on log salary, 5-fold CV. On the full data it gets
  MAE $26,067 and R² 0.389, against $30,470 and 0.188 for the per-role median baseline.
  The coefficients are associations, not causal effects.

Details, formulas and measured results are in [docs/METHODS.md](docs/METHODS.md).

## Limitations

* The data is a 2023 snapshot from one aggregator. It describes job postings, not hires or the whole labour market.
* Salary statistics cover only postings that disclose pay. Cross-country salary comparison is
  deliberately disabled because the source doesn't record currencies.
* Seniority is inferred from title keywords ("Not specified" when none match). Role labels come
  from the dataset author's classifier.
* The skill lists in the source contain keyword-extraction noise. Known noisy tokens are flagged and hidden by default.
* The salary model explains roughly a third to two-fifths of salary variance, so treat its ranges as rough.

## Deployment (Streamlit Community Cloud)

**Deployed** on Python 3.11: [job-market-analyzer…streamlit.app](https://job-market-analyzer-cfbthyiqf47cx5happ5mhti.streamlit.app/).

The live app was checked in a browser on 2026-11-14:
* All 9 pages loaded without errors, and the first load built the sample database automatically.
* The Overview showed 78,460 postings and the Salary model showed MAE $27,323 and R² 0.33
  (pre-audit baseline; `docs/METHODS.md` now records MAE $27,279 and R² 0.335 after the fold-internal feature-selection fix).
* The skill gap analyzer extracted pasted skills and ranked the roles.

Resume upload and CSV import were tested locally but not on the public deployment.

Checks run before deploying:

* All pinned requirements resolve to prebuilt Linux (manylinux x86_64) wheels for the supported CPython 3.11 and 3.12 targets (`requires-python >=3.11,<3.13`; the initial Nov 2026 check covered 3.10 and 3.11).
* The entry point `app.py` runs from a copy containing exactly the repository files, with no
  databases or raw data. On first run it built the sample database from `data/sample/` in about 11 s,
  every page loaded without errors, and the Salary model page reproduced the documented sample metrics.
* All paths are resolved relative to the project root (`jobscope/config.py`), and no secrets are
  required. `.streamlit/config.toml` sets the theme, a 300 MB upload limit and disables usage stats.

To deploy your own copy:

1. Push the repository to GitHub. The sample data in `data/sample/` is committed; `data/raw/` and
   `data/processed/` are ignored.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo with
   **Main file path:** `app.py`, and pick **Python 3.11 or 3.12** under *Advanced settings*
   (the live app uses 3.11; CI tests 3.11–3.12).
3. Dependencies install from `requirements.txt`. No secrets are needed.
4. On first load the app builds the sample database (about 10 s).

**Cloud limitations:** the container's filesystem is temporary. Imported datasets and the built
sample database disappear on restart or redeploy (the sample database is rebuilt automatically).
For permanent custom datasets, run locally. The full 775k-row dataset is not deployed: 231 MB raw
plus about 2 GB of RAM at build time exceeds what is comfortable on the free tier.

## Privacy

Uploaded resumes are read in memory, never written to disk or logged, and dropped from the
session right after skill extraction. Only the detected skill names stay in the browser session.

## AI assistance disclosure

AI coding agents (Anthropic's Claude Code) helped implement this project, including code,
tests and documentation. The project owner is responsible for reviewing and validating the work,
for the claims made, and for all final decisions.

## License

This repository contains two kinds of material, and they are licensed separately:

| Material | License | Where |
|---|---|---|
| **Original JobScope code**, configuration, tests and documentation | **MIT** | [`LICENSE`](LICENSE) |
| **Bundled data sample** `data/sample/data_jobs_sample.parquet`, a 10% sample of [`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs) by Luke Barousse | **Apache-2.0** (the upstream dataset's license) | [`data/sample/LICENSE-Apache-2.0.txt`](data/sample/LICENSE-Apache-2.0.txt), [`data/sample/NOTICE.md`](data/sample/NOTICE.md) |

The MIT license does **not** apply to the dataset. If you redistribute the sample or any data
derived from it, keep the Apache-2.0 license text, the attribution to the dataset author and the
NOTICE describing JobScope's changes (sampling and Parquet conversion). The job postings in it
remain the content of their original publishers. The full raw dataset and the processed
databases are not included in this repository; `scripts/download_data.py` fetches the data from
its source.
