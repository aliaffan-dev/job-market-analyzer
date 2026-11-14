# Dataset provenance

## Selected dataset

| Item | Value |
|---|---|
| Name | `lukebarousse/data_jobs` |
| Publisher | Luke Barousse (Hugging Face) |
| Page | https://huggingface.co/datasets/lukebarousse/data_jobs |
| File | `data_jobs.csv`, 231,152,089 bytes |
| Download URL | https://huggingface.co/datasets/lukebarousse/data_jobs/resolve/main/data_jobs.csv |
| SHA-256 (downloaded 2026-11-14) | `635241ed09ccee18bdae1f83b45f26d6759e0aa2513c529f6190e9054062436c` |
| License (declared on the dataset card) | Apache-2.0 |
| Content | 785,741 job postings for data roles, posted 2023-01-01 to 2023-12-31, 17 columns |
| Origin (per dataset card) | Collected by the author with a bot querying Google job search results, which aggregate many job boards |

## Verification performed

* The dataset card states the Apache-2.0 license; the file downloads over HTTPS without login,
  API key or any access-control bypass.
* The schema was profiled locally (column types, missingness, salary rates, duplicates) — findings
  are recorded in `DEVELOPMENT_LOG.md` and drove the cleaning rules.
* JobScope did **not** scrape any website; it only downloads the published file.

## Attribution & redistribution

* Apache-2.0 permits redistribution and modification with license and notice. The committed
  10% sample in `data/sample/` ships with `LICENSE-Apache-2.0.txt` and `NOTICE.md` describing the
  modifications (sampling, Parquet conversion).
* The full raw file and all processed databases are **not committed** (size; reproducible via
  scripts).
* The underlying job postings were authored by their original publishers. The project owner should
  review the dataset card before any use beyond a non-commercial portfolio.

## Known data limitations

* No currency column → only US salaries are compared (currency inferred as USD and flagged).
* Salaries are present for ~4% of postings; non-US salaries are often unknown-currency.
* `job_title_short` (role) comes from the author's classifier and may contain misclassifications.
* `job_skills` are keyword extractions with false positives (e.g. `flow`, `word`, `wire`), handled
  by the taxonomy's `source_quality: low` flag.
* Postings are a 2023 snapshot from one aggregator; they do not represent hires or the full market.
* For remote (“Anywhere”) postings, `job_country` reflects the search context, not necessarily the
  employer's country.

## Reproducing the data

```bash
python scripts/download_data.py          # download + verify checksum (data/raw/)
python scripts/build_database.py         # full database  -> data/processed/data_jobs.duckdb (~1.5 min)
python scripts/make_sample.py            # optional: regenerate the 10% sample
python scripts/build_database.py --sample   # sample database -> data/processed/data_jobs_sample.duckdb
```

## Importing another dataset

* **In the app:** *Data pipeline → Import a CSV*. The file must have a job-title column; other
  columns are matched by name (download the template from the same page).
* **From the command line:** `python scripts/build_database.py --input path/to/file.csv --name my_dataset`.
* Only import data you are licensed to use. Do not commit restricted datasets — `data/raw/` and
  `data/processed/` are git-ignored.
