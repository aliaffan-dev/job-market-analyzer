# NOTICE — bundled data sample

`data_jobs_sample.parquet` is a **derivative** of the public dataset
[`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs) by Luke Barousse,
distributed under the **Apache License, Version 2.0** (see `LICENSE-Apache-2.0.txt` in this folder).

**Modifications made by JobScope** (Apache-2.0 §4(b)):

* Uniform random sample of 10% of the raw rows (78,574 of 785,741), `pandas.DataFrame.sample(frac=0.10, random_state=42)`, original row order preserved.
* Converted from CSV to Parquet (zstd compression). Column names and values are unchanged; all columns are stored as text exactly as read from the CSV.
* Produced by `scripts/make_sample.py` from the upstream file with SHA-256
  `635241ed09ccee18bdae1f83b45f26d6759e0aa2513c529f6190e9054062436c` (downloaded 2026-11-14).
* Sample file SHA-256: `b3905b3cf49d18fb3832b6364abf623cff9044f7fd8b1f3144fa326c2d8670d3`.

Per the dataset card, the postings were collected by the dataset author from Google job search
results in 2023. JobScope did not scrape any website. Job postings remain the content of their
original publishers; the data is used here for non-commercial portfolio analysis.
