"""Dataset discovery, provenance and first-run bootstrap.

Resolution order for the active database:
1. ``JOBSCOPE_DB_PATH`` environment variable (used by tests and power users);
2. any ``*.duckdb`` files in ``data/processed`` (the full dataset is preferred);
3. on first run (e.g. Streamlit Community Cloud), build ``data_jobs_sample.duckdb`` from the
   committed 10 % sample in ``data/sample``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jobscope.config import get_settings
from jobscope.logging_setup import get_logger, log_event

logger = get_logger(__name__)


@dataclass(frozen=True)
class DatasetInfo:
    """A database file available to the app."""

    name: str
    path: Path

    @property
    def label(self) -> str:
        cfg = get_settings().dataset
        if self.name == cfg["name"]:
            return "data_jobs — full dataset (2023)"
        if self.name == f"{cfg['name']}_sample":
            return f"data_jobs — {int(cfg['sample_fraction'] * 100)}% random sample (2023)"
        return f"{self.name} (uploaded)"


def dataset_provenance(sample: bool) -> dict[str, Any]:
    """Provenance record for the public dataset (or its committed sample)."""
    ds = get_settings().dataset
    record: dict[str, Any] = {
        "source_name": "lukebarousse/data_jobs",
        "source_kind": "public_dataset",
        "source_page": ds["page"],
        "source_url": ds["url"],
        "license": ds["license"],
        "attribution": (
            "Dataset by Luke Barousse (Hugging Face: lukebarousse/data_jobs), Apache-2.0. "
            "Per the dataset card, postings were collected from Google job search results "
            "in 2023; JobScope did not scrape any website."
        ),
        "upstream_sha256": ds["sha256"],
    }
    if sample:
        record["sample"] = {
            "fraction": ds["sample_fraction"],
            "seed": ds["sample_seed"],
            "method": "uniform random sample of raw rows (scripts/make_sample.py)",
            "note": "Counts are ~10% of the full dataset; shares and medians are estimates.",
        }
    return record


def list_datasets() -> list[DatasetInfo]:
    """Return available databases, full dataset first."""
    processed = get_settings().path("processed_dir")
    if not processed.exists():
        return []
    full_name = get_settings().dataset["name"]
    infos = [
        DatasetInfo(p.stem, p)
        for p in processed.glob("*.duckdb")
        if not p.name.endswith(".building.duckdb")
    ]
    return sorted(
        infos, key=lambda d: (d.name != full_name, d.name != f"{full_name}_sample", d.name)
    )


def env_database() -> Path | None:
    value = os.environ.get("JOBSCOPE_DB_PATH")
    return Path(value).resolve() if value else None


def ensure_default_dataset() -> list[DatasetInfo]:
    """Make sure at least one database exists, building the sample one if needed."""
    datasets = list_datasets()
    if datasets:
        return datasets
    settings = get_settings()
    ds = settings.dataset
    sample = settings.path("sample_dir") / ds["sample_filename"]
    if not sample.exists():
        return []
    from jobscope.data.pipeline import run_file_pipeline  # local import: heavy module

    db_path = settings.path("processed_dir") / f"{ds['name']}_sample.duckdb"
    log_event(logger, "bootstrap_sample_database", path=str(db_path.name))
    run_file_pipeline(sample, db_path, dataset_provenance(sample=True))
    return list_datasets()
