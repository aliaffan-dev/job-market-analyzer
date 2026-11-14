"""Dataset discovery and first-run bootstrap (what happens on Streamlit Community Cloud)."""

from __future__ import annotations

import copy

import pytest

from jobscope.config import Settings, get_settings
from jobscope.db.database import Database
from jobscope.services import datasets


@pytest.fixture()
def isolated_settings(tmp_path, monkeypatch):
    """Settings whose processed_dir is an empty temp folder (sample_dir stays the real one)."""
    raw = copy.deepcopy(get_settings().raw)
    raw["paths"]["processed_dir"] = str(tmp_path / "processed")
    settings = Settings(raw=raw)
    monkeypatch.setattr(datasets, "get_settings", lambda: settings)
    return settings


def test_no_datasets_when_folder_missing(isolated_settings):
    assert datasets.list_datasets() == []


def test_bootstrap_builds_sample_database(isolated_settings):
    sample = isolated_settings.path("sample_dir") / isolated_settings.dataset["sample_filename"]
    if not sample.exists():
        pytest.skip("bundled sample not present")  # pragma: no cover
    found = datasets.ensure_default_dataset()
    assert [d.name for d in found] == ["data_jobs_sample"]
    db = Database(found[0].path)
    try:
        meta = db.metadata()
        assert meta["provenance"]["license"] == "Apache-2.0"
        assert meta["provenance"]["sample"]["fraction"] == 0.10
        assert db.scalar("SELECT count(*) FROM jobs") > 70_000
    finally:
        db.close()
    # Second call finds the existing database instead of rebuilding.
    assert [d.name for d in datasets.ensure_default_dataset()] == ["data_jobs_sample"]


def test_dataset_ordering_and_labels(isolated_settings):
    folder = isolated_settings.path("processed_dir")
    folder.mkdir(parents=True)
    for name in ("zzz_upload", "data_jobs_sample", "data_jobs", "x.building"):
        (folder / f"{name}.duckdb").write_bytes(b"")
    names = [d.name for d in datasets.list_datasets()]
    assert names == ["data_jobs", "data_jobs_sample", "zzz_upload"]
    labels = [d.label for d in datasets.list_datasets()]
    assert labels[0].startswith("data_jobs — full") and labels[2] == "zzz_upload (uploaded)"


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBSCOPE_DB_PATH", str(tmp_path / "x.duckdb"))
    assert datasets.env_database() == (tmp_path / "x.duckdb").resolve()
    monkeypatch.delenv("JOBSCOPE_DB_PATH")
    assert datasets.env_database() is None
