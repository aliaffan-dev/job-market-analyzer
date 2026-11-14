"""Shared pytest fixtures. All data used here is SYNTHETIC (see tests/fixtures/README.md)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jobscope.data.pipeline import PipelineResult, run_file_pipeline
from jobscope.db.database import Database
from jobscope.nlp.extractor import SkillExtractor
from jobscope.nlp.taxonomy import Taxonomy, get_taxonomy

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_PROVENANCE = {"source_name": "synthetic_test_fixture", "source_kind": "synthetic"}


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def taxonomy() -> Taxonomy:
    return get_taxonomy()


@pytest.fixture(scope="session")
def extractor(taxonomy: Taxonomy) -> SkillExtractor:
    return SkillExtractor(taxonomy)


@pytest.fixture(scope="session")
def synthetic_build(tmp_path_factory: pytest.TempPathFactory) -> tuple[PipelineResult, Path]:
    """Run the full pipeline on the synthetic data_jobs fixture once per session."""
    db_path = tmp_path_factory.mktemp("db") / "synthetic.duckdb"
    result = run_file_pipeline(FIXTURES / "synthetic_data_jobs.csv", db_path, SYNTHETIC_PROVENANCE)
    return result, db_path


@pytest.fixture(scope="session")
def synthetic_db(synthetic_build: tuple[PipelineResult, Path]) -> Database:
    db = Database(synthetic_build[1])
    yield db
    db.close()


@pytest.fixture(scope="session")
def generic_build(tmp_path_factory: pytest.TempPathFactory) -> tuple[PipelineResult, Path]:
    db_path = tmp_path_factory.mktemp("db") / "generic.duckdb"
    result = run_file_pipeline(
        FIXTURES / "synthetic_generic_multicurrency.csv", db_path, SYNTHETIC_PROVENANCE
    )
    return result, db_path
