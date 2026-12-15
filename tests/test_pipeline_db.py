"""Integration: pipeline -> DuckDB persistence -> reading back."""

from __future__ import annotations

import duckdb
import pytest

from jobscope.data.pipeline import run_file_pipeline
from jobscope.db.database import Database
from jobscope.db.filters import JobFilter
from jobscope.exceptions import DatabaseError, DataValidationError


def test_tables_and_counts(synthetic_db):
    assert synthetic_db.scalar("SELECT count(*) FROM jobs") == 16
    assert synthetic_db.scalar("SELECT count(*) FROM job_skills") > 0
    assert synthetic_db.scalar("SELECT count(*) FROM skills WHERE NOT in_taxonomy") == 1
    orphan = synthetic_db.scalar(
        "SELECT count(*) FROM job_skills js LEFT JOIN jobs j USING (job_id) WHERE j.job_id IS NULL"
    )
    assert orphan == 0


def test_metadata_has_provenance_and_quality(synthetic_db):
    meta = synthetic_db.metadata()
    prov = meta["provenance"]
    assert prov["source_kind"] == "synthetic"
    assert prov["input_format"] == "data_jobs"
    assert len(prov["file_sha256"]) == 64
    assert prov["processing_steps"]
    report = meta["quality_report"]
    assert report["source_rows"] == 19 and report["output_rows"] == 16
    assert report["dropped"]["exact_duplicates"] == 1
    assert report["fixes"]["currency_inferred_from_country"] == 11
    assert report["unknown_skill_tokens"] == {"foobar_tool": 1}
    assert any("currency" in w for w in report["warnings"])


def test_skill_table_flags(synthetic_db):
    flags = synthetic_db.query("SELECT skill_id, low_quality FROM skills").set_index("skill_id")[
        "low_quality"
    ]
    assert bool(flags["flow"]) is True
    assert bool(flags["python"]) is False


def test_enriched_view(synthetic_db):
    frame = synthetic_db.query("SELECT * FROM job_skills_enriched WHERE skill_id = 'power bi'")
    assert frame["skill_name"].tolist() == ["Power BI"]


def test_rebuild_replaces_database(tmp_path, fixtures_dir):
    db_path = tmp_path / "x.duckdb"
    run_file_pipeline(fixtures_dir / "synthetic_data_jobs.csv", db_path, {})
    run_file_pipeline(fixtures_dir / "synthetic_generic_multicurrency.csv", db_path, {})
    db = Database(db_path)
    assert db.scalar("SELECT count(*) FROM jobs") == 9
    db.close()
    assert not (tmp_path / "x.building.duckdb").exists()


def test_failed_import_leaves_existing_db_untouched(tmp_path, fixtures_dir):
    db_path = tmp_path / "keep.duckdb"
    run_file_pipeline(fixtures_dir / "synthetic_data_jobs.csv", db_path, {})
    with pytest.raises(DataValidationError):
        run_file_pipeline(fixtures_dir / "missing_title_column.csv", db_path, {})
    db = Database(db_path)
    assert db.scalar("SELECT count(*) FROM jobs") == 16
    db.close()


def test_upload_bytes_pipeline(tmp_path, fixtures_dir):
    data = (fixtures_dir / "synthetic_generic_multicurrency.csv").read_bytes()
    result = run_file_pipeline(
        data, tmp_path / "u.duckdb", {"source_kind": "upload"}, filename="g.csv"
    )
    assert result.report.input_format == "generic"
    assert result.provenance["file_name"] == "g.csv"


def test_missing_database_raises(tmp_path):
    with pytest.raises(DatabaseError, match="not found"):
        Database(tmp_path / "none.duckdb")


def test_foreign_duckdb_rejected(tmp_path):
    path = tmp_path / "other.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE something (x INT)")
    con.close()
    with pytest.raises(DatabaseError, match="not a JobScope database"):
        Database(path)


def test_bad_query_raises_database_error(synthetic_db):
    with pytest.raises(DatabaseError):
        synthetic_db.query("SELECT nope FROM jobs")


def test_database_is_read_only(synthetic_db):
    with pytest.raises(DatabaseError):
        synthetic_db.query("DELETE FROM jobs")


# ------------------------------------------------------------------ filters
def test_empty_filter(synthetic_db):
    sql, params = JobFilter().where()
    assert sql == "WHERE TRUE" and params == []


def test_filters_combine(synthetic_db):
    flt = JobFilter(roles=("Data Analyst",), countries=("United States",), remote="onsite")
    where, params = flt.where("j")
    assert synthetic_db.scalar(f"SELECT count(*) FROM jobs j {where}", params) == 5


def test_keyword_and_skill_filters(synthetic_db):
    flt = JobFilter(keyword="scientist", required_skills=("aws",))
    where, params = flt.where("j")
    assert synthetic_db.scalar(f"SELECT count(*) FROM jobs j {where}", params) == 2


def test_salary_range_filter_requires_currency(synthetic_db):
    flt = JobFilter(salary_min=100000, salary_currency="USD")
    where, params = flt.where("j")
    assert synthetic_db.scalar(f"SELECT count(*) FROM jobs j {where}", params) == 7


def test_sql_injection_is_inert(synthetic_db):
    flt = JobFilter(keyword="'; DROP TABLE jobs; --", roles=("x' OR '1'='1",))
    where, params = flt.where("j")
    assert synthetic_db.scalar(f"SELECT count(*) FROM jobs j {where}", params) == 0
    assert synthetic_db.scalar("SELECT count(*) FROM jobs") == 16


def test_without_resets_fields():
    flt = JobFilter(roles=("A",), countries=("B",))
    assert flt.without("roles") == JobFilter(countries=("B",))


def test_close_allows_overwrite_and_reopens_safely(tmp_path, fixtures_dir):
    db_path = tmp_path / "overwrite.duckdb"
    run_file_pipeline(fixtures_dir / "synthetic_data_jobs.csv", db_path, {})
    db = Database(db_path)
    assert db.scalar("SELECT count(*) FROM jobs") == 16
    db.close()
    db.close()  # idempotent
    run_file_pipeline(fixtures_dir / "synthetic_generic_multicurrency.csv", db_path, {})
    assert db.scalar("SELECT count(*) FROM jobs") == 9
    db.close()


def test_write_database_wraps_oserror(tmp_path, fixtures_dir, monkeypatch):
    from pathlib import Path

    from jobscope.data.ingestion import read_table
    from jobscope.data.pipeline import process_frame
    from jobscope.db.database import write_database

    raw = read_table(fixtures_dir / "synthetic_generic_multicurrency.csv")
    result = process_frame(raw, {})
    db_path = tmp_path / "locked.duckdb"

    def fail_replace(self, target):
        raise PermissionError("file in use")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(DatabaseError, match="Failed to write database"):
        write_database(db_path, result.jobs, result.job_skills, result.skills, {})
    assert not (tmp_path / "locked.building.duckdb").exists()


def test_concurrent_queries_and_close(synthetic_db):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(
            pool.map(lambda _: synthetic_db.scalar("SELECT count(*) FROM jobs"), range(8))
        )
    assert counts == [16] * 8
