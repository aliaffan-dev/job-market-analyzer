"""DuckDB persistence and a thread-safe read-only query interface.

Each dataset is stored in its own DuckDB file under ``data/processed/`` with tables:

* ``jobs``        — canonical job postings (see docs/DATA_DICTIONARY.md)
* ``job_skills``  — one row per (job, skill)
* ``skills``      — taxonomy view of every skill present (name, category, quality flag, counts)
* ``metadata``    — key/value JSON: provenance, quality report, pipeline version
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from jobscope.exceptions import DatabaseError
from jobscope.logging_setup import get_logger, log_event
from jobscope.nlp.taxonomy import Taxonomy

logger = get_logger(__name__)

REQUIRED_TABLES = ("jobs", "job_skills", "skills", "metadata")


def build_skills_table(job_skills: pd.DataFrame, taxonomy: Taxonomy) -> pd.DataFrame:
    """Skills present in the data, enriched with taxonomy information."""
    counts = (
        job_skills.groupby("skill_id").size().rename("n_jobs").reset_index()
        if len(job_skills)
        else pd.DataFrame(
            {"skill_id": pd.Series(dtype="string"), "n_jobs": pd.Series(dtype="int64")}
        )
    )
    counts["name"] = counts["skill_id"].map(taxonomy.name_of)
    counts["category"] = counts["skill_id"].map(taxonomy.category_of)
    counts["category_label"] = counts["category"].map(taxonomy.category_label)
    low = taxonomy.low_quality_ids()
    counts["low_quality"] = counts["skill_id"].isin(low)
    counts["in_taxonomy"] = counts["skill_id"].isin(set(taxonomy.skills))
    return counts[
        ["skill_id", "name", "category", "category_label", "low_quality", "in_taxonomy", "n_jobs"]
    ]


def write_database(
    path: Path,
    jobs: pd.DataFrame,
    job_skills: pd.DataFrame,
    skills: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Atomically (re)create a dataset database file.

    The database is written to a temporary file and then moved into place so a failed build
    never leaves a half-written database behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".building.duckdb")
    if tmp.exists():
        tmp.unlink()
    try:
        con = duckdb.connect(str(tmp))
        try:
            con.register("jobs_df", jobs)
            con.register("job_skills_df", job_skills)
            con.register("skills_df", skills)
            con.execute("CREATE TABLE jobs AS SELECT * FROM jobs_df")
            con.execute("CREATE TABLE job_skills AS SELECT * FROM job_skills_df")
            con.execute("CREATE TABLE skills AS SELECT * FROM skills_df")
            con.execute("CREATE TABLE metadata (key VARCHAR PRIMARY KEY, value VARCHAR)")
            con.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                [(k, json.dumps(v, default=str)) for k, v in metadata.items()],
            )
            # Pre-joined convenience view used by many analytics queries.
            con.execute(
                """
                CREATE VIEW job_skills_enriched AS
                SELECT js.job_id, js.skill_id, s.name AS skill_name, s.category,
                       s.category_label, s.low_quality
                FROM job_skills js JOIN skills s USING (skill_id)
                """
            )
            con.execute("CHECKPOINT")
        finally:
            con.close()
        if path.exists():
            path.unlink()
        tmp.replace(path)
    except (duckdb.Error, OSError) as exc:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise DatabaseError(f"Failed to write database {path.name}: {exc}") from exc
    log_event(
        logger, "database_written", path=str(path.name), jobs=len(jobs), job_skills=len(job_skills)
    )


class Database:
    """Read-only access to a dataset database, safe to share across Streamlit threads.

    DuckDB connections are not meant to be used concurrently from several threads, so each
    query runs on a fresh cursor created under a lock.
    """

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise DatabaseError(f"Database not found: {path}")
        self.path = path
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_queries = 0
        self._closed = False
        self._con = self._connect(path)

    @staticmethod
    def _connect(path: Path) -> duckdb.DuckDBPyConnection:
        if not path.exists():
            raise DatabaseError(f"Database not found: {path}")
        try:
            con = duckdb.connect(str(path), read_only=True)
        except duckdb.Error as exc:
            raise DatabaseError(f"Could not open database {path.name}: {exc}") from exc
        tables = {
            r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()
        }
        missing = [t for t in REQUIRED_TABLES if t not in tables]
        if missing:
            con.close()
            raise DatabaseError(
                f"{path.name} is not a JobScope database (missing: {', '.join(missing)})"
            )
        return con

    def query(self, sql: str, params: list[Any] | dict[str, Any] | None = None) -> pd.DataFrame:
        """Run a parameterised query and return a DataFrame."""
        with self._cond:
            if self._closed:
                self._con = self._connect(self.path)
                self._closed = False
            self._active_queries += 1
            cursor = self._con.cursor()
        try:
            return cursor.execute(sql, params or []).df()
        except duckdb.Error as exc:
            log_event(logger, "query_failed", logging.ERROR, error=str(exc)[:300])
            raise DatabaseError(f"Query failed: {exc}") from exc
        finally:
            cursor.close()
            with self._cond:
                self._active_queries -= 1
                if self._active_queries == 0:
                    self._cond.notify_all()

    def scalar(self, sql: str, params: list[Any] | None = None) -> Any:
        frame = self.query(sql, params)
        return None if frame.empty else frame.iat[0, 0]

    def metadata(self) -> dict[str, Any]:
        frame = self.query("SELECT key, value FROM metadata")
        return {k: json.loads(v) for k, v in zip(frame["key"], frame["value"], strict=True)}

    def close(self) -> None:
        with self._cond:
            if self._active_queries > 0:
                self._cond.wait(timeout=5.0)
            if self._active_queries > 0:
                raise DatabaseError(
                    f"Database {self.path.name} is busy with an active query; please try again."
                )
            if not self._closed:
                self._con.close()
                self._closed = True
