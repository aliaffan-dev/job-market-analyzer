"""End-to-end ingestion pipeline: read -> validate -> adapt -> clean -> report -> persist."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from jobscope import PIPELINE_VERSION
from jobscope.data.adapters import to_standard_frame
from jobscope.data.cleaning import clean_jobs
from jobscope.data.ingestion import read_table, sha256_of_file
from jobscope.data.quality import QualityReport, build_quality_report
from jobscope.data.validation import validate_raw_frame, validate_standard_frame
from jobscope.db.database import build_skills_table, write_database
from jobscope.exceptions import DataValidationError
from jobscope.logging_setup import get_logger, log_event
from jobscope.nlp.taxonomy import Taxonomy, get_taxonomy

logger = get_logger(__name__)

PROCESSING_STEPS = [
    "Read file (CSV read as text; Parquet as-is)",
    "Validate structure (non-empty, unique headers, title column present)",
    "Detect input format and map columns to the standard schema",
    "Drop exact duplicate rows and rows without a title",
    "Normalise text, countries, employment types, remote flag, dates",
    "Infer role / seniority from title only where not provided (flagged)",
    "Parse salaries; annualise non-annual pay as *estimated*; infer currency only from country rules (flagged)",
    "Drop duplicates on (title, company, location, posted date); assign stable job ids",
    "Parse skill lists and normalise them through the skill taxonomy",
    "Build data-quality report and persist tables to DuckDB",
]


@dataclass
class PipelineResult:
    """Outputs of a pipeline run."""

    jobs: pd.DataFrame
    job_skills: pd.DataFrame
    skills: pd.DataFrame
    report: QualityReport
    provenance: dict[str, Any]
    seconds: float


def safe_dataset_name(name: str) -> str:
    """Turn a user-provided name into a safe file stem."""
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_").lower()
    if not stem:
        raise DataValidationError("Please provide a dataset name using letters or numbers.")
    return stem[:60]


def process_frame(
    raw: pd.DataFrame, provenance: dict[str, Any], taxonomy: Taxonomy | None = None
) -> PipelineResult:
    """Run validation + cleaning on an in-memory raw frame."""
    start = time.perf_counter()
    taxonomy = taxonomy or get_taxonomy()
    validate_raw_frame(raw)
    standard, fmt, mapping = to_standard_frame(raw)
    validation = validate_standard_frame(standard)
    jobs, job_skills, stats = clean_jobs(standard, taxonomy)
    if jobs.empty:
        raise DataValidationError("No valid job postings remained after cleaning.")
    skills = build_skills_table(job_skills, taxonomy)
    report = build_quality_report(
        input_format=fmt, column_mapping=mapping, validation=validation, stats=stats,
        jobs=jobs, job_skills=job_skills, taxonomy=taxonomy,
    )
    seconds = round(time.perf_counter() - start, 2)
    provenance = {
        **provenance,
        "input_format": fmt,
        "pipeline_version": PIPELINE_VERSION,
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "processing_steps": PROCESSING_STEPS,
        "processing_seconds": seconds,
    }
    log_event(logger, "pipeline_processed", rows_in=len(raw), rows_out=len(jobs), seconds=seconds)
    return PipelineResult(jobs, job_skills, skills, report, provenance, seconds)


def persist(result: PipelineResult, db_path: Path) -> Path:
    """Write a pipeline result to a DuckDB file."""
    write_database(
        db_path,
        result.jobs,
        result.job_skills,
        result.skills,
        {"provenance": result.provenance, "quality_report": result.report.to_dict()},
    )
    return db_path


def run_file_pipeline(
    source: Path | bytes,
    db_path: Path,
    provenance: dict[str, Any],
    filename: str | None = None,
    taxonomy: Taxonomy | None = None,
) -> PipelineResult:
    """Read a file (path or uploaded bytes), process it and persist it to ``db_path``."""
    raw = read_table(source, filename=filename)
    prov = dict(provenance)
    if isinstance(source, Path):
        prov.setdefault("file_name", source.name)
        prov.setdefault("file_sha256", sha256_of_file(source))
    else:
        prov.setdefault("file_name", filename)
    result = process_frame(raw, prov, taxonomy)
    persist(result, db_path)
    return result
