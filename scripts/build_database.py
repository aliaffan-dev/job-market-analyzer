"""Build a JobScope DuckDB database from a raw file.

Usage:
    python scripts/build_database.py                   # full data_jobs dataset (data/raw)
    python scripts/build_database.py --sample          # committed 10% sample (data/sample)
    python scripts/build_database.py --input my.csv --name my_dataset   # any compatible CSV
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jobscope.config import get_settings
from jobscope.data.pipeline import run_file_pipeline, safe_dataset_name
from jobscope.services.datasets import dataset_provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sample", action="store_true", help="build from the committed sample")
    group.add_argument("--input", type=Path, help="path to a CSV/Parquet file")
    parser.add_argument("--name", help="dataset name (output file stem)")
    args = parser.parse_args()

    settings = get_settings()
    ds = settings.dataset
    if args.input:
        source = args.input.resolve()
        name = safe_dataset_name(args.name or source.stem)
        provenance = {"source_name": name, "source_kind": "user_file", "license": "user-provided"}
    elif args.sample:
        source = settings.path("sample_dir") / ds["sample_filename"]
        name = f"{ds['name']}_sample"
        provenance = dataset_provenance(sample=True)
    else:
        source = settings.path("raw_dir") / ds["raw_filename"]
        name = ds["name"]
        provenance = dataset_provenance(sample=False)
    if not source.exists():
        hint = "Run: python scripts/download_data.py" if not args.input and not args.sample else ""
        print(f"Input not found: {source}. {hint}")
        return 1

    db_path = settings.path("processed_dir") / f"{name}.duckdb"
    print(f"Building {db_path} from {source} ...")
    result = run_file_pipeline(source, db_path, provenance)
    summary = {
        "rows_in": result.report.source_rows,
        "rows_out": result.report.output_rows,
        "dropped": result.report.dropped,
        "fixes": result.report.fixes,
        "salary_status": result.report.salary_status_counts,
        "seconds": result.seconds,
    }
    print(json.dumps(summary, indent=2))
    for warning in result.report.warnings:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
