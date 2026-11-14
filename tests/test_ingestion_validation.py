"""Reading files and validating structure (edge cases)."""

from __future__ import annotations

import pandas as pd
import pytest

from jobscope.data.adapters import (
    DATA_JOBS,
    GENERIC,
    adapt_generic,
    detect_format,
    to_standard_frame,
)
from jobscope.data.ingestion import read_table
from jobscope.data.pipeline import process_frame, safe_dataset_name
from jobscope.data.validation import validate_raw_frame, validate_standard_frame
from jobscope.exceptions import DataValidationError


def test_empty_file_is_rejected(fixtures_dir):
    with pytest.raises(DataValidationError, match="empty"):
        read_table(fixtures_dir / "empty.csv")


def test_empty_bytes_upload_is_rejected():
    with pytest.raises(DataValidationError, match="empty"):
        read_table(b"   \n", filename="upload.csv")


def test_header_only_file_is_rejected(fixtures_dir):
    frame = read_table(fixtures_dir / "header_only.csv")
    with pytest.raises(DataValidationError, match="no data rows"):
        validate_raw_frame(frame)


def test_missing_title_column_gives_helpful_error(fixtures_dir):
    frame = read_table(fixtures_dir / "missing_title_column.csv")
    with pytest.raises(DataValidationError, match="job-title column is required"):
        to_standard_frame(frame)


def test_malformed_csv_is_rejected(fixtures_dir):
    with pytest.raises(DataValidationError, match="malformed"):
        read_table(fixtures_dir / "malformed.csv")


def test_unsupported_extension():
    with pytest.raises(DataValidationError, match="Unsupported file type"):
        read_table(b"a,b\n1,2\n", filename="data.xlsx")


def test_missing_file(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        read_table(tmp_path / "nope.csv")


def test_bytes_require_filename():
    with pytest.raises(DataValidationError, match="filename"):
        read_table(b"title\nx\n")


def test_latin1_encoding_is_supported():
    data = "title,company\nIngénieur données,Société Synthétique\n".encode("latin-1")
    frame = read_table(data, filename="latin.csv")
    assert frame.loc[0, "company"] == "Société Synthétique"


def test_utf8_bom_header_is_clean():
    frame = read_table("﻿title,company\nA,B\n".encode(), filename="bom.csv")
    assert list(frame.columns) == ["title", "company"]


def test_parquet_roundtrip(tmp_path):
    path = tmp_path / "x.parquet"
    pd.DataFrame({"title": ["Data Analyst"], "company": ["Synthetic Co"]}).to_parquet(path)
    assert read_table(path).shape == (1, 2)


def test_corrupt_parquet(tmp_path):
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"not parquet")
    with pytest.raises(DataValidationError, match="Parquet"):
        read_table(path)


def test_duplicate_headers_rejected():
    frame = pd.DataFrame([[1, 2]], columns=["title", "title"])
    with pytest.raises(DataValidationError, match="Duplicate column"):
        validate_raw_frame(frame)


def test_format_detection(fixtures_dir):
    assert detect_format(read_table(fixtures_dir / "synthetic_data_jobs.csv")) == DATA_JOBS
    assert (
        detect_format(read_table(fixtures_dir / "synthetic_generic_multicurrency.csv")) == GENERIC
    )


def test_generic_alias_mapping(fixtures_dir):
    frame = read_table(fixtures_dir / "synthetic_generic_multicurrency.csv")
    _, mapping = adapt_generic(frame)
    assert mapping["title"] == "Job Title"
    assert mapping["company"] == "Employer"
    assert mapping["salary_min"] == "Min Salary"
    assert mapping["salary_currency"] == "Currency"


def test_all_titles_empty_is_fatal():
    standard, _, _ = to_standard_frame(pd.DataFrame({"title": [None, "  "]}))
    with pytest.raises(DataValidationError, match="Every job title is empty"):
        validate_standard_frame(standard)


def test_validation_reports_non_numeric_and_bad_dates(fixtures_dir):
    standard, _, _ = to_standard_frame(
        read_table(fixtures_dir / "synthetic_generic_multicurrency.csv")
    )
    report = validate_standard_frame(standard)
    assert report.non_numeric_salary_values == {"salary_min": 1}
    assert report.unparseable_dates == 1
    assert len(report.warnings) == 2


def test_all_rows_invalid_after_cleaning():
    with pytest.raises(DataValidationError):
        process_frame(pd.DataFrame({"title": ["", None]}), {})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("My Data 2024!", "my_data_2024"), ("../../etc/passwd", "etc_passwd"), ("ok-name", "ok-name")],
)
def test_safe_dataset_name(raw, expected):
    assert safe_dataset_name(raw) == expected


def test_safe_dataset_name_rejects_empty():
    with pytest.raises(DataValidationError):
        safe_dataset_name("!!!")
