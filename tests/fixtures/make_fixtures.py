"""Generate the SYNTHETIC test fixtures in this folder (deterministic).

Everything produced here is invented for testing — company names are "Synthetic Co N" and no
row describes a real job posting. Run:  python tests/fixtures/make_fixtures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

DATA_JOBS_HEADER = [
    "job_title_short",
    "job_title",
    "job_location",
    "job_via",
    "job_schedule_type",
    "job_work_from_home",
    "search_location",
    "job_posted_date",
    "job_no_degree_mention",
    "job_health_insurance",
    "job_country",
    "salary_rate",
    "salary_year_avg",
    "salary_hour_avg",
    "company_name",
    "job_skills",
    "job_type_skills",
]


def _dj(
    role,
    title,
    loc,
    country,
    date,
    *,
    rate="",
    year="",
    hour="",
    company="Synthetic Co 1",
    skills="",
    remote="False",
    via="via Synthetic Board",
    schedule="Full-time",
):
    return [
        role,
        title,
        loc,
        via,
        schedule,
        remote,
        country,
        date,
        "False",
        "True",
        country,
        rate,
        year,
        hour,
        company,
        skills,
        "",
    ]


def data_jobs_rows() -> list[list[str]]:
    rows = [
        # --- US Data Analysts with reported annual salaries (median 80,000) -------------
        _dj(
            "Data Analyst",
            "Data Analyst",
            "San Francisco, CA",
            "United States",
            "2023-01-05 10:00:00",
            rate="year",
            year="60000",
            company="Synthetic Co 1",
            skills="['sql', 'excel', 'tableau']",
        ),
        _dj(
            "Data Analyst",
            "Junior Data Analyst",
            "Los Angeles, CA",
            "United States",
            "2023-01-06 10:00:00",
            rate="year",
            year="70000",
            company="Synthetic Co 2",
            skills="['sql', 'excel']",
        ),
        _dj(
            "Data Analyst",
            "Data Analyst II",
            "San Diego, CA",
            "United States",
            "2023-02-01 10:00:00",
            rate="year",
            year="80000",
            company="Synthetic Co 3",
            skills="['sql', 'python', 'powerbi']",
        ),
        _dj(
            "Data Analyst",
            "Senior Data Analyst",
            "New York, NY",
            "United States",
            "2023-02-02 10:00:00",
            rate="year",
            year="90000",
            company="Synthetic Co 4",
            skills="['sql', 'python', 'tableau']",
        ),
        _dj(
            "Data Analyst",
            "Lead Data Analyst",
            "New York, NY",
            "United States",
            "2023-03-01 10:00:00",
            rate="year",
            year="100000",
            company="Synthetic Co 5",
            skills="['sql', 'python', 'r']",
        ),
        # --- US Data Scientists, annual (median 135,000) -------------------------------
        _dj(
            "Data Scientist",
            "Data Scientist",
            "Austin, TX",
            "United States",
            "2023-01-10 10:00:00",
            rate="year",
            year="120000",
            company="Synthetic Co 6",
            skills="['python', 'sql', 'scikit-learn']",
        ),
        _dj(
            "Data Scientist",
            "Data Scientist",
            "Austin, TX",
            "United States",
            "2023-02-10 10:00:00",
            rate="year",
            year="130000",
            company="Synthetic Co 7",
            skills="['python', 'r', 'sql']",
        ),
        _dj(
            "Data Scientist",
            "Senior Data Scientist",
            "Seattle, WA",
            "United States",
            "2023-03-10 10:00:00",
            rate="year",
            year="140000",
            company="Synthetic Co 8",
            skills="['python', 'pytorch', 'aws']",
        ),
        _dj(
            "Data Scientist",
            "Principal Data Scientist",
            "Seattle, WA",
            "United States",
            "2023-03-11 10:00:00",
            rate="year",
            year="150000",
            company="Synthetic Co 9",
            skills="['python', 'tensorflow', 'aws']",
        ),
        # --- US Data Engineers, hourly (estimated annual 104,000 and 124,800) ------------
        _dj(
            "Data Engineer",
            "Data Engineer (Contract)",
            "Denver, CO",
            "United States",
            "2023-01-15 10:00:00",
            rate="hour",
            hour="50",
            company="Synthetic Co 10",
            schedule="Contractor",
            skills="['python', 'spark', 'airflow']",
        ),
        _dj(
            "Data Engineer",
            "Data Engineer",
            "Denver, CO",
            "United States",
            "2023-02-15 10:00:00",
            rate="hour",
            hour="60",
            company="Synthetic Co 11",
            schedule="Contractor and Full-time",
            skills="['python', 'golang', 'kafka']",
        ),
        # --- Non-US salaries: no currency in source -> UNKNOWN ----------------------------
        _dj(
            "Data Scientist",
            "Data Scientist",
            "Berlin, Germany",
            "Germany",
            "2023-02-20 10:00:00",
            rate="year",
            year="70000",
            company="Synthetic Co 12",
            skills="['python', 'sql']",
        ),
        _dj(
            "Data Analyst",
            "Data Analyst",
            "Bengaluru, Karnataka, India",
            "India",
            "2023-02-21 10:00:00",
            company="Synthetic Co 13",
            skills="['excel', 'sql', 'flow']",
        ),
        # --- Remote ("Anywhere") -----------------------------------------------------------
        _dj(
            "Data Engineer",
            "Remote Data Engineer",
            "Anywhere",
            "United States",
            "2023-03-20 10:00:00",
            remote="True",
            company="Synthetic Co 14",
            skills="['python', 'sql', 'aws', 'snowflake']",
        ),
        # --- month rate without amount -> missing ---------------------------------------------
        _dj(
            "Data Analyst",
            "Data Analyst Intern",
            "Paris, France",
            "France",
            "2023-03-21 10:00:00",
            rate="month",
            company="Synthetic Co 15",
            schedule="Internship",
            skills="['excel', 'foobar_tool']",
        ),
        # --- no skills ---------------------------------------------------------------------------
        _dj(
            "Business Analyst",
            "Business Analyst",
            "London, UK",
            "United Kingdom",
            "2023-03-22 10:00:00",
            company="Synthetic Co 16",
        ),
        # --- missing title (dropped) ---------------------------------------------------------------
        _dj(
            "Data Analyst",
            "",
            "Chicago, IL",
            "United States",
            "2023-03-23 10:00:00",
            company="Synthetic Co 17",
        ),
    ]
    # --- exact duplicate of row 0 and a cross-board duplicate of row 5 -------------------
    rows.append(list(rows[0]))
    cross_board = list(rows[5])
    cross_board[3] = "via Another Synthetic Board"
    cross_board[7] = "2023-01-10 18:30:00"  # same day, different time
    rows.append(cross_board)
    return rows


GENERIC_HEADER = [
    "Job Title",
    "Employer",
    "City",
    "Country",
    "Remote",
    "Job Type",
    "Seniority",
    "Date Posted",
    "Min Salary",
    "Max Salary",
    "Pay Period",
    "Currency",
    "Skills",
]


def generic_rows() -> list[list[str]]:
    return [
        [
            "Data Scientist",
            "Synthetic Co A",
            "Munich",
            "Germany",
            "no",
            "full time",
            "Senior",
            "2023-05-01",
            "60000",
            "80000",
            "yearly",
            "EUR",
            "Python; SQL; PyTorch",
        ],
        [
            "Data Scientist",
            "Synthetic Co B",
            "Hamburg",
            "Germany",
            "yes",
            "full time",
            "",
            "2023-05-02",
            "70000",
            "90000",
            "yearly",
            "EUR",
            "Python | Spark",
        ],
        [
            "Data Analyst",
            "Synthetic Co C",
            "Manchester",
            "United Kingdom",
            "no",
            "part time",
            "Entry level",
            "2023-05-03",
            "30000",
            "35000",
            "annual",
            "GBP",
            "Excel, SQL, Power BI",
        ],
        [
            "ML Engineer",
            "Synthetic Co D",
            "Boston, MA",
            "USA",
            "no",
            "contract",
            "",
            "2023-05-04",
            "",
            "",
            "",
            "",
            "Python, Kubernetes, Docker",
        ],
        [
            "Data Engineer",
            "Synthetic Co E",
            "Toronto",
            "Canada",
            "no",
            "full time",
            "",
            "not a date",
            "abc",
            "100000",
            "yearly",
            "CAD",
            "Python, Airflow",
        ],
        [
            "Data Analyst",
            "Synthetic Co F",
            "Austin, TX",
            "United States",
            "no",
            "full time",
            "",
            "2023-05-06",
            "90000",
            "70000",
            "year",
            "USD",
            "SQL",
        ],  # min/max swapped on purpose
        [
            "Software Engineer",
            "Synthetic Co G",
            "Remote",
            "United States",
            "",
            "full time",
            "",
            "2023-05-07",
            "50",
            "",
            "hour",
            "USD",
            "Go, Rust",
        ],
        [
            "Data Analyst",
            "Synthetic Co H",
            "Delhi",
            "India",
            "no",
            "full time",
            "",
            "2023-05-08",
            "900000",
            "1100000",
            "yearly",
            "INR",
            "Excel",
        ],
        [
            "Data Analyst",
            "Synthetic Co I",
            "Austin, TX",
            "United States",
            "no",
            "full time",
            "",
            "2023-05-09",
            "1",
            "2",
            "year",
            "USD",
            "SQL",
        ],  # implausible annual salary
    ]


def main() -> None:
    with (HERE / "synthetic_data_jobs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(DATA_JOBS_HEADER)
        writer.writerows(data_jobs_rows())
    with (HERE / "synthetic_generic_multicurrency.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(GENERIC_HEADER)
        writer.writerows(generic_rows())
    (HERE / "empty.csv").write_text("", encoding="utf-8")
    (HERE / "header_only.csv").write_text("job_title,company\n", encoding="utf-8")
    (HERE / "missing_title_column.csv").write_text(
        "company,location\nSynthetic Co X,Berlin\n", encoding="utf-8"
    )
    (HERE / "malformed.csv").write_text(
        'title,company\n"Data Analyst,Synthetic Co Y\nData Engineer,Synthetic Co Z,extra,fields\n',
        encoding="utf-8",
    )
    (HERE / "synthetic_resume.txt").write_text(
        "SYNTHETIC RESUME — Alex Example (fictional person)\n"
        "Data analyst with 3 years of experience. I excel at communication.\n"
        "Skills: Python, R, SQL, Tableau, Microsoft Excel\n"
        "Tools: Git / Docker\n"
        "I will go to great lengths to deliver.\n",
        encoding="utf-8",
    )
    print("Synthetic fixtures written to", HERE)


if __name__ == "__main__":
    main()
