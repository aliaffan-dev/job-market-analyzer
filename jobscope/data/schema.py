"""Input schemas, column aliases and the canonical (processed) schema.

Two input formats are supported:

* ``data_jobs`` — the native schema of the public ``lukebarousse/data_jobs`` dataset.
* ``generic`` — any CSV with at least a job-title column. Column names are matched
  case-insensitively against :data:`GENERIC_ALIASES` so typical exports work without editing.

Both are converted to the *standard input frame* (columns in :data:`STANDARD_COLUMNS`) by
:mod:`jobscope.data.adapters`, then cleaned into the canonical schema
(:data:`CANONICAL_COLUMNS`) by :mod:`jobscope.data.cleaning`.
"""

from __future__ import annotations

DATA_JOBS_COLUMNS: frozenset[str] = frozenset(
    {
        "job_title_short", "job_title", "job_location", "job_via", "job_schedule_type",
        "job_work_from_home", "search_location", "job_posted_date", "job_no_degree_mention",
        "job_health_insurance", "job_country", "salary_rate", "salary_year_avg",
        "salary_hour_avg", "company_name", "job_skills", "job_type_skills",
    }
)
# Minimum subset used to recognise the data_jobs format.
DATA_JOBS_SIGNATURE: frozenset[str] = frozenset(
    {"job_title_short", "job_title", "salary_rate", "salary_year_avg", "job_skills"}
)

# Standard input frame produced by adapters (all optional except ``title``).
STANDARD_COLUMNS: tuple[str, ...] = (
    "job_id", "title", "role", "company", "location", "country", "is_remote",
    "employment_type", "experience_level", "posted_date", "source_platform",
    "salary_min", "salary_max", "salary_amount", "salary_period", "salary_currency",
    "skills", "description", "degree_mentioned", "health_insurance",
)
REQUIRED_COLUMNS: tuple[str, ...] = ("title",)

# Accepted alternative header names for the generic format (lower-cased, spaces -> "_").
GENERIC_ALIASES: dict[str, tuple[str, ...]] = {
    "job_id": ("id", "jobid", "posting_id", "job_posting_id"),
    "title": ("job_title", "position", "position_title", "jobtitle", "job_name"),
    "role": ("job_role", "role_category", "job_category", "job_title_short"),
    "company": ("company_name", "employer", "organisation", "organization", "employer_name"),
    "location": ("job_location", "city", "place", "work_location"),
    "country": ("job_country", "country_name"),
    "is_remote": ("remote", "work_from_home", "job_work_from_home", "remote_allowed", "is_wfh"),
    "employment_type": ("job_type", "schedule_type", "job_schedule_type", "contract_type",
                        "work_type", "employment"),
    "experience_level": ("seniority", "seniority_level", "experience", "level",
                         "formatted_experience_level", "career_level"),
    "posted_date": ("date_posted", "posted_at", "job_posted_date", "listed_time",
                    "publication_date", "date"),
    "source_platform": ("source", "job_via", "platform", "job_board"),
    "salary_min": ("min_salary", "salary_from", "salary_low", "minimum_salary"),
    "salary_max": ("max_salary", "salary_to", "salary_high", "maximum_salary"),
    "salary_amount": ("salary", "med_salary", "salary_avg", "average_salary", "pay", "compensation"),
    "salary_period": ("pay_period", "salary_rate", "salary_interval", "salary_unit", "period"),
    "salary_currency": ("currency", "salary_currency_code", "currency_code"),
    "skills": ("job_skills", "required_skills", "skill", "skill_list", "tags"),
    "description": ("job_description", "summary", "details"),
    "degree_mentioned": ("degree_required", "requires_degree"),
    "health_insurance": ("job_health_insurance", "has_health_insurance"),
}

# Canonical processed schema persisted to DuckDB (column -> description).
CANONICAL_COLUMNS: dict[str, str] = {
    "job_id": "Stable identifier (source id, or SHA-1 of title/company/location/date)",
    "title": "Job title as posted",
    "role": "Standardised role family",
    "role_source": "'source' if provided by the dataset, 'inferred_from_title', or 'unknown'",
    "company": "Hiring company",
    "location": "Location string as posted (cleaned)",
    "city": "City parsed from location (may be null)",
    "region": "State/region parsed from location (may be null)",
    "us_state": "Two-letter US state code when resolvable",
    "country": "Country",
    "is_remote": "Remote / work-from-home posting",
    "employment_type": "Normalised employment type (may combine several, e.g. 'Full-time and Contractor')",
    "employment_type_primary": "First employment type listed",
    "experience_level": "Seniority level",
    "experience_source": "'reported' or 'inferred_from_title' or 'unknown'",
    "posted_date": "Posting date",
    "posted_month": "First day of the posting month",
    "source_platform": "Job board / aggregator the posting came from",
    "salary_period": "Pay period as reported: year, month, week, day, hour (null if none)",
    "salary_amount": "Reported pay in the reported period units (midpoint if a range)",
    "salary_min": "Reported range minimum (period units)",
    "salary_max": "Reported range maximum (period units)",
    "salary_annual": "Annual pay: reported annual figure, or estimated by annualisation",
    "salary_status": "'reported' (annual figure reported), 'estimated' (annualised), 'missing', 'invalid'",
    "salary_issue": "Why a salary is invalid/unusable (null when fine)",
    "salary_currency": "ISO currency code, or 'UNKNOWN'",
    "currency_source": "'reported', 'inferred_from_country', or 'unknown'",
    "degree_mentioned": "Posting mentions a degree requirement (null if unknown)",
    "health_insurance": "Posting mentions health insurance (null if unknown)",
    "skills_text": "Comma-separated display names of the posting's skills",
    "skill_count": "Number of distinct canonical skills",
    "description": "Description text when the source provides it",
}
