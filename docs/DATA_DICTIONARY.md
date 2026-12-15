# Data dictionary

## 1. Source dataset — `lukebarousse/data_jobs` (raw, 17 columns)

| Column | Type | Description (from the dataset card / observed) | Used as |
|---|---|---|---|
| `job_title_short` | text | Standardised role (10 values), produced by the author's classifier | `role` |
| `job_title` | text | Title as posted | `title` |
| `job_location` | text | Location string (“Anywhere” = remote) | `location`, parsed to `city`/`region`/`us_state` |
| `job_via` | text | Job board, e.g. “via LinkedIn” | `source_platform` (prefix “via ” removed) |
| `job_schedule_type` | text | Full-time, Contractor, combinations… | `employment_type`, `employment_type_primary` |
| `job_work_from_home` | bool | Remote flag | `is_remote` |
| `search_location` | text | Location used by the collector's search query | not used |
| `job_posted_date` | timestamp | Posting time | `posted_date` (day), `posted_month` |
| `job_no_degree_mention` | bool | No degree requirement mentioned | negated → `degree_mentioned` |
| `job_health_insurance` | bool | Health insurance mentioned | `health_insurance` |
| `job_country` | text | Country | `country` |
| `salary_rate` | text | year / hour / month / week / day | `salary_period` |
| `salary_year_avg` | float | Annual salary (average of range) | `salary_amount` when rate = year |
| `salary_hour_avg` | float | Hourly salary (average of range) | `salary_amount` when rate = hour |
| `company_name` | text | Employer | `company` |
| `job_skills` | text (list literal) | Skills extracted by the author | parsed → `job_skills` table via taxonomy |
| `job_type_skills` | text (dict literal) | Skills grouped by type | not used (JobScope uses its own taxonomy categories) |

**There is no currency column.** See §4.

## 2. Processed table `jobs` (one row per de-duplicated posting)

| Column | Type | Description |
|---|---|---|
| `job_id` | VARCHAR | Source id if provided; otherwise first 16 hex chars of SHA-1 over title, company, location, posting day and an ordinal |
| `title` | VARCHAR | Job title as posted (whitespace-normalised) |
| `role` | VARCHAR | Role family |
| `role_source` | VARCHAR | `source` · `inferred_from_title` (rules in `config/roles.yaml`) · `unknown` |
| `company` | VARCHAR | Hiring company |
| `location` | VARCHAR | Cleaned location string; remote “Anywhere” postings become `Remote` |
| `city` | VARCHAR | Parsed city (nullable) |
| `region` | VARCHAR | Parsed state/region (nullable) |
| `us_state` | VARCHAR | Two-letter US state code when resolvable (never set for non-US countries) |
| `country` | VARCHAR | Country (aliases such as “USA”, “UK” normalised) |
| `is_remote` | BOOLEAN | Remote flag (from source flag or remote location tokens) |
| `employment_type` | VARCHAR | Normalised type, combinations kept (“Full-time and Contractor”) |
| `employment_type_primary` | VARCHAR | First listed type (used for filtering) |
| `experience_level` | VARCHAR | Intern · Junior · Mid-level · Senior · Lead / Principal · Manager / Director · Not specified |
| `experience_source` | VARCHAR | `reported` · `inferred_from_title` · `unknown` |
| `posted_date` | TIMESTAMP | Posting date (time truncated) |
| `posted_month` | TIMESTAMP | First day of the posting month |
| `source_platform` | VARCHAR | Job board |
| `salary_period` | VARCHAR | year · month · week · day · hour (null if none) |
| `salary_amount` | DOUBLE | Pay in period units (midpoint if a min/max range) |
| `salary_min`, `salary_max` | DOUBLE | Reported range bounds (period units; swapped if reversed) |
| `salary_annual` | DOUBLE | Annual figure — reported (period = year) or estimated (× factor) |
| `salary_status` | VARCHAR | `reported` · `estimated` · `missing` · `invalid` |
| `salary_issue` | VARCHAR | Reason for `invalid` (e.g. “pay period unknown”, outside plausible range) |
| `salary_currency` | VARCHAR | ISO code or `UNKNOWN` |
| `currency_source` | VARCHAR | `reported` · `inferred_from_country` · `unknown` |
| `degree_mentioned` | BOOLEAN | Degree requirement mentioned (nullable) |
| `health_insurance` | BOOLEAN | Health insurance mentioned (nullable) |
| `skills_text` | VARCHAR | Comma-separated display names of the posting's skills |
| `skill_count` | INTEGER | Number of distinct canonical skills |
| `description` | VARCHAR | Description when the input provides one (null for `data_jobs`) |

## 3. Other tables

**`job_skills`** — `job_id`, `skill_id` (one row per posting and canonical skill).

**`skills`** — `skill_id`, `name`, `category`, `category_label`, `low_quality` (taxonomy flag for
source tokens that are frequently false positives), `in_taxonomy`, `n_jobs`.

**`job_skills_enriched`** (view) — `job_skills` joined with `skills`.

**`metadata`** — key/value JSON: `provenance` (source, license, attribution, file checksum,
pipeline version, processing steps, timestamp, sample parameters) and `quality_report`.

## 4. Salary & currency rules

| Situation | `salary_status` | `salary_annual` | `salary_currency` / `currency_source` |
|---|---|---|---|
| Annual amount reported | reported | amount | reported code, or `USD`/`inferred_from_country` for US postings, else `UNKNOWN` |
| Hourly/daily/weekly/monthly amount | estimated | amount × 2080 / 260 / 52 / 12 | same rules |
| Rate given but no amount | missing | null | `UNKNOWN` |
| Amount without a pay period | invalid (“pay period unknown”) | null | same rules |
| Non-positive amount, or annual value outside 5,000–2,000,000 for USD/EUR/GBP/CAD/AUD/CHF | invalid | kept for audit | same rules |

Analytics use only `reported` (default) or `reported` + `estimated` (opt-in), always within one
currency. `UNKNOWN` is never compared.

## 5. Generic import format

Any CSV with a title column. Accepted header aliases are listed in the app (*Data pipeline →
Schema & steps*) and in `jobscope/data/schema.py` (`GENERIC_ALIASES`). Skills may be a list
literal (`['python', 'sql']`) or a `;`, `|` or `,`-separated string.
