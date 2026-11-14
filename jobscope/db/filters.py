"""Translate UI filter selections into a parameterised SQL WHERE clause.

All user input is passed as bound parameters — never interpolated into SQL text.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date


@dataclass(frozen=True)
class JobFilter:
    """Filter state shared by all analytics pages. Empty tuples mean "no filter"."""

    roles: tuple[str, ...] = ()
    countries: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    experience_levels: tuple[str, ...] = ()
    employment_types: tuple[str, ...] = ()
    remote: str = "any"  # "any" | "remote" | "onsite"
    keyword: str = ""
    required_skills: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None  # used only with salary_min/max

    def is_empty(self) -> bool:
        return self == JobFilter()

    def without(self, *fields: str) -> JobFilter:
        """Copy with the given fields reset to their defaults."""
        defaults = JobFilter()
        return replace(self, **{f: getattr(defaults, f) for f in fields})

    def cte(self, name: str = "f") -> tuple[str, list[object]]:
        """``WITH <name> AS (SELECT * FROM jobs j WHERE ...)`` plus its parameters."""
        where, params = self.where("j")
        return f"WITH {name} AS (SELECT j.* FROM jobs j {where})", params

    def where(self, alias: str = "j") -> tuple[str, list[object]]:
        """Return ``(sql, params)``; ``sql`` starts with ``WHERE`` (``WHERE TRUE`` if empty)."""
        p = f"{alias}." if alias else ""
        clauses: list[str] = []
        params: list[object] = []

        def in_list(column: str, values: tuple[str, ...]) -> None:
            if values:
                clauses.append(f"{p}{column} IN ({', '.join('?' for _ in values)})")
                params.extend(values)

        in_list("role", self.roles)
        in_list("country", self.countries)
        in_list("location", self.locations)
        in_list("experience_level", self.experience_levels)
        in_list("employment_type_primary", self.employment_types)
        if self.remote == "remote":
            clauses.append(f"{p}is_remote")
        elif self.remote == "onsite":
            clauses.append(f"NOT {p}is_remote")
        keyword = self.keyword.strip()
        if keyword:
            for token in keyword.split()[:8]:
                like = f"%{token.replace('%', '').replace('_', '')}%"
                clauses.append(
                    f"({p}title ILIKE ? OR {p}company ILIKE ? OR {p}skills_text ILIKE ?)"
                )
                params.extend([like, like, like])
        for skill in self.required_skills:
            clauses.append(
                f"EXISTS (SELECT 1 FROM job_skills fs WHERE fs.job_id = {p}job_id AND fs.skill_id = ?)"
            )
            params.append(skill)
        if self.date_from:
            clauses.append(f"{p}posted_date >= ?")
            params.append(self.date_from)
        if self.date_to:
            clauses.append(f"{p}posted_date <= ?")
            params.append(self.date_to)
        if self.salary_min is not None or self.salary_max is not None:
            clauses.append(f"{p}salary_status IN ('reported', 'estimated')")
            if self.salary_currency:
                clauses.append(f"{p}salary_currency = ?")
                params.append(self.salary_currency)
            if self.salary_min is not None:
                clauses.append(f"{p}salary_annual >= ?")
                params.append(self.salary_min)
            if self.salary_max is not None:
                clauses.append(f"{p}salary_annual <= ?")
                params.append(self.salary_max)
        return ("WHERE " + " AND ".join(clauses)) if clauses else "WHERE TRUE", params
