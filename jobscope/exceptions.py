"""Domain exceptions. Messages are written to be shown to end users."""

from __future__ import annotations


class JobScopeError(Exception):
    """Base class for all expected, user-facing JobScope errors."""


class ConfigError(JobScopeError):
    """Configuration file missing or invalid."""


class DataValidationError(JobScopeError):
    """Input data failed validation (empty file, missing columns, malformed CSV...)."""


class DatabaseError(JobScopeError):
    """A database file is missing, unreadable or has an unexpected structure."""


class ResumeParseError(JobScopeError):
    """An uploaded resume could not be read."""
