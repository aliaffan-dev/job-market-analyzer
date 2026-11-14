"""Structured logging configuration.

Logs are emitted as single-line ``key=value`` records so they are easy to grep locally and
readable in Streamlit Cloud logs. User content (resume text, uploaded file contents) is never
logged — only sizes and counts.
"""

from __future__ import annotations

import logging
import os
from typing import Any

_CONFIGURED = False


class KeyValueFormatter(logging.Formatter):
    """Format records as ``ts level logger msg key=value ...``."""

    def format(self, record: logging.LogRecord) -> str:
        base = (
            f"{self.formatTime(record, '%Y-%m-%dT%H:%M:%S')} {record.levelname} "
            f"{record.name} {record.getMessage()}"
        )
        extra: dict[str, Any] = getattr(record, "fields", {}) or {}
        if extra:
            base += " " + " ".join(f"{k}={v!r}" for k, v in sorted(extra.items()))
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def configure_logging(level: str | None = None) -> None:
    """Configure the ``jobscope`` logger once (idempotent)."""
    global _CONFIGURED  # noqa: PLW0603 - module-level idempotence flag
    if _CONFIGURED:
        return
    logger = logging.getLogger("jobscope")
    logger.setLevel(level or os.environ.get("JOBSCOPE_LOG_LEVEL", "INFO").upper())
    handler = logging.StreamHandler()
    handler.setFormatter(KeyValueFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of ``jobscope``."""
    configure_logging()
    return logging.getLogger(name if name.startswith("jobscope") else f"jobscope.{name}")


def log_event(logger: logging.Logger, msg: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log ``msg`` with structured ``fields``."""
    logger.log(level, msg, extra={"fields": fields})
