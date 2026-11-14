"""Configuration loading.

Settings live in ``config/settings.yaml``. Paths are resolved relative to the project root so
that the app works identically locally and on Streamlit Community Cloud.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from jobscope.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dict, raising :class:`ConfigError` on any problem."""
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at the top level of {path}")
    return data


@dataclass(frozen=True)
class Settings:
    """Typed view over ``settings.yaml``."""

    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"Missing settings section: '{name}'")
        return value

    def path(self, key: str) -> Path:
        """Return an absolute path for a key in the ``paths`` section."""
        rel = self.section("paths").get(key)
        if not rel:
            raise ConfigError(f"Missing path setting: paths.{key}")
        return (PROJECT_ROOT / rel).resolve()

    @property
    def app(self) -> dict[str, Any]:
        return self.section("app")

    @property
    def dataset(self) -> dict[str, Any]:
        return self.section("dataset")

    @property
    def salary(self) -> dict[str, Any]:
        return self.section("salary")

    @property
    def currency(self) -> dict[str, Any]:
        return self.section("currency")

    @property
    def analysis(self) -> dict[str, Any]:
        return self.section("analysis")

    @property
    def upload(self) -> dict[str, Any]:
        return self.section("upload")

    @property
    def log_level(self) -> str:
        return os.environ.get("JOBSCOPE_LOG_LEVEL", "INFO").upper()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings(raw=load_yaml(SETTINGS_PATH))
