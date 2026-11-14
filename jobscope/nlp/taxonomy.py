"""Skill taxonomy: loading, validation and normalisation of skill tokens.

The taxonomy (``config/skills_taxonomy.yaml``) is the single source of truth for canonical
skill ids, display names, categories, aliases and ambiguity rules. It is used by both the data
pipeline (normalising dataset skill tokens) and the free-text extractor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from jobscope.config import get_settings, load_yaml
from jobscope.exceptions import ConfigError

UNCATEGORIZED = "uncategorized"


@dataclass(frozen=True)
class Skill:
    """A canonical skill entry from the taxonomy."""

    skill_id: str
    name: str
    category: str
    aliases: tuple[str, ...] = ()
    ambiguous: bool = False
    context_terms: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    source_quality: str = "normal"

    @property
    def is_low_quality_source(self) -> bool:
        return self.source_quality == "low"


@dataclass
class Taxonomy:
    """Collection of skills with lookup helpers."""

    categories: dict[str, str]
    skills: dict[str, Skill]
    _token_map: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        token_map: dict[str, str] = {}
        for skill in self.skills.values():
            tokens = {skill.skill_id, skill.name, *skill.aliases, *skill.context_terms}
            for token in tokens:
                key = normalize_token(token)
                if key in token_map and token_map[key] != skill.skill_id:
                    raise ConfigError(
                        f"Taxonomy conflict: token '{token}' maps to both "
                        f"'{token_map[key]}' and '{skill.skill_id}'"
                    )
                token_map[key] = skill.skill_id
        self._token_map = token_map

    def canonical_id(self, token: str) -> str | None:
        """Map a raw dataset token (e.g. ``"golang"``) to a canonical id, or ``None``."""
        return self._token_map.get(normalize_token(token))

    def normalize_tokens(self, tokens: list[str]) -> list[str]:
        """Normalise a list of raw tokens, keeping unknown tokens (lower-cased) and deduping.

        Unknown tokens are kept rather than dropped so that analysts can see what the
        taxonomy does not yet cover; they are categorised as ``uncategorized``.
        """
        seen: dict[str, None] = {}
        for token in tokens:
            if not isinstance(token, str):
                continue
            clean = normalize_token(token)
            if not clean:
                continue
            seen.setdefault(self.canonical_id(clean) or clean, None)
        return list(seen)

    def category_of(self, skill_id: str) -> str:
        skill = self.skills.get(skill_id)
        return skill.category if skill else UNCATEGORIZED

    def name_of(self, skill_id: str) -> str:
        skill = self.skills.get(skill_id)
        return skill.name if skill else skill_id

    def low_quality_ids(self) -> set[str]:
        return {s.skill_id for s in self.skills.values() if s.is_low_quality_source}

    def category_label(self, category: str) -> str:
        return self.categories.get(category, category.replace("_", " ").title())


_WS = re.compile(r"\s+")


def normalize_token(token: str) -> str:
    """Lower-case, trim and collapse whitespace."""
    return _WS.sub(" ", token.strip().lower())


def _as_tuple(value: Any, field_name: str, skill_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"Taxonomy skill '{skill_id}': '{field_name}' must be a list of strings")
    return tuple(value)


def parse_taxonomy(data: dict[str, Any]) -> Taxonomy:
    """Validate raw YAML data and build a :class:`Taxonomy`."""
    categories = data.get("categories")
    raw_skills = data.get("skills")
    if not isinstance(categories, dict) or not isinstance(raw_skills, dict):
        raise ConfigError("Taxonomy must define 'categories' and 'skills' mappings")
    categories = {str(k): str(v) for k, v in categories.items()}
    categories.setdefault(UNCATEGORIZED, "Uncategorised")

    skills: dict[str, Skill] = {}
    for raw_id, spec in raw_skills.items():
        skill_id = normalize_token(str(raw_id))
        if not isinstance(spec, dict) or "name" not in spec or "category" not in spec:
            raise ConfigError(f"Taxonomy skill '{skill_id}' needs 'name' and 'category'")
        category = str(spec["category"])
        if category not in categories:
            raise ConfigError(f"Taxonomy skill '{skill_id}' has unknown category '{category}'")
        patterns = _as_tuple(spec.get("exclude_patterns"), "exclude_patterns", skill_id)
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"Bad exclude pattern for '{skill_id}': {exc}") from exc
        skills[skill_id] = Skill(
            skill_id=skill_id,
            name=str(spec["name"]),
            category=category,
            aliases=tuple(
                normalize_token(a) for a in _as_tuple(spec.get("aliases"), "aliases", skill_id)
            ),
            ambiguous=bool(spec.get("ambiguous", False)),
            context_terms=_as_tuple(spec.get("context_terms"), "context_terms", skill_id),
            exclude_patterns=patterns,
            source_quality=str(spec.get("source_quality", "normal")),
        )
    return Taxonomy(categories=categories, skills=skills)


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    """Load and validate a taxonomy file (defaults to the configured path)."""
    return parse_taxonomy(load_yaml(path or get_settings().path("taxonomy")))


@lru_cache(maxsize=1)
def get_taxonomy() -> Taxonomy:
    """Return the cached default taxonomy."""
    return load_taxonomy()
