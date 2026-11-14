"""Tests for the skill taxonomy."""

from __future__ import annotations

import pytest

from jobscope.exceptions import ConfigError
from jobscope.nlp.taxonomy import UNCATEGORIZED, parse_taxonomy


def test_default_taxonomy_loads_and_is_consistent(taxonomy):
    assert len(taxonomy.skills) > 200
    for skill in taxonomy.skills.values():
        assert skill.category in taxonomy.categories


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("golang", "go"),
        ("PowerBI", "power bi"),
        ("mongo", "mongodb"),
        ("no-sql", "nosql"),
        ("  SQL  Server ", "sql server"),
        ("node", "node.js"),
        ("huggingface", "hugging face"),
        ("sklearn", "scikit-learn"),
    ],
)
def test_alias_normalisation(taxonomy, token, expected):
    assert taxonomy.canonical_id(token) == expected


def test_normalize_tokens_dedupes_and_keeps_unknown(taxonomy):
    out = taxonomy.normalize_tokens(["Python", "python3", "golang", "Go", "mystery_tool", "", None])
    assert out == ["python", "go", "mystery_tool"]
    assert taxonomy.category_of("mystery_tool") == UNCATEGORIZED
    assert taxonomy.name_of("mystery_tool") == "mystery_tool"


def test_low_quality_flags(taxonomy):
    low = taxonomy.low_quality_ids()
    assert {"flow", "wire", "word"} <= low
    assert "python" not in low


def test_conflicting_aliases_are_rejected():
    data = {
        "categories": {"programming": "P"},
        "skills": {
            "a": {"name": "A", "category": "programming", "aliases": ["shared"]},
            "b": {"name": "B", "category": "programming", "aliases": ["shared"]},
        },
    }
    with pytest.raises(ConfigError, match="conflict"):
        parse_taxonomy(data)


def test_unknown_category_rejected():
    with pytest.raises(ConfigError, match="unknown category"):
        parse_taxonomy({"categories": {"x": "X"}, "skills": {"a": {"name": "A", "category": "y"}}})


def test_bad_regex_rejected():
    with pytest.raises(ConfigError, match="exclude pattern"):
        parse_taxonomy(
            {
                "categories": {"x": "X"},
                "skills": {"a": {"name": "A", "category": "x", "exclude_patterns": ["("]}},
            }
        )
