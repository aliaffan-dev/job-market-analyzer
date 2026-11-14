"""Rule-based, explainable skill extraction from free text (resumes, pasted text).

This is deliberately **not** an LLM or a statistical NER model. It is a controlled-vocabulary
matcher driven by the skill taxonomy:

1. **Confident matches** — every non-ambiguous skill id/name and every alias is matched
   case-insensitively with custom token boundaries (so ``C++``, ``C#``, ``node.js`` work and
   ``java`` does not fire inside ``javascript``). Overlapping matches keep the longest span
   (``SQL Server`` wins over ``SQL``).
2. **Context-confirmed matches** — ambiguous bare terms (``R``, ``Go``, ``C``, ``Excel``,
   ``Spark``...) are matched **case-sensitively** and accepted only when they sit inside a
   list (delimited by commas, slashes, bullets, "and"/"or", line starts/ends) **and** at least
   one confident skill appears within a small window. This rejects "I will go to the store" or
   "excel at communication" while accepting "Python, R, SQL".
3. ``exclude_patterns`` from the taxonomy veto specific readings (e.g. "excel at").
4. **Negation** (:mod:`jobscope.nlp.negation`) — after matching, clause-scoped rules move
   negated mentions ("No Java experience", "Never used SQL", "Java is not required") out of
   ``matches`` into ``negated``. Negated mentions still served as list-context anchors in step 2,
   so ambiguity handling is unchanged.

Every match records the matched text, span, method and confidence so results are auditable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from jobscope.nlp.negation import Negation, find_negations
from jobscope.nlp.taxonomy import Taxonomy, get_taxonomy

# Characters that may NOT touch a match on the left / right for it to count as a token.
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.\-])"
_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9])"
# Stricter right boundary for ambiguous bare terms: also reject "R&D", "Go-to", "C-level".
_STRICT_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#&'’\-]|\.[A-Za-z0-9])"

_LIST_CHARS_LEFT = set(",;/|•·:(*-–")
_LIST_CHARS_RIGHT = set(",;/|).")
_LIST_WORDS = {"and", "or", "&"}
# Words that may introduce a list ("proficient in C, C++"); only accepted when the term is
# immediately followed by a list delimiter.
_LEAD_WORDS = {"in", "with", "using", "including", "languages", "skills"}
CONTEXT_WINDOW = 60

HIGH = "high"
MEDIUM = "medium"


@dataclass(frozen=True)
class SkillMatch:
    """A single detected skill occurrence."""

    skill_id: str
    name: str
    category: str
    matched_text: str
    start: int
    end: int
    method: str  # "alias" | "list_context"
    confidence: str  # "high" | "medium"


@dataclass(frozen=True)
class NegatedMatch:
    """A skill mention that was found but is negated by its context."""

    match: SkillMatch
    negation: Negation


@dataclass(frozen=True)
class ExtractionResult:
    """Result of extracting skills from a text.

    ``matches`` holds affirmed mentions only (these drive ``skill_ids`` and ``summary``);
    negated mentions are kept separately in ``negated`` for transparency.
    """

    matches: tuple[SkillMatch, ...]
    negated: tuple[NegatedMatch, ...] = ()

    @property
    def skill_ids(self) -> list[str]:
        """Unique skill ids in order of first appearance."""
        return list(dict.fromkeys(m.skill_id for m in self.matches))

    @property
    def negated_skill_ids(self) -> list[str]:
        """Skill ids mentioned only in negated contexts (never affirmed elsewhere)."""
        affirmed = set(self.skill_ids)
        return list(
            dict.fromkeys(
                n.match.skill_id for n in self.negated if n.match.skill_id not in affirmed
            )
        )

    def summary(self) -> list[dict[str, object]]:
        """One row per skill with first matched text, method, confidence and count."""
        rows: dict[str, dict[str, object]] = {}
        for m in self.matches:
            row = rows.setdefault(
                m.skill_id,
                {
                    "skill_id": m.skill_id,
                    "skill": m.name,
                    "category": m.category,
                    "matched_text": m.matched_text,
                    "method": m.method,
                    "confidence": m.confidence,
                    "occurrences": 0,
                },
            )
            row["occurrences"] = int(row["occurrences"]) + 1  # type: ignore[arg-type]
            if m.confidence == HIGH:
                row["confidence"] = HIGH
                row["method"] = m.method
        return list(rows.values())


def _phrase_regex(phrase: str) -> str:
    """Escape a phrase and let internal whitespace match any run of whitespace."""
    parts = [re.escape(p) for p in phrase.split()]
    return r"\s+".join(parts)


@dataclass(frozen=True)
class _Pattern:
    skill_id: str
    regex: re.Pattern[str]


class SkillExtractor:
    """Taxonomy-driven skill extractor. Construct once and reuse."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self._confident: list[_Pattern] = []
        self._contextual: list[_Pattern] = []
        self._excludes: dict[str, list[re.Pattern[str]]] = {}
        for skill in taxonomy.skills.values():
            phrases: set[str] = set(skill.aliases)
            if not skill.ambiguous:
                phrases |= {skill.skill_id, skill.name.lower()}
            for phrase in sorted(phrases, key=len, reverse=True):
                regex = re.compile(
                    _LEFT_BOUNDARY + _phrase_regex(phrase) + _RIGHT_BOUNDARY, re.IGNORECASE
                )
                self._confident.append(_Pattern(skill.skill_id, regex))
            for term in skill.context_terms:
                regex = re.compile(_LEFT_BOUNDARY + _phrase_regex(term) + _STRICT_RIGHT_BOUNDARY)
                self._contextual.append(_Pattern(skill.skill_id, regex))
            if skill.exclude_patterns:
                self._excludes[skill.skill_id] = [
                    re.compile(p, re.IGNORECASE) for p in skill.exclude_patterns
                ]

    # ------------------------------------------------------------------ public API
    def extract(self, text: str, detect_negation: bool = True) -> ExtractionResult:
        """Extract skills from ``text``. Returns matches sorted by position.

        With ``detect_negation`` (default), negated mentions are moved to ``result.negated``.
        """
        if not text or not text.strip():
            return ExtractionResult(matches=())

        confident = self._resolve_overlaps(
            [
                self._make_match(p.skill_id, text, m, "alias", HIGH)
                for p in self._confident
                for m in p.regex.finditer(text)
                if not self._excluded(p.skill_id, text, m.start())
            ]
        )
        taken = [(m.start, m.end) for m in confident]
        contextual: list[SkillMatch] = []
        for p in self._contextual:
            for m in p.regex.finditer(text):
                start, end = m.start(), m.end()
                if any(start < e and end > s for s, e in taken):
                    continue
                if self._excluded(p.skill_id, text, start):
                    continue
                if self._in_list_context(text, start, end, confident):
                    contextual.append(self._make_match(p.skill_id, text, m, "list_context", MEDIUM))
        all_matches = self._resolve_overlaps(confident + contextual)
        if not detect_negation:
            return ExtractionResult(matches=tuple(all_matches))
        negations = find_negations(text, all_matches)
        affirmed = tuple(m for i, m in enumerate(all_matches) if i not in negations)
        negated = tuple(NegatedMatch(all_matches[i], negations[i]) for i in sorted(negations))
        return ExtractionResult(matches=affirmed, negated=negated)

    def extract_ids(self, text: str) -> list[str]:
        """Convenience wrapper returning only unique skill ids."""
        return self.extract(text).skill_ids

    # ------------------------------------------------------------------ internals
    def _make_match(
        self, skill_id: str, text: str, m: re.Match[str], method: str, confidence: str
    ) -> SkillMatch:
        return SkillMatch(
            skill_id=skill_id,
            name=self.taxonomy.name_of(skill_id),
            category=self.taxonomy.category_of(skill_id),
            matched_text=text[m.start() : m.end()],
            start=m.start(),
            end=m.end(),
            method=method,
            confidence=confidence,
        )

    def _excluded(self, skill_id: str, text: str, start: int) -> bool:
        return any(p.match(text, start) for p in self._excludes.get(skill_id, ()))

    @staticmethod
    def _resolve_overlaps(matches: Iterable[SkillMatch]) -> list[SkillMatch]:
        """Keep the longest match among overlapping spans (ties: earliest, then id)."""
        ordered = sorted(matches, key=lambda m: (-(m.end - m.start), m.start, m.skill_id))
        kept: list[SkillMatch] = []
        for m in ordered:
            if all(m.end <= k.start or m.start >= k.end for k in kept):
                kept.append(m)
        return sorted(kept, key=lambda m: (m.start, m.skill_id))

    @staticmethod
    def _in_list_context(text: str, start: int, end: int, confident: list[SkillMatch]) -> bool:
        """True when [start, end) is a list item next to a confidently detected skill."""
        right_ok = _right_delimited(text, end)
        left_ok = _left_delimited(text, start) or (
            _previous_word(text, start) in _LEAD_WORDS and _next_char_is_list_char(text, end)
        )
        if not (left_ok and right_ok):
            return False
        lo, hi = start - CONTEXT_WINDOW, end + CONTEXT_WINDOW
        return any(m.end >= lo and m.start <= hi for m in confident)


def _left_delimited(text: str, start: int) -> bool:
    i = start - 1
    while i >= 0 and text[i] in " \t":
        i -= 1
    if i < 0 or text[i] in "\r\n":
        return True
    if text[i] in _LIST_CHARS_LEFT:
        return True
    word_end = i + 1
    while i >= 0 and (text[i].isalpha() or text[i] == "&"):
        i -= 1
    return text[i + 1 : word_end].lower() in _LIST_WORDS


def _previous_word(text: str, start: int) -> str:
    i = start - 1
    while i >= 0 and text[i] in " \t":
        i -= 1
    word_end = i + 1
    while i >= 0 and text[i].isalpha():
        i -= 1
    return text[i + 1 : word_end].lower()


def _next_char_is_list_char(text: str, end: int) -> bool:
    j = end
    while j < len(text) and text[j] in " \t":
        j += 1
    return j < len(text) and text[j] in ",;/|"


def _right_delimited(text: str, end: int) -> bool:
    j = end
    n = len(text)
    while j < n and text[j] in " \t":
        j += 1
    if j >= n or text[j] in "\r\n":
        return True
    if text[j] in _LIST_CHARS_RIGHT:
        return True
    word_start = j
    while j < n and (text[j].isalpha() or text[j] == "&"):
        j += 1
    return text[word_start:j].lower() in _LIST_WORDS


@lru_cache(maxsize=1)
def get_extractor() -> SkillExtractor:
    """Return a cached extractor for the default taxonomy."""
    return SkillExtractor(get_taxonomy())
