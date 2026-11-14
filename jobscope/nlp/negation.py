"""Clause-scoped negation detection for skill mentions (rule-based, NegEx-style).

Given a text and the skill matches already found by :class:`~jobscope.nlp.extractor.SkillExtractor`,
decide which mentions are negated. Two cue types are supported:

* **Pre-negation** — a cue *before* the skill negates skills that follow it in the same clause:
  "No Java experience", "Not familiar with Python", "Never used SQL", "I don't know Go".
* **Post-negation** — a "not required"-style cue *after* the skill negates skills before it:
  "Java experience is not required", "Python is not needed", "SQL isn't necessary".

Scope is deliberately narrow so that positive mentions elsewhere in a sentence survive:

* Scope never crosses a clause boundary: sentence punctuation (``. ! ? ; :``), line breaks,
  brackets, bullets, spaced dashes (" - "), or contrastive words (*but, however, although,
  though, whereas, while,
  yet, except, instead, rather, unlike*).
* Inside a clause, a comma, slash, ``&``, *and*, *or* or *nor* continues the scope **only when it
  sits directly between two skill mentions** (a coordinated list such as "No Java, Python or Go
  experience"). Any other connector ends the scope — so in "No Java experience and strong Python
  skills" only Java is negated.
* The first skill must appear within :data:`MAX_WORDS_TO_FIRST_SKILL` words of the cue, and at most
  :data:`MAX_WORDS_AFTER_SKILL` non-skill words may follow a skill before the scope closes.
* Pseudo-negations such as "not only", "not just", "not limited to", "no doubt" are ignored.

Everything is explainable: each negated mention records the cue text and its direction.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

MAX_WORDS_TO_FIRST_SKILL = 6
MAX_WORDS_AFTER_SKILL = 3

PRE_CUES = frozenset(
    {
        "no",
        "not",
        "never",
        "without",
        "none",
        "neither",
        "nor",
        "lack",
        "lacks",
        "lacking",
        "unfamiliar",
        "zero",
        "cannot",
    }
)
# "not" (or a n't-word) followed by one of these is a requirement negation ("not required").
REQUIREMENT_WORDS = frozenset(
    {
        "required",
        "needed",
        "necessary",
        "mandatory",
        "essential",
        "expected",
        "must",
        "requirement",
        "prerequisite",
        "compulsory",
    }
)
# Words allowed between the negator and the requirement word: "not strictly required".
_REQUIREMENT_FILLERS = frozenset({"a", "an", "strictly", "really", "absolutely", "actually"})
# Cue + next word combinations that do not express negation.
PSEUDO_NEGATIONS = frozenset(
    {
        ("not", "only"),
        ("not", "just"),
        ("not", "limited"),
        ("not", "least"),
        ("not", "to"),  # "not to mention"
        ("no", "doubt"),
        ("no", "matter"),
        ("no", "later"),
        ("no", "less"),
        ("without", "doubt"),
        ("never", "mind"),
    }
)
CLAUSE_BREAK_WORDS = frozenset(
    {
        "but",
        "however",
        "although",
        "though",
        "whereas",
        "while",
        "yet",
        "except",
        "instead",
        "rather",
        "unlike",
    }
)
CONNECTOR_WORDS = frozenset({"and", "or", "nor"})
_DISJUNCTIONS = frozenset({"or", "nor"})  # "/" often separates list items, not alternatives
_CLAUSE_BREAK_PUNCT = frozenset({".", "!", "?", ";", ":", "(", ")", "•", "\n", "-", "–", "—"})
_CONNECTOR_PUNCT = frozenset({",", "/", "&"})

# Words, punctuation, sentence-final periods, and dashes used as separators (" - ", " – ").
_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|[,;:/&()•!?\n]|\.(?=\s|$)|(?<=\s)[-–—](?=\s)")

SKILL = "skill"
WORD = "word"
PUNCT = "punct"


class _Span(Protocol):
    start: int
    end: int


@dataclass(frozen=True)
class Negation:
    """Why a skill mention was considered negated."""

    cue: str  # e.g. "never", "not required"
    direction: str  # "before" (cue precedes the skill) | "after" (cue follows the skill)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str  # lower-cased for words/punctuation; matched text for skills
    match_index: int = -1  # index into the matches sequence for SKILL tokens


def _is_negator(word: str) -> bool:
    return word in PRE_CUES or word.endswith(("n't", "n’t"))


def _tokenize(text: str, matches: Sequence[_Span]) -> list[_Token]:
    """Tokens in text order; each skill match becomes one SKILL token."""
    tokens: list[_Token] = []
    pos = 0
    ordered = sorted(range(len(matches)), key=lambda i: matches[i].start)

    def plain(segment: str) -> None:
        for m in _TOKEN.finditer(segment):
            value = m.group(0)
            kind = WORD if value[0].isalpha() else PUNCT
            tokens.append(_Token(kind, value.lower()))

    for i in ordered:
        match = matches[i]
        if match.start < pos:  # overlapping spans are resolved upstream; be defensive
            continue
        plain(text[pos : match.start])
        tokens.append(_Token(SKILL, text[match.start : match.end], i))
        pos = match.end
    plain(text[pos:])
    return tokens


def _clauses(tokens: list[_Token]) -> list[list[_Token]]:
    clauses: list[list[_Token]] = [[]]
    for token in tokens:
        if (token.kind == PUNCT and token.text in _CLAUSE_BREAK_PUNCT) or (
            token.kind == WORD and token.text in CLAUSE_BREAK_WORDS
        ):
            if clauses[-1]:
                clauses.append([])
            continue
        clauses[-1].append(token)
    return [c for c in clauses if c]


def _is_connector(token: _Token) -> bool:
    return (token.kind == PUNCT and token.text in _CONNECTOR_PUNCT) or (
        token.kind == WORD and token.text in CONNECTOR_WORDS
    )


def _requirement_cue_end(clause: list[_Token], i: int) -> int | None:
    """If clause[i] starts a "not required"-style cue, return the index of the requirement word."""
    token = clause[i]
    if token.kind != WORD or not (token.text == "not" or token.text.endswith(("n't", "n’t"))):
        return None
    j = i + 1
    while j < len(clause) and clause[j].kind == WORD and clause[j].text in _REQUIREMENT_FILLERS:
        j += 1
    if j < len(clause) and clause[j].kind == WORD and clause[j].text in REQUIREMENT_WORDS:
        return j
    return None


def _scope_forward(clause: list[_Token], cue_index: int) -> list[int]:
    """Skill match indices negated by a pre-negation cue at ``cue_index``."""
    negated: list[int] = []
    words_before_skill = 0
    words_after_skill = 0
    seen_skill = False
    last_was_skill = False
    i = cue_index + 1
    while i < len(clause):
        token = clause[i]
        if token.kind == SKILL:
            negated.append(token.match_index)
            seen_skill, last_was_skill, words_after_skill = True, True, 0
        elif _is_connector(token):
            next_is_skill = i + 1 < len(clause) and clause[i + 1].kind == SKILL
            # A disjunction before the first skill stays negated ("no Rust or Scala",
            # "no experience or interest in Python"); "," and "and" do not.
            disjunction_before_skill = not seen_skill and token.text in _DISJUNCTIONS
            if not ((last_was_skill and next_is_skill) or disjunction_before_skill):
                break
        else:
            last_was_skill = False
            if seen_skill:
                words_after_skill += 1
                if words_after_skill > MAX_WORDS_AFTER_SKILL:
                    break
            else:
                words_before_skill += 1
                if words_before_skill > MAX_WORDS_TO_FIRST_SKILL:
                    break
        i += 1
    return negated


def _scope_backward(clause: list[_Token], cue_index: int) -> list[int]:
    """Skill match indices negated by a post-negation cue starting at ``cue_index``."""
    negated: list[int] = []
    words_to_skill = 0
    words_past_skill = 0
    seen_skill = False
    last_was_skill = False
    i = cue_index - 1
    while i >= 0:
        token = clause[i]
        if token.kind == SKILL:
            negated.append(token.match_index)
            seen_skill, last_was_skill, words_past_skill = True, True, 0
        elif _is_connector(token):
            prev_is_skill = i - 1 >= 0 and clause[i - 1].kind == SKILL
            if not (last_was_skill and prev_is_skill):
                break
        else:
            last_was_skill = False
            if seen_skill:
                words_past_skill += 1
                if words_past_skill > MAX_WORDS_AFTER_SKILL:
                    break
            else:
                words_to_skill += 1
                if words_to_skill > MAX_WORDS_TO_FIRST_SKILL:
                    break
        i -= 1
    return negated


def find_negations(text: str, matches: Sequence[_Span]) -> dict[int, Negation]:
    """Return ``{index into matches: Negation}`` for every negated skill mention."""
    if not matches:
        return {}
    result: dict[int, Negation] = {}
    for clause in _clauses(_tokenize(text, matches)):
        i = 0
        while i < len(clause):
            token = clause[i]
            req_end = _requirement_cue_end(clause, i)
            if req_end is not None:
                cue = f"{token.text} {clause[req_end].text}"
                for idx in _scope_backward(clause, i):
                    result.setdefault(idx, Negation(cue, "after"))
                i = req_end + 1
                continue
            if token.kind == WORD and _is_negator(token.text):
                following = clause[i + 1].text if i + 1 < len(clause) else ""
                if (token.text, following) not in PSEUDO_NEGATIONS:
                    for idx in _scope_forward(clause, i):
                        result.setdefault(idx, Negation(token.text, "before"))
            i += 1
    return result
