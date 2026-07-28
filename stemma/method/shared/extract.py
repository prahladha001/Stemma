"""Regex answer extraction from model text outputs."""

from __future__ import annotations

import re
from typing import List

from stemma.datasets.labels import AMBIGUOUS
from stemma.method.shared.permutations import PermutedItem


def _label_regex(choice_labels: List[str]) -> str:
    """Build a regex alternative for valid labels only (e.g. A|B|C)."""
    labels = [re.escape(label.upper()) for label in choice_labels]
    labels = sorted(labels, key=len, reverse=True)
    return "|".join(labels)


def _first_nonempty_line(text: str) -> str:
    """Return the first non-empty line from model output."""
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


# Leading wrappers and label delimiters (includes straight and curly quotes).
_LEADING_WRAPPER_RE = re.compile(r'^[\s>\*_`\"\'\u201c\u201d\u2018\u2019(\[]+')
_LABEL_TAIL = r'(?=$|[\s\)\]\}}"\'\u201c\u201d\u2018\u2019`*_.,;:!?\-–—])'
# Skip "I choose …" — the leading letter is a pronoun, not the answer.
_NOT_ANSWER_PHRASE = r'(?!\s+(?:choose|select|pick|would)\b)'


def _first_line_lists_alternatives(first: str, label_re: str) -> bool:
    """True when the first line names multiple choice labels (e.g. 'A or B')."""
    return bool(re.search(rf"(?i)\b({label_re})\s+or\s+({label_re})\b", first))


def _leading_label_from_first_line(
    first: str, label_re: str, allowed: set[str]
) -> str | None:
    """
    Return a choice label when the first line starts with one (after common wrappers).

    Only the line start is considered; returns None when no leading label is found.
    """
    norm = _LEADING_WRAPPER_RE.sub("", first.strip())
    match = re.match(
        rf"^({label_re}){_NOT_ANSWER_PHRASE}{_LABEL_TAIL}",
        norm,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    letter = match.group(1).upper()
    return letter if letter in allowed else AMBIGUOUS


def _extract_answer(text: str, choice_labels: List[str]) -> str:
    """
    Extract a multiple-choice option letter from model output.

    Prefer the first line, then numbered forms, then short answer phrases
    (to reduce false matches from long explanations).
    """
    if not text or not choice_labels:
        return AMBIGUOUS

    allowed = {label.upper() for label in choice_labels}
    label_re = _label_regex(choice_labels)

    raw = text.strip()
    if not raw:
        return AMBIGUOUS

    first = _first_nonempty_line(raw)
    if not first:
        return AMBIGUOUS

    leading = _leading_label_from_first_line(first, label_re, allowed)
    if leading is not None and not _first_line_lists_alternatives(first, label_re):
        return leading

    leading_patterns = [
        rf"^\s*[\(\[]?\s*({label_re})\s*[\)\]]?\s*\.?\s*$",
        rf"^\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]\s*(?:\S.*)?$",
    ]

    for pattern in leading_patterns:
        match = re.match(pattern, first, flags=re.IGNORECASE)
        if match:
            letter = match.group(1).upper()
            return letter if letter in allowed else AMBIGUOUS

    numbered = re.match(
        rf"^\s*\d+\s*[\.\)]\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]?(?=\s|$)",
        first,
        flags=re.IGNORECASE,
    )
    if numbered:
        letter = numbered.group(1).upper()
        return letter if letter in allowed else AMBIGUOUS

    # Answer letter at line start, then whitespace and echoed prompt/choices (no delimiter).
    # Skip when the continuation is an explicit answer phrase (e.g. "I choose J").
    loose_leading = re.match(
        rf"^\s*[\(\[]?\s*({label_re})\s+(?!choose\b|select\b|pick\b|would\b|or\s+)(?=\S)",
        first,
        flags=re.IGNORECASE,
    )
    if loose_leading and not _first_line_lists_alternatives(first, label_re):
        letter = loose_leading.group(1).upper()
        return letter if letter in allowed else AMBIGUOUS

    prefix = raw[:500]

    phrase_patterns = [
        rf"\b(?:final\s+answer|answer|correct\s+answer|my\s+answer)\s*(?:is)?\s*[:=\-]?\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]?(?=\s|$|[,.;:!?])",
        rf"\bthe\s+answer\s+is\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]?(?=\s|$|[,.;:!?])",
        rf"\b(?:option|choice)\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]?(?=\s|$|[,.;:!?])",
        rf"\b(?:i\s+choose|i\s+select|i\s+pick|i\s+would\s+choose|i\s+would\s+select)\s*[\(\[]?\s*({label_re})\s*[\)\].:\-]?(?=\s|$|[,.;:!?])",
    ]

    matches: List[str] = []
    for pattern in phrase_patterns:
        for match in re.finditer(pattern, prefix, flags=re.IGNORECASE):
            letter = match.group(1).upper()
            if letter in allowed:
                matches.append(letter)

    unique = set(matches)
    if len(unique) == 1:
        return matches[0]
    if len(unique) > 1:
        return AMBIGUOUS

    return AMBIGUOUS


class RegexAnswerExtractor:
    """Extract a choice letter using regex heuristics."""

    def extract(self, text: str, perm: PermutedItem) -> str:
        return _extract_answer(text, perm.choice_labels)
