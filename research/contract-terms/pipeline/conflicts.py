"""Two guards that turn a likely wrong value into an abstention, before it reaches the user.

1. A notice taken from the wrong clause: a quote about prices, or about
   leaving the contract "at any time", is not the notice that stops a renewal.
2. A contract that states different values for the same field (general terms
   covering several services, each with its own notice or period): no single
   value is right, so none is proposed.

Both are generic Italian contract wording, written from the development split;
they are measured once on the blind tests, never tuned on them.
"""

from __future__ import annotations

import re

from .fields import Field
from .verify import numbers_in

_NOT_A_RENEWAL_NOTICE = re.compile(
    r"prezz|corrispettiv|condizioni economiche|tariff|variazion|modific|in (?:qualsiasi|ogni) momento|anticipat", re.I)
_WORDS = ["trentasei", "ventiquattro", "centoventi", "sessanta", "novanta", "quindici", "ventuno", "quattro",
          "dodici", "trenta", "due", "tre", "sei", "uno", "un"]
# Longest words first and whole words only: "trentasei" is 36, never "tre" and "sei".
_WORD = r"(?:\d+|\b(?:" + "|".join(_WORDS) + r")\b)"
_PAREN = r"(?:\s*\(\w+\))?"
# A number, or two joined by "o" ("12 o 24 mesi"): both are values the text allows.
_NUMBERS = rf"({_WORD}{_PAREN}(?:\s*(?:o|oppure|e)\s*{_WORD}{_PAREN})?)"
_NOTICE = re.compile(rf"disdett\w*[^.;]{{0,160}}?\b{_NUMBERS}\s*(giorni|mesi)", re.I)
_PERIOD = re.compile(rf"rinnov\w*[^.;]{{0,120}}?\b{_NUMBERS}\s*(mesi|anni|anno)\b", re.I)
_OPEN_ENDED = re.compile(r"rinnov\w*[^.;]{0,60}?a tempo indeterminato", re.I)


def context_of(quote: str, pages: list[str], before: int = 250) -> str:
    """The quote with the words just before it in the contract: a short quote hides what its clause is about."""
    flat = re.sub(r"\s+", " ", " ".join(pages)).lower()
    needle = re.sub(r"\s+", " ", quote or "").strip().lower()
    at = flat.find(needle) if needle else -1
    return quote if at < 0 else flat[max(0, at - before):at + len(needle)]


def wrong_clause(f: Field, quote: str, pages: list[str] | None = None) -> bool:
    """True when a proposed notice comes from a clause about prices, changes or early withdrawal."""
    if f is not Field.NOTICE_DAYS:
        return False
    text = context_of(quote, pages) if pages is not None else (quote or "")
    return bool(_NOT_A_RENEWAL_NOTICE.search(text))


def _values(pattern: re.Pattern[str], text: str, skip: list[tuple[int, int]] | None = None) -> set[str]:
    out = set()
    for m in pattern.finditer(text):
        if skip and any(m.start(1) < end and start < m.end(1) for start, end in skip):
            continue
        numbers, unit = m.group(1), m.group(2).lower()
        for word in re.findall(_WORD, re.sub(r"\(\w+\)", " ", numbers), re.I):
            for n in numbers_in(word):
                out.add(f"{n * 12} mesi" if unit.startswith("ann") else f"{n} {unit}")
    return out


def conflicting_fields(pages: list[str]) -> dict[Field, set[str]]:
    """Fields for which the text states more than one value, with the values seen."""
    text = re.sub(r"\s+", " ", " ".join(pages))
    periods = _values(_PERIOD, text) | ({"tempo indeterminato"} if _OPEN_ENDED.search(text) else set())
    # A number the renewal rule reads as the renewal's length is not a notice, even after a
    # "disdetta": a heading such as "Rinnovo tacito e disdetta" runs into "si rinnova per
    # periodi di 12 mesi" in a PDF's text (found in the live test, 09/12/2026).
    renewal_lengths = [m.span(1) for m in _PERIOD.finditer(text)]
    found = {Field.NOTICE_DAYS: _values(_NOTICE, text, renewal_lengths), Field.RENEWAL_MONTHS: periods}
    return {f: values for f, values in found.items() if len(values) > 1}
