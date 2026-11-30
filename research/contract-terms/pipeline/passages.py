"""The pieces of a contract a model reads: the passages about duration, renewal and notice.

A whole contract does not fit a small model well (and costs time), so the text
is cut into overlapping windows and the windows with the most renewal words are
kept, each with its page. Sentence splitting is not used: PDF text breaks
sentences on abbreviations ("racc. A/R"), and a clause cut in two loses its number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STRONG = re.compile(r"tacit|rinnov|disdett|proroga|indeterminat", re.I)
_WEAK = re.compile(r"durata|scadenz|preavviso|recess|decorr", re.I)


@dataclass(frozen=True)
class Passage:
    page: int  # 1-based
    text: str
    score: int


def select_passages(pages: list[str], limit: int = 6, window: int = 700, step: int = 350) -> list[Passage]:
    """The `limit` best windows, in reading order; overlapping windows of the same page are merged first."""
    scored: list[tuple[int, int, int]] = []  # (page index, start, score)
    flats = [re.sub(r"\s+", " ", page) for page in pages]
    for index, flat in enumerate(flats):
        for start in range(0, max(1, len(flat) - step), step):
            chunk = flat[start:start + window]
            score = 2 * len(_STRONG.findall(chunk)) + len(_WEAK.findall(chunk))
            if score:
                scored.append((index, start, score))
    best = sorted(scored, key=lambda item: -item[2])[:limit]
    best.sort(key=lambda item: (item[0], item[1]))
    passages: list[Passage] = []
    for index, start, score in best:
        end = start + window
        previous = passages[-1] if passages else None
        if previous and previous.page == index + 1 and _end_of(previous, flats[index]) >= start:
            merged_start = flats[index].find(previous.text)
            text = flats[index][merged_start:end]
            passages[-1] = Passage(previous.page, text, previous.score + score)
        else:
            passages.append(Passage(index + 1, flats[index][start:end], score))
    return passages


def _end_of(passage: Passage, flat: str) -> int:
    begin = flat.find(passage.text)
    return begin + len(passage.text) if begin >= 0 else -1
