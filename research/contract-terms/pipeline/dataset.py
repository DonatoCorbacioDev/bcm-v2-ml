"""The evaluation corpus: hand-written Italian contract wording with the values it states.

The corpus lives in the backend (src/test/resources/contract-terms/corpus.json),
where the rule-based extractor's own test reads it: one source, never a copy
that could drift. Each case states only what its text says; a field missing
from "expected" means the text does not state it, so proposing one is a
mistake.

Splits:
- development ("dev", "dev2"): used to write or fix the rules, and the only
  cases a prompt or a check may be tuned on;
- blind ("holdout", "holdout3"): only measured, never tuned on, and never
  mixed with development in a reported number.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .fields import CORPUS_KEYS, Field

DEV_SPLITS: tuple[str, ...] = ("dev", "dev2")
BLIND_SPLITS: tuple[str, ...] = ("holdout", "holdout3")

#: bcm-v2-ml and bcm-v2-backend are checked out side by side.
DEFAULT_CORPUS = (
    Path(__file__).resolve().parents[4]
    / "bcm-v2-backend" / "src" / "test" / "resources" / "contract-terms" / "corpus.json"
)


@dataclass(frozen=True)
class Case:
    """One corpus case: its text and the values it states (as strings, like the backend)."""

    id: str
    split: str
    text: str
    expected: dict[Field, str]

    @property
    def blind(self) -> bool:
        return self.split in BLIND_SPLITS


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _as_value(raw: object) -> str:
    """The corpus' JSON value as the backend writes it: "true", "90", "2026-10-01"."""
    if isinstance(raw, bool):
        return "true" if raw else "false"
    return str(raw)


def load_corpus(path: Path = DEFAULT_CORPUS, splits: tuple[str, ...] = DEV_SPLITS + BLIND_SPLITS) -> list[Case]:
    """The corpus cases of the given splits, in file order."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases: list[Case] = []
    for split in splits:
        for item in data[split]:
            expected = {
                field: _as_value(item["expected"][key])
                for field, key in CORPUS_KEYS.items()
                if key in item["expected"]
            }
            cases.append(Case(id=item["id"], split=split, text=item["text"], expected=expected))
    return cases


def only(cases: list[Case], splits: tuple[str, ...]) -> list[Case]:
    """The cases of some splits: how a report keeps development and blind numbers apart."""
    return [case for case in cases if case.split in splits]
