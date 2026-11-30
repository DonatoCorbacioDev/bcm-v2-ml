"""What an extractor proposed for each case, in one shape for rules and models alike."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .fields import Field


@dataclass(frozen=True)
class Proposal:
    """One proposed value, with the words and the sentence it came from (when known)."""

    field: Field
    value: str
    as_written: str | None = None
    sentence: str | None = None


@dataclass(frozen=True)
class Prediction:
    """All an extractor proposed for one case, and how long it took."""

    case_id: str
    proposals: dict[Field, Proposal] = field(default_factory=dict)
    elapsed_ms: float | None = None

    def value(self, f: Field) -> str | None:
        proposal = self.proposals.get(f)
        return proposal.value if proposal else None


@dataclass(frozen=True)
class RulesExport:
    """The backend's export of the rule-based extractor (ContractTermsPredictionsExport)."""

    meta: dict
    predictions: dict[str, Prediction]


def load_rules_export(path: Path) -> RulesExport:
    """Reads the JSON written by the backend test ContractTermsPredictionsExport."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    predictions: dict[str, Prediction] = {}
    for row in data["cases"]:
        proposals = {}
        for p in row["proposed"]:
            f = Field(p["field"])
            proposals[f] = Proposal(field=f, value=p["value"], as_written=p.get("asWritten"), sentence=p.get("sentence"))
        predictions[row["id"]] = Prediction(
            case_id=row["id"], proposals=proposals, elapsed_ms=row["elapsedMicros"] / 1000.0
        )
    return RulesExport(meta=data["meta"], predictions=predictions)
