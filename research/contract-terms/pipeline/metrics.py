"""How an extractor is measured: per field, and on the mistakes that cost money.

The counting is the same as the backend's ContractTermsExtractorEvaluationTest,
so the numbers here and there agree:
- a right value is a true positive;
- a wrong value counts as a false positive (proposed) and a false negative
  (the stated value was not found);
- a value proposed where the text states none is a false positive;
- a stated value not proposed is a false negative (a missed value).

On top of precision and recall:
- abstentions: a field the extractor left empty, split into right ones (the
  text states nothing) and missed ones (the text states a value);
- critical errors: a wrong value proposed on a field that moves a deadline
  (see fields.CRITICAL_FIELDS). A missed value is not critical: the user sees
  an empty field and fills it; a wrong one may be trusted.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .dataset import Case
from .fields import CRITICAL_FIELDS, Field
from .predictions import Prediction


@dataclass
class FieldCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    right_abstentions: int = 0
    missed: int = 0
    critical_errors: int = 0

    @property
    def precision(self) -> float:
        proposed = self.true_positive + self.false_positive
        return 1.0 if proposed == 0 else self.true_positive / proposed

    @property
    def recall(self) -> float:
        stated = self.true_positive + self.false_negative
        return 1.0 if stated == 0 else self.true_positive / stated


@dataclass(frozen=True)
class Mistake:
    case_id: str
    split: str
    field: Field
    got: str | None
    expected: str | None
    critical: bool

    @property
    def kind(self) -> str:
        if self.got is None:
            return "missed"
        return "wrong value" if self.expected is not None else "invented"


@dataclass
class Evaluation:
    per_field: dict[Field, FieldCounts] = field(default_factory=lambda: {f: FieldCounts() for f in Field})
    mistakes: list[Mistake] = field(default_factory=list)
    timings_ms: list[float] = field(default_factory=list)
    cases: int = 0

    @property
    def total(self) -> FieldCounts:
        total = FieldCounts()
        for counts in self.per_field.values():
            total.true_positive += counts.true_positive
            total.false_positive += counts.false_positive
            total.false_negative += counts.false_negative
            total.right_abstentions += counts.right_abstentions
            total.missed += counts.missed
            total.critical_errors += counts.critical_errors
        return total

    @property
    def critical_mistakes(self) -> list[Mistake]:
        return [m for m in self.mistakes if m.critical]

    def latency(self) -> dict[str, float] | None:
        """Per case, in milliseconds: mean, median, 95th percentile, worst."""
        if not self.timings_ms:
            return None
        ordered = sorted(self.timings_ms)
        p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
        return {
            "mean_ms": statistics.fmean(ordered),
            "p50_ms": statistics.median(ordered),
            "p95_ms": p95,
            "max_ms": ordered[-1],
        }

    def table(self) -> list[dict]:
        """One row per field and one for all fields: what a notebook shows as a table."""
        rows = []
        for name, counts in [*((f.value, c) for f, c in self.per_field.items()), ("ALL", self.total)]:
            rows.append({
                "field": name,
                "precision": round(counts.precision, 3),
                "recall": round(counts.recall, 3),
                "right": counts.true_positive,
                "wrong_or_invented": counts.false_positive,
                "missed": counts.missed,
                "right_abstentions": counts.right_abstentions,
                "critical_errors": counts.critical_errors,
            })
        return rows


def evaluate(cases: list[Case], predictions: dict[str, Prediction]) -> Evaluation:
    """Measures the predictions on the cases. A case with no prediction counts as all empty."""
    result = Evaluation()
    for case in cases:
        result.cases += 1
        prediction = predictions.get(case.id, Prediction(case_id=case.id))
        if prediction.elapsed_ms is not None:
            result.timings_ms.append(prediction.elapsed_ms)
        for f in Field:
            want = case.expected.get(f)
            got = prediction.value(f)
            counts = result.per_field[f]
            if got is None:
                if want is None:
                    counts.right_abstentions += 1
                else:
                    counts.false_negative += 1
                    counts.missed += 1
                    result.mistakes.append(Mistake(case.id, case.split, f, None, want, critical=False))
                continue
            if got == want:
                counts.true_positive += 1
                continue
            counts.false_positive += 1
            if want is not None:
                counts.false_negative += 1
            critical = f in CRITICAL_FIELDS
            if critical:
                counts.critical_errors += 1
            result.mistakes.append(Mistake(case.id, case.split, f, got, want, critical=critical))
    return result
