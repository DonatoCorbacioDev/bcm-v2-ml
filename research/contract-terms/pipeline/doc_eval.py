"""Measuring an extractor on whole labelled contracts (data/labels).

The same counts as metrics.py, read against a label instead of a corpus case:
- a label "found" holds the value to find;
- "absent", "ambiguous" and "conflicting" mean the right answer is to leave the
  field empty: an empty field there is a right abstention, a value is invented
  (and critical on a field that moves a deadline).
"""

from __future__ import annotations

from .fields import CRITICAL_FIELDS, Field
from .metrics import Evaluation, Mistake
from .predictions import RulesExport
from .verify import canonical, same


def expected(label: dict) -> dict[Field, str | None]:
    """The canonical right value of every field of a label; None where the right answer is to abstain."""
    out: dict[Field, str | None] = {}
    for f in Field:
        entry = label["fields"][f.value]
        out[f] = canonical(f, entry.get("value"), entry.get("unit")) if entry.get("status") == "found" else None
    return out


def from_rules(export: RulesExport) -> tuple[dict[str, dict[Field, str | None]], dict[str, float]]:
    """The backend rules' document export in canonical form: their days are days, their months are months."""
    units = {Field.NOTICE_DAYS: "giorni", Field.RENEWAL_MONTHS: "mesi"}
    predictions = {
        doc: {f: canonical(f, prediction.value(f), units.get(f)) for f in Field}
        for doc, prediction in export.predictions.items()
    }
    timings = {doc: p.elapsed_ms for doc, p in export.predictions.items() if p.elapsed_ms is not None}
    return predictions, timings


def rules_sentences(export: RulesExport) -> dict[str, dict[Field, str]]:
    """The sentence each rule value came from, per document: the guards read it."""
    return {doc: {f: p.sentence for f, p in prediction.proposals.items() if p.sentence}
            for doc, prediction in export.predictions.items()}


def hybrid(rules: dict[Field, str | None], model: dict[Field, str | None]) -> dict[Field, str | None]:
    """Rules first: where they propose a value it stands; the model fills only what they left empty."""
    return {f: rules.get(f) if rules.get(f) is not None else model.get(f) for f in Field}


def evaluate_documents(labels: list[dict], predictions: dict[str, dict[Field, str | None]],
                       timings_ms: dict[str, float] | None = None) -> Evaluation:
    result = Evaluation()
    for label in labels:
        result.cases += 1
        doc = label["id"]
        if timings_ms and doc in timings_ms:
            result.timings_ms.append(timings_ms[doc])
        got_all = predictions.get(doc, {})
        for f, want in expected(label).items():
            got = got_all.get(f)
            counts = result.per_field[f]
            if got is None:
                if want is None:
                    counts.right_abstentions += 1
                else:
                    counts.false_negative += 1
                    counts.missed += 1
                    result.mistakes.append(Mistake(doc, label["split"], f, None, want, critical=False))
                continue
            if same(f, got, want):
                counts.true_positive += 1
                continue
            counts.false_positive += 1
            if want is not None:
                counts.false_negative += 1
            critical = f in CRITICAL_FIELDS
            counts.critical_errors += int(critical)
            result.mistakes.append(Mistake(doc, label["split"], f, got, want, critical=critical))
    return result
