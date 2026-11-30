"""The whole extractor as BCM would run it: rules, local model, checks, guards, and agreement.

For each field:
1. the model's answer must pass verify.check (quote in the text, value in the quote);
2. a notice from a clause about prices, changes or early withdrawal is dropped (the words
   just before the quote are read too: a short quote hides what its clause is about);
3. a field the contract states with different values is left empty;
4. then rules and model are combined:
   - "agreement": a value only where both propose the same one;
   - "agreement_or_single": also where only one of them proposes a value;
   when both propose different values, the field is left empty.
What is left empty, the user fills in; nothing is saved without their confirmation.
"""

from __future__ import annotations

from .conflicts import conflicting_fields, wrong_clause
from .fields import Field
from .verify import check, same

MODES = ("agreement", "agreement_or_single")


def guarded_model(answer_fields: dict[Field, dict], pages: list[str]) -> dict[Field, str | None]:
    """The model's values that survive the checks and the two guards."""
    conflicts = conflicting_fields(pages)
    out: dict[Field, str | None] = {}
    for f in Field:
        answer = answer_fields.get(f) or {"status": "absent"}
        value = check(f, answer, pages).value
        if value is not None and (wrong_clause(f, answer.get("quote", ""), pages) or f in conflicts):
            value = None
        out[f] = value
    return out


def guarded_rules(rules: dict[Field, str | None], pages: list[str],
                  sentences: dict[Field, str] | None = None) -> dict[Field, str | None]:
    """The rules' values, with the same guards: the sentence each value came from, and conflicts."""
    conflicts = conflicting_fields(pages)
    sentences = sentences or {}
    return {f: None if f in conflicts or wrong_clause(f, sentences.get(f, ""), pages) else rules.get(f) for f in Field}


def combine(rules: dict[Field, str | None], model: dict[Field, str | None], mode: str = "agreement") -> dict[Field, str | None]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    out: dict[Field, str | None] = {}
    for f in Field:
        a, b = rules.get(f), model.get(f)
        if a is not None and b is not None:
            out[f] = a if same(f, a, b) else None
        elif mode == "agreement_or_single":
            out[f] = a if a is not None else b
        else:
            out[f] = None
    return out
