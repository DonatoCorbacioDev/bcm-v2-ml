"""Running and measuring every system on one split of the labelled contracts, for the notebooks.

Reads the private anonymized texts and the rules' document export (data/private,
never committed). What it returns, and what the notebooks print, is numbers,
document ids and values: no contract text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .doc_eval import evaluate_documents, from_rules, rules_sentences
from .fields import Field
from .llm import ask
from .metrics import Evaluation
from .passages import select_passages
from .predictions import load_rules_export
from .system import combine, guarded_model, guarded_rules

HERE = Path(__file__).resolve().parents[1]
PRIVATE = HERE / "data" / "private"


def load_labels(split: str) -> list[dict]:
    labels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "data" / "labels").glob("*.json"))]
    return [label for label in labels if label["split"] == split and label.get("reviewed")]


def load_pages(doc: str) -> list[str]:
    return json.loads((PRIVATE / "anonymized" / f"{doc}.json").read_text(encoding="utf-8"))


@dataclass
class ModelRun:
    model: str
    answers: dict[str, dict[Field, dict]]
    elapsed_ms: dict[str, float]


def run_model(model: str, labels: list[dict]) -> ModelRun:
    answers, elapsed = {}, {}
    for label in labels:
        answer = ask(model, select_passages(load_pages(label["id"])))
        answers[label["id"]] = answer.fields
        elapsed[label["id"]] = answer.elapsed_ms
    return ModelRun(model, answers, elapsed)


def evaluate_systems(labels: list[dict], run: ModelRun) -> dict[str, Evaluation]:
    """Rules, model and their combinations, each with the same guards, on the same contracts."""
    export = load_rules_export(PRIVATE / "rules_documents.json")
    rules_raw, rules_ms = from_rules(export)
    sentences = rules_sentences(export)
    rules, model = {}, {}
    for label in labels:
        doc, pages = label["id"], load_pages(label["id"])
        rules[doc] = guarded_rules(rules_raw.get(doc, {}), pages, sentences.get(doc))
        model[doc] = guarded_model(run.answers[doc], pages)
    return {
        "rules": evaluate_documents(labels, rules, rules_ms),
        run.model: evaluate_documents(labels, model, run.elapsed_ms),
        "agreement": evaluate_documents(labels, {d: combine(rules[d], model[d]) for d in model}, run.elapsed_ms),
        "agreement_or_single": evaluate_documents(
            labels, {d: combine(rules[d], model[d], "agreement_or_single") for d in model}, run.elapsed_ms),
    }
