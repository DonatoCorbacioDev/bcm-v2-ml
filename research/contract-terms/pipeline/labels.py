"""Labels for whole contracts: the right answer per field, with the words and the page it comes from.

One JSON file per document in data/labels/, written by a person reading the
(anonymized) contract. A field is one of:
- "found": the contract states it; `value`, `unit` (as written: "giorni" or
  "mesi", never converted, three months are not always 90 days), `quote` (the
  exact anonymized words) and `page` (1-based) are required;
- "absent": the contract does not state it (e.g. the end date is on a cover
  page that is not part of these general terms);
- "ambiguous" or "conflicting": a person cannot give one value either; an
  extractor should abstain too;
- "todo": not labelled yet. A file with any "todo" is not used for measuring.

`notice_kind` tells which notice it is: the one to stop a tacit renewal
("disdetta") or the one to leave the contract early ("recesso"). Mixing them up
is one of the critical mistakes the research watches for.

`split` keeps development and blind tests apart, fixed before any model is
tried: prompts and rules are tuned on "dev" only; "blind" is measured once per
version, at the end.
"""

from __future__ import annotations

import re

from .fields import Field

STATUSES = ("todo", "found", "absent", "ambiguous", "conflicting")
UNITS = ("giorni", "mesi", "anni", None)
NOTICE_KINDS = ("disdetta", "recesso", None)
SPLITS = ("dev", "blind", "blind2")  # blind2: new contracts, after the first blind set was seen

_KEYWORDS = re.compile(r"tacit|rinnov|disdett|preavviso|recess|durata|scadenz|proroga", re.I)
_SENTENCE = re.compile(r"[^.;:!?]+[.;:!?]?")


def _empty_field() -> dict:
    return {"status": "todo", "value": None, "unit": None, "quote": "", "page": None, "note": ""}


def candidate_sentences(pages: list[str], limit: int = 15) -> list[dict]:
    """Sentences about duration, renewal, notice or withdrawal, with their page: where a person starts reading."""
    seen: set[str] = set()
    found: list[dict] = []
    for number, page in enumerate(pages, start=1):
        flat = re.sub(r"\s+", " ", page)
        for match in _SENTENCE.finditer(flat):
            sentence = match.group(0).strip()
            key = sentence.lower()
            # Short excerpts only: the full texts are third parties' and stay private.
            if 40 <= len(sentence) <= 350 and _KEYWORDS.search(sentence) and key not in seen:
                seen.add(key)
                found.append({"page": number, "text": sentence})
                if len(found) >= limit:
                    return found
    return found


def draft(doc_id: str, sector: str, pages: list[str]) -> dict:
    """A label file to fill in: every field "todo", and the candidate sentences to read first."""
    fields = {f.value: _empty_field() for f in Field}
    fields[Field.NOTICE_DAYS.value]["notice_kind"] = None
    return {
        "id": doc_id,
        "sector": sector,
        "split": None,
        "pages": len(pages),
        "source": "condizioni generali pubbliche, anonimizzate (la fonte resta nel manifest privato)",
        "fields": fields,
        "candidates": candidate_sentences(pages),
        "annotator": "",
        "reviewed": False,
    }


def problems(label: dict, pages: list[str] | None = None) -> list[str]:
    """What is wrong with a label, in plain words; empty when it can be used.

    With the document's anonymized pages, a "found" quote must really be on
    its page: a label is held to the same provenance rule as a model.
    """
    issues: list[str] = []
    if label.get("split") not in SPLITS:
        issues.append(f"split da scegliere ({', '.join(SPLITS)}), non {label.get('split')!r}")
    for name, entry in label.get("fields", {}).items():
        status = entry.get("status")
        if status not in STATUSES:
            issues.append(f"{name}: stato sconosciuto {status!r}")
            continue
        if entry.get("unit") not in UNITS:
            issues.append(f"{name}: unità sconosciuta {entry.get('unit')!r}")
        if name == Field.NOTICE_DAYS.value and entry.get("notice_kind") not in NOTICE_KINDS:
            issues.append(f"{name}: tipo di preavviso sconosciuto {entry.get('notice_kind')!r}")
        if status == "todo":
            issues.append(f"{name}: da compilare")
        if status != "found":
            continue
        if entry.get("value") in (None, ""):
            issues.append(f"{name}: trovato ma senza valore")
        if not entry.get("quote"):
            issues.append(f"{name}: trovato ma senza la frase")
        page = entry.get("page")
        if not isinstance(page, int) or page < 1:
            issues.append(f"{name}: trovato ma senza pagina")
        elif pages is not None:
            if page > len(pages):
                issues.append(f"{name}: pagina {page} oltre la fine del documento")
            elif _squash(entry["quote"]) not in _squash(pages[page - 1]):
                issues.append(f"{name}: la frase non è a pagina {page}")
    return issues


def _squash(text: str) -> str:
    """Spaces and line breaks of PDF text do not count when looking a quote up."""
    return re.sub(r"\s+", "", text).lower()
