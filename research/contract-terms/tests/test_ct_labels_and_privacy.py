"""Labels (the right answers for whole contracts) and the privacy gate on everything committed."""

import json
from pathlib import Path

from pipeline.anonymize import pii_findings
from pipeline.labels import candidate_sentences, draft, problems

HERE = Path(__file__).resolve().parents[1]
PAGES = [
    "Condizioni generali. Art. 1 Oggetto del servizio di assistenza tecnica.",
    "Art. 5 Durata. Il contratto ha durata annuale e si rinnova tacitamente di anno in anno, salvo disdetta "
    "da inviarsi a mezzo PEC almeno 90 giorni prima della scadenza. Il Cliente può recedere con preavviso di 30 giorni.",
]


def found(value, unit, quote, page, **extra) -> dict:
    return {"status": "found", "value": value, "unit": unit, "quote": quote, "page": page, "note": "", **extra}


class TestDraftsAndCandidates:
    def test_a_draft_has_every_field_to_fill_and_the_sentences_to_read(self) -> None:
        label = draft("x01", "assistenza", PAGES)
        assert all(entry["status"] == "todo" for entry in label["fields"].values())
        assert label["pages"] == 2 and label["reviewed"] is False
        assert any("rinnova tacitamente" in c["text"] and c["page"] == 2 for c in label["candidates"])

    def test_candidates_skip_what_is_not_about_duration_renewal_or_notice(self) -> None:
        assert all("Oggetto" not in c["text"] for c in candidate_sentences(PAGES))


class TestProblems:
    def test_a_complete_label_with_quotes_on_their_pages_has_none(self) -> None:
        label = draft("x01", "assistenza", PAGES)
        label["split"] = "dev"
        label["fields"] = {
            "AUTO_RENEW": found(True, None, "si rinnova tacitamente di anno in anno", 2),
            "NOTICE_DAYS": found(90, "giorni", "almeno 90 giorni prima della scadenza", 2, notice_kind="disdetta"),
            "RENEWAL_MONTHS": found(12, "mesi", "di anno in anno", 2),
            "START_DATE": {"status": "absent", "value": None, "unit": None, "quote": "", "page": None, "note": ""},
            "END_DATE": {"status": "absent", "value": None, "unit": None, "quote": "", "page": None, "note": "nel frontespizio"},
        }
        assert problems(label, PAGES) == []

    def test_a_quote_must_be_on_the_page_it_names(self) -> None:
        label = {"split": "blind", "fields": {"NOTICE_DAYS": found(90, "giorni", "almeno 90 giorni prima della scadenza", 1, notice_kind="disdetta")}}
        assert problems(label, PAGES) == ["NOTICE_DAYS: la frase non è a pagina 1"]

    def test_says_what_is_missing_or_unknown(self) -> None:
        label = {"fields": {
            "AUTO_RENEW": {"status": "todo", "unit": None},
            "NOTICE_DAYS": found(None, "settimane", "", None, notice_kind="disdetta"),
            "END_DATE": {"status": "maybe", "unit": None},
        }}
        issues = problems(label)
        assert "AUTO_RENEW: da compilare" in issues
        assert "NOTICE_DAYS: unità sconosciuta 'settimane'" in issues
        assert "NOTICE_DAYS: trovato ma senza valore" in issues
        assert "END_DATE: stato sconosciuto 'maybe'" in issues
        assert "split da scegliere (dev, blind, blind2), non None" in issues


def committed_files() -> list[Path]:
    """Every data, label and result file of this research that Git may take (data/private is never committed)."""
    files = [p for p in (HERE / "data").rglob("*.json") if "private" not in p.parts]
    files += list((HERE / "results").glob("*.json")) + list((HERE / "notebooks").glob("*.ipynb"))
    return [p for p in files if not p.name.endswith(".local.json")]  # *.local.json is ignored by Git


def test_nothing_committed_is_shaped_like_a_personal_or_company_identifier() -> None:
    """The privacy gate: a VAT number, IBAN, email, phone, address, tax code or company name left in a file fails it.

    On the owner's machine it also looks for every real name of the private list (data/private/names.json);
    in CI that list does not exist, and the shapes are checked alone.
    """
    names_file = HERE / "data" / "private" / "names.json"
    known: list[str] = []
    if names_file.exists():
        known = sorted({n for m in json.loads(names_file.read_text(encoding="utf-8")).values() if isinstance(m, dict) for n in m})
    leaks = {}
    for path in committed_files():
        findings = pii_findings(path.read_text(encoding="utf-8"), known)
        if findings:
            leaks[str(path.relative_to(HERE))] = findings[:5]
    assert leaks == {}


def test_every_reviewed_label_is_usable_and_blind_tests_are_kept() -> None:
    """A label marked reviewed has no problems left, and about a third or more of them are blind tests."""
    labels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "data" / "labels").glob("*.json"))]
    reviewed = [label for label in labels if label.get("reviewed")]
    assert all(problems(label) == [] for label in reviewed), [l["id"] for l in reviewed if problems(l)]
    if reviewed:
        blind = sum(1 for label in reviewed if label["split"].startswith("blind"))
        assert blind * 3 >= len(reviewed)
