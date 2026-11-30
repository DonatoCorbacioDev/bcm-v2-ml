"""Anonymizing contract text: who and where go, what the clauses say stays.

Replaced, with consistent placeholders (the same value always gets the same one):
- found by their shape: VAT numbers and tax codes, IBANs, emails (PEC too),
  phone and fax numbers, street addresses, web sites, REA and register numbers;
- given per document (they have no shape a rule can see): company and brand
  names, people (owners, signatories, contacts), with their role:
  [FORNITORE], [CLIENTE], [AZIENDA_1], [PERSONA_1]...

Kept as they are: dates, durations, notice periods, amounts and every other
word of the clauses: they are what the research measures.

`pii_findings` is the independent check run on the result: anything still
shaped like an identifier is reported, and a dataset with findings is not
committed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: longer, more specific shapes first (an IBAN contains digits a VAT rule would also take).
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("SITO", re.compile(r"\b(?:https?://)?(?:www\.)[A-Za-z0-9.-]+\.[a-z]{2,}(?:/[^\s)]*)?|https?://[^\s)]+", re.I)),
    ("IBAN", re.compile(r"\bIT\s?\d{2}\s?[A-Z]\s?(?:\d\s?){10}(?:[0-9A-Z]\s?){11}[0-9A-Z]\b")),
    ("CF", re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]\d{2}[A-Z]\d{3}[A-Z]\b")),
    ("PIVA", re.compile(r"\b(?:IT\s?)?\d{11}\b")),
    ("REA", re.compile(r"\b(?:R\.?E\.?A\.?|REA)\s*(?:n\.?\s*|nr\.?\s*|:\s*)?[A-Z]{2}\s?[-–]?\s?\d{4,7}\b", re.I)),
    # A dot or comma right after ends a sentence, unless a digit follows (15.03.2026 is a date, not a phone).
    # Never a date: "01.12.1992" or "01/12/1992" is what the research measures, not a phone number.
    ("TELEFONO", re.compile(r"(?<![\d/.,])(?!\d{1,2}[./-]\d{1,2}[./-]\d{2,4}(?!\d))"
                            r"(?:\+39[\s.]?)?(?:0\d{1,3}|3\d{2})[\s./-]?\d{2,4}[\s.-]?\d{3,4}(?![\d/]|[.,]\d)")),
    ("INDIRIZZO", re.compile(
        r"\b(?:Via|Viale|V\.le|Piazza|P\.zza|Piazzale|Corso|C\.so|Largo|Vicolo|Strada|Contrada|Località|Loc\.)"
        # The street name may start with a lowercase particle ("Via dei Mille"); a house number is required,
        # so "disdetta via PEC" is never an address.
        r"\s+(?:(?:del|dei|degli|della|delle|dello|di|de|d')\s*)?[A-ZÀ-Ý][\w'’.\- ]{1,60}?,?\s*(?:n\.?\s*|nr\.?\s*)?\d{1,4}[A-Za-z]?(?:/[A-Za-z0-9]+)?"
        r"(?:\s*[-–,]?\s*\d{5})?(?:\s+[A-ZÀ-Ý][a-zà-ÿ']+(?:\s+[A-ZÀ-Ý][a-zà-ÿ']+)?)?(?:\s*\(\s*[A-Z]{2}\s*\))?"
    )),
]

# A company name with its legal form, when not in the document's list.
_COMPANY = re.compile(
    r"\b(?:[A-ZÀ-Ý0-9][\w&'’.\-]*\s+){0,5}[A-ZÀ-Ý0-9][\w&'’.\-]*\s*,?\s*"
    r"(?:S\.?\s?p\.?\s?A\.?|S\.?\s?r\.?\s?l\.?(?:\s?s\.?)?|S\.?\s?n\.?\s?c\.?|S\.?\s?a\.?\s?s\.?|S\.?\s?c\.?\s?a\.?\s?r\.?\s?l\.?)(?![\w])"
)
_TITLED_PERSON = re.compile(
    # A title and the name after it, on the same line (a signature's "Firmato" below is not a surname).
    r"\b(?:Dott\.ssa|Dott\.|Dr\.|Ing\.|Avv\.|Rag\.|Geom\.|Sig\.ra|Sig\.|Arch\.|Prof\.)[ \t]+[A-ZÀ-Ý][a-zà-ÿ']+(?:[ \t]+[A-ZÀ-Ý][a-zà-ÿ']+){0,2}"
)


@dataclass
class Anonymized:
    """The anonymized text, and a report that says what was replaced without saying what it was."""

    text: str
    replaced: dict[str, int] = field(default_factory=dict)
    mapping: dict[str, str] = field(default_factory=dict)  # original -> placeholder: PRIVATE, never committed


class Anonymizer:
    """Consistent across a document's pages: create one per document.

    `names` maps each name the document uses (company, brand, person) to its
    role: "FORNITORE", "CLIENTE", "AZIENDA" or "PERSONA". Longer names are
    replaced first, so "Rossi Impianti S.r.l." wins over "Rossi".
    """

    def __init__(self, names: dict[str, str] | None = None) -> None:
        self._names = sorted((names or {}).items(), key=lambda kv: len(kv[0]), reverse=True)
        self._placeholders: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self.replaced: dict[str, int] = {}

    def _placeholder(self, kind: str, original: str) -> str:
        key = f"{kind}:{original.strip().lower()}"
        if key not in self._placeholders:
            if kind in ("FORNITORE", "CLIENTE"):
                self._placeholders[key] = f"[{kind}]"
            else:
                self._counters[kind] = self._counters.get(kind, 0) + 1
                self._placeholders[key] = f"[{kind}_{self._counters[kind]}]"
        self.replaced[kind] = self.replaced.get(kind, 0) + 1
        return self._placeholders[key]

    def anonymize(self, text: str) -> Anonymized:
        out = text
        for name, role in self._names:
            pattern = re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])", re.I)
            out = pattern.sub(lambda m, r=role: self._placeholder(r.upper(), m.group(0)), out)
        for kind, pattern in _PATTERNS:
            out = pattern.sub(lambda m, k=kind: self._placeholder(k, m.group(0)), out)
        out = _COMPANY.sub(lambda m: self._placeholder("AZIENDA", m.group(0)), out)
        out = _TITLED_PERSON.sub(lambda m: self._placeholder("PERSONA", m.group(0)), out)
        mapping = {k.split(":", 1)[1]: v for k, v in self._placeholders.items()}
        return Anonymized(text=out, replaced=dict(self.replaced), mapping=mapping)


def pii_findings(text: str, known_names: list[str] | None = None) -> list[tuple[str, str]]:
    """Anything in an anonymized text still shaped like an identifier, or a known name left behind.

    Placeholders are ignored. An empty list is the condition for committing a file.
    """
    findings: list[tuple[str, str]] = []
    clean = re.sub(r"\[[A-Z]+(?:_\d+)?\]", " ", text)
    for kind, pattern in _PATTERNS:
        findings += [(kind, m.group(0)) for m in pattern.finditer(clean)]
    findings += [("AZIENDA", m.group(0)) for m in _COMPANY.finditer(clean)]
    findings += [("PERSONA", m.group(0)) for m in _TITLED_PERSON.finditer(clean)]
    for name in known_names or []:
        if re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", clean, re.I):
            findings.append(("NOME", name))
    return findings
