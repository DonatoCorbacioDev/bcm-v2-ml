"""What is checked on a model's answer before it is believed, and how values are compared.

A "found" answer survives only if:
- its quote is really in the contract (spaces and line breaks of PDF text do
  not count); otherwise it is invented;
- the number it proposes is in its quote, in digits or in words ("novanta");
- a date's day, month and year are in its quote: in digits, or written as
  Italian contracts do ("31 gennaio 2027").
What fails is turned into an abstention, and the reason is kept.

Values are compared in one canonical form: "1 anni" equals "12 mesi"; months
and days are never converted into each other, because three months are not
always 90 days.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .fields import Field

_WORDS = {
    "uno": 1, "un": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7, "otto": 8,
    "nove": 9, "dieci": 10, "dodici": 12, "quindici": 15, "diciotto": 18, "venti": 20, "ventuno": 21,
    "ventiquattro": 24, "trenta": 30, "trentasei": 36, "quarantacinque": 45, "sessanta": 60, "novanta": 90,
    "centoventi": 120, "centottanta": 180, "anno": 1, "annuale": 1, "annuali": 1,
}


_MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
           "ottobre", "novembre", "dicembre"]


def _date_in_words(year: str, month: str, day: str, quote: str) -> bool:
    """The whole date written out in the quote, in this order: "1 febbraio 2026", "1° febbraio 2026"."""
    name = _MONTHS[int(month) - 1]
    return re.search(rf"\b0?{int(day)}\s*[°º]?\s+{name}\s+{year}\b", quote, re.I) is not None


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def numbers_in(text: str) -> set[int]:
    found = {int(n) for n in re.findall(r"\d+", text)}
    found |= {value for word, value in _WORDS.items() if re.search(rf"\b{word}\b", text, re.I)}
    return found


@dataclass(frozen=True)
class Checked:
    value: str | None  # canonical, or None when the field is left empty
    reason: str  # "ok", "absent", "ambiguous", "quote not in text", "value not in quote", "bad value"


def canonical(f: Field, value, unit: str | None) -> str | None:
    """The comparable form of a value: 'true', '12 mesi', '90 giorni', '2026-12-31'."""
    if value is None or value == "":
        return None
    if f is Field.AUTO_RENEW:
        if isinstance(value, bool):
            return "true" if value else "false"
        text = str(value).strip().lower()
        return {"true": "true", "false": "false", "sì": "true", "si": "true", "no": "false"}.get(text)
    if f in (Field.START_DATE, Field.END_DATE):
        text = str(value).strip()
        return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else None
    try:
        number = int(float(str(value).replace(",", ".")))
    except ValueError:
        return None
    if unit == "anni":
        return f"{number * 12} mesi"
    if unit in ("mesi", "giorni"):
        return f"{number} {unit}"
    return f"{number} giorni" if f is Field.NOTICE_DAYS else f"{number} mesi"


def check(f: Field, answer: dict, pages: list[str]) -> Checked:
    status = answer.get("status")
    if status != "found":
        return Checked(None, "ambiguous" if status == "ambiguous" else "absent")
    value = canonical(f, answer.get("value"), answer.get("unit"))
    if value is None:
        return Checked(None, "bad value")
    quote = answer.get("quote") or ""
    if not quote.strip() or squash(quote) not in squash(" ".join(pages)):
        return Checked(None, "quote not in text")
    if f in (Field.NOTICE_DAYS, Field.RENEWAL_MONTHS):
        number = int(float(str(answer["value"]).replace(",", ".")))
        in_quote = numbers_in(quote)
        # "di anno in anno" or "annuali" given back as 12 months: the year is in the quote, the 12 is not.
        yearly = answer.get("unit") == "mesi" and number % 12 == 0 and number // 12 in in_quote and re.search(r"\bann", quote, re.I)
        if number not in in_quote and not yearly:
            return Checked(None, "value not in quote")
    if f in (Field.START_DATE, Field.END_DATE):
        year, month, day = value.split("-")
        digits = set(re.findall(r"\d+", quote))
        in_digits = {year, month, day} <= digits | {month.lstrip("0"), day.lstrip("0")}
        if not in_digits and not _date_in_words(year, month, day, quote):
            return Checked(None, "value not in quote")
    return Checked(value, "ok")


def same(f: Field, got: str | None, want: str | None) -> bool:
    """Equal in canonical form. A notice in days is accepted for one in months only at 30 days a month (and the reverse)."""
    if got is None or want is None:
        return got == want
    if got == want:
        return True
    if f is Field.NOTICE_DAYS:
        return _days(got) is not None and _days(got) == _days(want)
    return False


def _days(value: str) -> int | None:
    number, unit = value.split(" ")
    return int(number) * 30 if unit == "mesi" else int(number)
