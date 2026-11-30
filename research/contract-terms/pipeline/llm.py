"""Asking a local model (Ollama) for the contract terms, in a fixed JSON shape.

The model gets the selected passages, never the whole contract, and must answer
for every field: "found" with the value, its unit and the words copied from the
text, or "absent" / "ambiguous". It runs at temperature 0, on this machine: no
contract text leaves it.

The examples in the prompt are invented: never taken from a contract that is
measured, least of all from the blind tests.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .fields import Field
from .passages import Passage

OLLAMA_URL = "http://localhost:11434/api/chat"

_FIELD_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["found", "absent", "ambiguous"]},
        "value": {"type": ["string", "number", "boolean", "null"]},
        "unit": {"type": ["string", "null"], "enum": ["giorni", "mesi", "anni", None]},
        "quote": {"type": "string"},
    },
    "required": ["status", "value", "unit", "quote"],
}
SCHEMA = {
    "type": "object",
    "properties": {f.value: _FIELD_SCHEMA for f in Field},
    "required": [f.value for f in Field],
}

SYSTEM = """Sei un assistente che legge condizioni generali di contratti italiani tra aziende.
Per ogni campo rispondi con:
- "found" solo se il testo lo dice chiaramente: "value", "unit" e "quote" (parole COPIATE IDENTICHE dal testo, al massimo 25 parole);
- "absent" se il testo non lo dice (per esempio rimanda al frontespizio, al modulo d'ordine o lascia uno spazio vuoto);
- "ambiguous" se il testo dà valori diversi per casi diversi o non si capisce quale vale.
Non indovinare mai: un campo vuoto è meglio di un valore sbagliato.

Campi:
- AUTO_RENEW: il contratto si rinnova tacitamente o automaticamente alla scadenza? value true o false. Un contratto "a tempo indeterminato" fin dall'inizio non si rinnova: false.
- NOTICE_DAYS: il preavviso per la DISDETTA, cioè per non far rinnovare il contratto alla scadenza. value numero, unit "giorni" o "mesi" come scritto (non convertire). Non è il preavviso di recesso anticipato, né quello per cambiare i prezzi.
- RENEWAL_MONTHS: la durata di ogni rinnovo. value numero, unit "mesi" o "anni" come scritto ("di anno in anno" = 1 anni). Se si rinnova "a tempo indeterminato": absent.
- START_DATE e END_DATE: solo date di calendario scritte nel testo, in formato AAAA-MM-GG. "Dalla firma" o "dall'attivazione" non sono date: absent.
Per gli assenti: value null, unit null, quote "".
Rispondi solo con il JSON."""

EXAMPLE_TEXT = """[pagina 2] Art. 4 Durata. Il contratto ha durata di ventiquattro mesi dalla data di attivazione e si rinnova tacitamente per periodi di dodici mesi, salvo disdetta da inviarsi a mezzo PEC almeno 45 giorni prima della scadenza. Il Fornitore può modificare i prezzi con preavviso di 60 giorni. Il Cliente può recedere in ogni momento con preavviso di 30 giorni."""
EXAMPLE_ANSWER = {
    "AUTO_RENEW": {"status": "found", "value": True, "unit": None, "quote": "si rinnova tacitamente per periodi di dodici mesi"},
    "NOTICE_DAYS": {"status": "found", "value": 45, "unit": "giorni", "quote": "almeno 45 giorni prima della scadenza"},
    "RENEWAL_MONTHS": {"status": "found", "value": 12, "unit": "mesi", "quote": "per periodi di dodici mesi"},
    "START_DATE": {"status": "absent", "value": None, "unit": None, "quote": ""},
    "END_DATE": {"status": "absent", "value": None, "unit": None, "quote": ""},
}


@dataclass(frozen=True)
class ModelAnswer:
    fields: dict[Field, dict]
    elapsed_ms: float
    raw: str


Sender = Callable[[dict], dict]


def ollama_sender(url: str = OLLAMA_URL, timeout: float = 600) -> Sender:
    def send(body: dict) -> dict:
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    return send


def build_messages(passages: list[Passage]) -> list[dict]:
    text = "\n\n".join(f"[pagina {p.page}] {p.text}" for p in passages)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": EXAMPLE_TEXT},
        {"role": "assistant", "content": json.dumps(EXAMPLE_ANSWER, ensure_ascii=False)},
        {"role": "user", "content": text},
    ]


def ask(model: str, passages: list[Passage], send: Sender | None = None) -> ModelAnswer:
    """One contract, one call. A reply that is not the expected JSON counts as all fields absent."""
    body = {
        "model": model,
        "messages": build_messages(passages),
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192, "seed": 7},
    }
    if model.startswith("qwen3"):
        body["think"] = False  # the long reasoning mode is slower and not needed for copying a clause
    started = time.perf_counter()
    reply = (send or ollama_sender())(body)
    elapsed = (time.perf_counter() - started) * 1000
    raw = reply.get("message", {}).get("content", "")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}
    fields = {f: parsed.get(f.value) if isinstance(parsed.get(f.value), dict) else {"status": "absent"} for f in Field}
    return ModelAnswer(fields=fields, elapsed_ms=elapsed, raw=raw)
