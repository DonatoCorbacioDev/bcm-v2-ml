"""Builds the private contract dataset, step by step, on the owner's machine.

    python scripts/build_dataset.py fetch       # data/private/sources_to_fetch.json -> data/private/raw/*.pdf
    python scripts/build_dataset.py extract     # raw PDFs -> data/private/text/*.json (text per page)
    python scripts/build_dataset.py anonymize   # text -> data/private/anonymized/*.json, checked
    python scripts/build_dataset.py drafts      # anonymized -> data/labels/*.json (fields to fill in)

Everything under data/private stays on this machine (see .gitignore): the
sources list names companies and URLs, the raw and anonymized full texts are
third parties' documents. Only data/labels (anonymized, short quotes) is
committed, after the privacy test passes.

Needs pypdf for "extract" (requirements.txt in this folder).
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.anonymize import Anonymizer, pii_findings  # noqa: E402
from pipeline.labels import draft  # noqa: E402

PRIVATE = ROOT / "data" / "private"
LABELS = ROOT / "data" / "labels"


def fetch() -> None:
    """Downloads each public PDF; records what came in (hash, size) in the private manifest."""
    raw = PRIVATE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for source in json.loads((PRIVATE / "sources_to_fetch.json").read_text(encoding="utf-8")):
        entry = dict(source)
        try:
            request = urllib.request.Request(source["url"], headers={"User-Agent": "Mozilla/5.0 (research)"})
            data = urllib.request.urlopen(request, timeout=40).read()
            if not data.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            (raw / f"{source['id']}.pdf").write_bytes(data)
            entry.update(ok=True, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        except Exception as error:  # noqa: BLE001 - a site that refuses is reported, never forced
            entry.update(ok=False, error=f"{type(error).__name__}: {error}"[:160])
        manifest.append(entry)
        print(source["id"], "ok" if entry["ok"] else "non scaricato")
    (PRIVATE / "sources.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")


def extract() -> None:
    from pypdf import PdfReader

    out = PRIVATE / "text"
    out.mkdir(exist_ok=True)
    for pdf in sorted((PRIVATE / "raw").glob("*.pdf")):
        pages = [page.extract_text() or "" for page in PdfReader(str(pdf)).pages]
        (out / f"{pdf.stem}.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        empty = sum(1 for p in pages if len(p.strip()) < 40)
        print(f"{pdf.stem}: {len(pages)} pagine, {empty} senza testo (scansioni)")


def anonymize() -> None:
    """Each document with its own names plus the shared third parties; then every result is checked."""
    names = json.loads((PRIVATE / "names.json").read_text(encoding="utf-8"))
    all_names = sorted({n for m in names.values() if isinstance(m, dict) for n in m}, key=len, reverse=True)
    out = PRIVATE / "anonymized"
    out.mkdir(exist_ok=True)
    leftovers = 0
    for path in sorted((PRIVATE / "text").glob("*.json")):
        anonymizer = Anonymizer({**names.get("_all", {}), **names.get(path.stem, {})})
        pages = [anonymizer.anonymize(page).text for page in json.loads(path.read_text(encoding="utf-8"))]
        (out / path.name).write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        # Another document's short names ("ista") are common syllables here: only its long ones are looked for.
        own = set(names.get(path.stem, {})) | set(names.get("_all", {}))
        checked = [n for n in all_names if n in own or len(n) >= 5]
        findings = collections.Counter(kind for page in pages for kind, _ in pii_findings(page, checked))
        leftovers += sum(findings.values())
        print(f"{path.stem}: sostituiti {dict(anonymizer.replaced)} | rimasti {dict(findings) or 'nessuno'}")
    print("RIMASTI IN TOTALE:", leftovers, "(deve essere 0 prima di usare i dati)")


def drafts() -> None:
    LABELS.mkdir(parents=True, exist_ok=True)
    sectors = {s["id"]: s["sector"] for s in json.loads((PRIVATE / "sources.json").read_text(encoding="utf-8"))}
    for path in sorted((PRIVATE / "anonymized").glob("*.json")):
        target = LABELS / path.name
        if target.exists():
            print(path.stem, "esiste già: non lo sovrascrivo")
            continue
        label = draft(path.stem, sectors.get(path.stem, "altro"), json.loads(path.read_text(encoding="utf-8")))
        target.write_text(json.dumps(label, indent=2, ensure_ascii=False), encoding="utf-8")
        print(path.stem, "bozza scritta")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    steps = {"fetch": fetch, "extract": extract, "anonymize": anonymize, "drafts": drafts}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
