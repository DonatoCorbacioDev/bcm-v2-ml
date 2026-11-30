"""Every measured run is kept: what was run, on which data, and what came out.

A blind split is measured once per configuration; keeping each run makes it
visible when the same blind cases are being looked at again and again.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .metrics import Evaluation

RESULTS = Path(__file__).resolve().parents[1] / "results"


def save_run(name: str, config: dict, evaluations: dict[str, Evaluation], results: Path = RESULTS) -> Path:
    """Writes results/<timestamp>_<name>.json with the configuration and, per split group, the numbers."""
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = results / f"{stamp}_{name}.json"
    payload = {
        "name": name,
        "createdAt": stamp,
        "config": config,
        "results": {
            group: {
                "cases": ev.cases,
                "table": ev.table(),
                "latency": ev.latency(),
                "critical_mistakes": [
                    {"case": m.case_id, "field": m.field.value, "got": m.got, "expected": m.expected}
                    for m in ev.critical_mistakes
                ],
            }
            for group, ev in evaluations.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
