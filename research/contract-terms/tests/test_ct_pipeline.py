"""Tests of the research pipeline: dataset, predictions, metrics, runs.

They use small hand-made data, so they run anywhere (also in this repo's CI,
where the backend is not checked out). The last test cross-checks the numbers
with the backend's own evaluation when the backend corpus is next door.
"""

import json
from pathlib import Path

import pytest

from pipeline.dataset import BLIND_SPLITS, DEFAULT_CORPUS, DEV_SPLITS, load_corpus, only, sha256_of
from pipeline.fields import Field
from pipeline.metrics import evaluate
from pipeline.predictions import Prediction, Proposal, load_rules_export
from pipeline.runs import save_run

HERE = Path(__file__).resolve().parents[1]
RULES_EXPORT = HERE / "data" / "rules_predictions.json"


@pytest.fixture
def corpus_file(tmp_path: Path) -> Path:
    data = {
        "_about": "test corpus",
        "dev": [{"id": "d1", "text": "Rinnovo tacito annuale, disdetta 90 giorni prima.",
                 "expected": {"autoRenew": True, "noticeDays": 90, "renewalMonths": 12}}],
        "dev2": [{"id": "d2", "text": "Il contratto non si rinnova.", "expected": {"autoRenew": False}}],
        "holdout": [{"id": "h1", "text": "Dal 01/01/2026 al 31/12/2026.",
                     "expected": {"startDate": "2026-01-01", "endDate": "2026-12-31"}}],
        "holdout3": [{"id": "h3", "text": "Nulla sui rinnovi.", "expected": {}}],
    }
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def predicted(case_id: str, ms: float | None = None, **values: str) -> Prediction:
    proposals = {Field[name]: Proposal(field=Field[name], value=v) for name, v in values.items()}
    return Prediction(case_id=case_id, proposals=proposals, elapsed_ms=ms)


class TestDataset:
    def test_reads_values_as_the_backend_writes_them(self, corpus_file: Path) -> None:
        d1 = load_corpus(corpus_file)[0]
        assert d1.expected == {Field.AUTO_RENEW: "true", Field.NOTICE_DAYS: "90", Field.RENEWAL_MONTHS: "12"}

    def test_a_field_the_text_does_not_state_is_absent(self, corpus_file: Path) -> None:
        d2 = load_corpus(corpus_file)[1]
        assert d2.expected == {Field.AUTO_RENEW: "false"}

    def test_keeps_development_and_blind_cases_apart(self, corpus_file: Path) -> None:
        cases = load_corpus(corpus_file)
        assert [c.id for c in only(cases, DEV_SPLITS)] == ["d1", "d2"]
        assert [c.id for c in only(cases, BLIND_SPLITS)] == ["h1", "h3"]
        assert all(c.blind for c in only(cases, BLIND_SPLITS))
        assert not any(c.blind for c in only(cases, DEV_SPLITS))


class TestMetrics:
    def test_counts_like_the_backend_evaluation(self, corpus_file: Path) -> None:
        cases = only(load_corpus(corpus_file), ("dev",))
        # Right renewal, wrong notice (counts as proposed wrong and as missed), no renewal length.
        ev = evaluate(cases, {"d1": predicted("d1", AUTO_RENEW="true", NOTICE_DAYS="60")})
        notice = ev.per_field[Field.NOTICE_DAYS]
        assert (notice.true_positive, notice.false_positive, notice.false_negative) == (0, 1, 1)
        assert ev.per_field[Field.AUTO_RENEW].precision == 1.0
        assert ev.per_field[Field.RENEWAL_MONTHS].missed == 1
        assert ev.total.precision == pytest.approx(0.5)
        assert ev.total.recall == pytest.approx(1 / 3)

    def test_a_wrong_or_invented_value_on_a_deadline_field_is_critical_a_missed_one_is_not(self, corpus_file: Path) -> None:
        cases = load_corpus(corpus_file)
        ev = evaluate(cases, {
            "d2": predicted("d2", AUTO_RENEW="true"),          # the contract excludes renewal: critical
            "h1": predicted("h1", START_DATE="2026-02-01"),    # wrong start date: not critical
            "h3": predicted("h3", NOTICE_DAYS="30"),           # invented notice: critical
        })
        kinds = {(m.case_id, m.field, m.kind, m.critical) for m in ev.mistakes}
        assert ("d2", Field.AUTO_RENEW, "wrong value", True) in kinds
        assert ("h1", Field.START_DATE, "wrong value", False) in kinds
        assert ("h3", Field.NOTICE_DAYS, "invented", True) in kinds
        assert ("h1", Field.END_DATE, "missed", False) in kinds
        assert ev.total.critical_errors == 2

    def test_tells_a_right_abstention_from_a_missed_value(self, corpus_file: Path) -> None:
        cases = only(load_corpus(corpus_file), ("holdout3",))
        ev = evaluate(cases, {})
        assert ev.total.right_abstentions == len(Field)
        assert ev.total.missed == 0
        assert ev.total.precision == 1.0 and ev.total.recall == 1.0

    def test_reports_latency_per_case(self, corpus_file: Path) -> None:
        cases = load_corpus(corpus_file)
        ev = evaluate(cases, {c.id: predicted(c.id, ms=float(i + 1)) for i, c in enumerate(cases)})
        assert ev.latency() == {"mean_ms": 2.5, "p50_ms": 2.5, "p95_ms": 4.0, "max_ms": 4.0}
        assert evaluate(cases, {}).latency() is None

    def test_the_table_has_a_row_per_field_and_one_for_all(self, corpus_file: Path) -> None:
        rows = evaluate(load_corpus(corpus_file), {}).table()
        assert [r["field"] for r in rows] == [f.value for f in Field] + ["ALL"]


class TestPredictionsAndRuns:
    def test_reads_the_backend_export(self, tmp_path: Path) -> None:
        export = {"meta": {"corpusSha256": "abc"}, "cases": [{"id": "d1", "split": "dev", "elapsedMicros": 1500, "proposed": [
            {"field": "NOTICE_DAYS", "value": "90", "asWritten": "90 giorni", "sentence": "…90 giorni prima…"}]}]}
        path = tmp_path / "export.json"
        path.write_text(json.dumps(export), encoding="utf-8")
        loaded = load_rules_export(path)
        assert loaded.meta["corpusSha256"] == "abc"
        prediction = loaded.predictions["d1"]
        assert prediction.value(Field.NOTICE_DAYS) == "90" and prediction.elapsed_ms == 1.5
        assert prediction.proposals[Field.NOTICE_DAYS].as_written == "90 giorni"

    def test_keeps_every_run_with_its_configuration(self, corpus_file: Path, tmp_path: Path) -> None:
        ev = evaluate(load_corpus(corpus_file), {"d2": predicted("d2", AUTO_RENEW="true")})
        path = save_run("unit", {"extractor": "test"}, {"all": ev}, results=tmp_path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["config"] == {"extractor": "test"}
        assert saved["results"]["all"]["critical_mistakes"] == [
            {"case": "d2", "field": "AUTO_RENEW", "got": "true", "expected": "false"}]


@pytest.mark.skipif(not (DEFAULT_CORPUS.exists() and RULES_EXPORT.exists()),
                    reason="needs the backend corpus next door and the rules export")
def test_same_numbers_as_the_backend_evaluation() -> None:
    """The backend test prints holdout3 at precision 0.94, recall 0.62: Python must agree."""
    export = load_rules_export(RULES_EXPORT)
    assert export.meta["corpusSha256"] == sha256_of(DEFAULT_CORPUS), "export made on another corpus"
    cases = load_corpus()
    holdout3 = evaluate(only(cases, ("holdout3",)), export.predictions).total
    assert round(holdout3.precision, 2) == 0.94
    assert round(holdout3.recall, 2) == 0.62
    for split in ("dev", "dev2"):
        dev = evaluate(only(cases, (split,)), export.predictions).total
        assert dev.precision == 1.0 and dev.recall == 1.0
