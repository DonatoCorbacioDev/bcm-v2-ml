"""Passages, the model call (with a fake model), the checks on its answers and the document evaluation.

No real model runs here: the tests must pass in CI, without Ollama.
"""

import json

from pipeline.doc_eval import evaluate_documents, expected, from_rules, hybrid
from pipeline.predictions import Prediction, Proposal, RulesExport
from pipeline.fields import Field
from pipeline.llm import ask
from pipeline.passages import select_passages
from pipeline.verify import canonical, check, same

PAGES = [
    "Condizioni generali di fornitura. Art. 1 Oggetto. Il servizio comprende assistenza e ricambi. " * 3,
    "Art. 5 Durata. Il contratto ha durata annuale e si rinnova tacitamente di anno in anno, salvo disdetta "
    "da inviarsi a mezzo PEC almeno novanta giorni prima della scadenza. Il Cliente può recedere con preavviso di 30 giorni.",
]


def found(value, unit, quote):
    return {"status": "found", "value": value, "unit": unit, "quote": quote}


class TestPassages:
    def test_keeps_the_renewal_clause_with_its_page_and_drops_the_rest(self) -> None:
        passages = select_passages(PAGES, limit=2)
        assert [p.page for p in passages] == [2]
        assert "rinnova tacitamente" in passages[0].text


class TestCheck:
    def test_a_quote_copied_from_the_text_and_a_value_written_in_words_pass(self) -> None:
        checked = check(Field.NOTICE_DAYS, found(90, "giorni", "almeno novanta giorni prima della scadenza"), PAGES)
        assert checked == check(Field.NOTICE_DAYS, found("90", "giorni", "almeno  novanta\ngiorni prima della scadenza"), PAGES)
        assert checked.value == "90 giorni" and checked.reason == "ok"

    def test_an_invented_quote_is_dropped(self) -> None:
        assert check(Field.NOTICE_DAYS, found(60, "giorni", "almeno 60 giorni prima"), PAGES).reason == "quote not in text"

    def test_a_number_that_is_not_in_its_quote_is_dropped(self) -> None:
        checked = check(Field.NOTICE_DAYS, found(30, "giorni", "almeno novanta giorni prima della scadenza"), PAGES)
        assert checked.value is None and checked.reason == "value not in quote"

    def test_a_yearly_renewal_given_as_twelve_months_passes(self) -> None:
        assert check(Field.RENEWAL_MONTHS, found(12, "mesi", "si rinnova tacitamente di anno in anno"), PAGES).value == "12 mesi"

    def test_a_quote_from_the_prompt_example_is_dropped(self) -> None:
        # Seen on a real run: the model copied the invented example instead of reading the contract.
        assert check(Field.NOTICE_DAYS, found(45, "giorni", "almeno 45 giorni prima della scadenza"), PAGES).reason == "quote not in text"

    def test_absent_and_ambiguous_are_abstentions(self) -> None:
        assert check(Field.END_DATE, {"status": "absent"}, PAGES).value is None
        assert check(Field.END_DATE, {"status": "ambiguous"}, PAGES).reason == "ambiguous"


class TestCompare:
    def test_one_year_is_twelve_months_and_months_are_never_turned_into_days_silently(self) -> None:
        assert canonical(Field.RENEWAL_MONTHS, 1, "anni") == canonical(Field.RENEWAL_MONTHS, 12, "mesi") == "12 mesi"
        assert canonical(Field.NOTICE_DAYS, 3, "mesi") == "3 mesi"
        assert same(Field.NOTICE_DAYS, "90 giorni", "3 mesi")  # accepted at 30 days a month, for the rules' days
        assert not same(Field.NOTICE_DAYS, "60 giorni", "3 mesi")

    def test_booleans_and_dates(self) -> None:
        assert canonical(Field.AUTO_RENEW, False, None) == "false"
        assert canonical(Field.END_DATE, "31/12/2026", None) is None  # only ISO dates are values


class TestTheModelCall:
    def test_sends_the_schema_at_temperature_zero_and_reads_the_answer(self) -> None:
        sent = {}

        def fake(body: dict) -> dict:
            sent.update(body)
            answer = {f.value: {"status": "absent", "value": None, "unit": None, "quote": ""} for f in Field}
            answer["AUTO_RENEW"] = found(True, None, "si rinnova tacitamente di anno in anno")
            return {"message": {"content": json.dumps(answer)}}

        answer = ask("qwen3:4b", select_passages(PAGES), send=fake)
        assert sent["options"]["temperature"] == 0 and sent["think"] is False and "format" in sent
        assert answer.fields[Field.AUTO_RENEW]["value"] is True

    def test_a_reply_that_is_not_json_is_all_absent(self) -> None:
        answer = ask("llama3.2:3b", [], send=lambda body: {"message": {"content": "non lo so"}})
        assert all(entry == {"status": "absent"} for entry in answer.fields.values())


class TestDocumentEvaluation:
    LABEL = {"id": "x01", "split": "dev", "fields": {
        "AUTO_RENEW": {"status": "found", "value": True, "unit": None},
        "NOTICE_DAYS": {"status": "found", "value": 90, "unit": "giorni"},
        "RENEWAL_MONTHS": {"status": "found", "value": 1, "unit": "anni"},
        "START_DATE": {"status": "absent"},
        "END_DATE": {"status": "conflicting"},
    }}

    def test_expected_values_and_abstentions(self) -> None:
        want = expected(self.LABEL)
        assert want[Field.RENEWAL_MONTHS] == "12 mesi" and want[Field.END_DATE] is None

    def test_counts_right_missed_invented_and_critical(self) -> None:
        got = {"x01": {Field.AUTO_RENEW: "true", Field.NOTICE_DAYS: None, Field.RENEWAL_MONTHS: "12 mesi",
                       Field.START_DATE: None, Field.END_DATE: "2026-12-31"}}
        result = evaluate_documents([self.LABEL], got)
        total = result.total
        assert (total.true_positive, total.missed, total.right_abstentions, total.critical_errors) == (2, 1, 1, 1)
        assert {m.kind for m in result.mistakes} == {"missed", "invented"}


class TestRulesAndHybrid:
    def test_rules_values_become_canonical_and_the_hybrid_keeps_them_first(self) -> None:
        export = RulesExport(meta={}, predictions={"x01": Prediction("x01", {
            Field.NOTICE_DAYS: Proposal(Field.NOTICE_DAYS, "90"),
            Field.RENEWAL_MONTHS: Proposal(Field.RENEWAL_MONTHS, "12"),
        }, elapsed_ms=0.4)})
        rules, timings = from_rules(export)
        assert rules["x01"][Field.NOTICE_DAYS] == "90 giorni" and rules["x01"][Field.AUTO_RENEW] is None
        model = {Field.NOTICE_DAYS: "30 giorni", Field.AUTO_RENEW: "true"}
        mixed = hybrid(rules["x01"], model)
        assert mixed[Field.NOTICE_DAYS] == "90 giorni" and mixed[Field.AUTO_RENEW] == "true"
        assert timings == {"x01": 0.4}


class TestGuardsAndAgreement:
    def test_a_notice_from_a_price_or_withdrawal_clause_is_not_a_renewal_notice(self) -> None:
        from pipeline.conflicts import wrong_clause

        assert wrong_clause(Field.NOTICE_DAYS, "comunicandole con preavviso di 200 giorni le variazioni dei prezzi")
        assert wrong_clause(Field.NOTICE_DAYS, "recedere in ogni momento con preavviso di 30 giorni")
        assert not wrong_clause(Field.NOTICE_DAYS, "salvo disdetta almeno 90 giorni prima della scadenza")

    def test_different_values_for_the_same_field_are_a_conflict_and_written_numbers_are_whole_words(self) -> None:
        from pipeline.conflicts import conflicting_fields

        several = ["Servizio A: si rinnova per periodi di 12 mesi, salvo disdetta 30 giorni prima. "
                   "Servizio B: si rinnova per periodi di 24 mesi, salvo disdetta 60 giorni prima."]
        assert set(conflicting_fields(several)) == {Field.NOTICE_DAYS, Field.RENEWAL_MONTHS}
        one = ["Si rinnoverà tacitamente per successivi periodi di trentasei mesi ciascuno."]
        assert conflicting_fields(one) == {}

    def test_a_heading_with_disdetta_does_not_turn_the_renewal_length_into_a_second_notice(self) -> None:
        from pipeline.conflicts import conflicting_fields

        # As a PDF's text joins them: the heading runs into the clause (live test, 09/12/2026).
        pages = ["3 - Rinnovo tacito e disdetta Alla scadenza il contratto si rinnova tacitamente per periodi di "
                 "12 mesi, salvo disdetta inviata da una delle parti con un preavviso di almeno 90 giorni."]
        assert conflicting_fields(pages) == {}
        two = ["Salvo disdetta con preavviso di 30 giorni. Per il servizio B, disdetta con preavviso di 60 giorni."]
        assert set(conflicting_fields(two)) == {Field.NOTICE_DAYS}

    def test_a_date_written_in_words_is_in_its_quote_but_only_as_a_whole_date(self) -> None:
        from pipeline.verify import check

        pages = ["Il contratto decorre dal 1 febbraio 2026 e scade il 31 gennaio 2027."]
        quote = "decorre dal 1 febbraio 2026 e scade il 31 gennaio 2027"
        assert check(Field.START_DATE, found("2026-02-01", None, quote), pages).value == "2026-02-01"
        assert check(Field.END_DATE, found("2027-01-31", None, quote), pages).value == "2027-01-31"
        # Parts taken from two dates are not a date the contract states.
        assert check(Field.END_DATE, found("2027-02-01", None, quote), pages).value is None
        assert check(Field.END_DATE, found("2027-01-30", None, quote), pages).value is None

    def test_agreement_keeps_only_what_rules_and_model_both_say(self) -> None:
        from pipeline.system import combine

        rules = {Field.NOTICE_DAYS: "90 giorni", Field.AUTO_RENEW: "true", Field.RENEWAL_MONTHS: None}
        model = {Field.NOTICE_DAYS: "3 mesi", Field.AUTO_RENEW: "false", Field.RENEWAL_MONTHS: "12 mesi"}
        strict = combine(rules, model)
        assert strict[Field.NOTICE_DAYS] == "90 giorni" and strict[Field.AUTO_RENEW] is None
        assert strict[Field.RENEWAL_MONTHS] is None
        assert combine(rules, model, "agreement_or_single")[Field.RENEWAL_MONTHS] == "12 mesi"

    def test_a_short_quote_is_judged_with_the_words_before_it(self) -> None:
        from pipeline.conflicts import wrong_clause

        pages = ["Il Fornitore potrà variare i corrispettivi dandone comunicazione con preavviso di 200 giorni "
                 "prima di ciascuna scadenza contrattuale."]
        assert wrong_clause(Field.NOTICE_DAYS, "preavviso di 200 giorni prima di ciascuna scadenza", pages)
        assert not wrong_clause(Field.NOTICE_DAYS, "preavviso di 200 giorni prima di ciascuna scadenza")
