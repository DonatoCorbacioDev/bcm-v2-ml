"""The anonymizer: what goes, what stays, and the check that nothing identifying is left.

Every name, number and address below is invented, in the right shape only.
"""

from pipeline.anonymize import Anonymizer, pii_findings

CLAUSE = (
    "Il presente contratto tra Nuvolari Servizi Digitali S.r.l. (P.IVA IT01234567897), con sede in "
    "Via dei Mille 18, 10123 Torino (TO), e il Cliente ha durata di 12 mesi e si rinnova tacitamente "
    "per ulteriori 12 mesi, salvo disdetta via PEC a nuvolari@pec-esempio.it almeno 90 giorni prima della "
    "scadenza. Referente: Dott. Mario Bianchi, tel. 011 1234567. Pagamenti su IBAN IT60X0542811101000000123456."
)


def anonymize(text: str, names: dict[str, str] | None = None):
    return Anonymizer(names).anonymize(text)


class TestWhatGoes:
    def test_removes_company_vat_address_email_phone_person_and_iban(self) -> None:
        result = anonymize(CLAUSE, {"Nuvolari Servizi Digitali S.r.l.": "FORNITORE", "Nuvolari": "FORNITORE"})
        for original in ["Nuvolari", "IT01234567897", "Via dei Mille", "10123", "Torino", "nuvolari@pec-esempio.it",
                         "Mario Bianchi", "011 1234567", "IT60X0542811101000000123456"]:
            assert original not in result.text, original
        assert "[FORNITORE]" in result.text and "[PERSONA_1]" in result.text and "[IBAN_1]" in result.text

    def test_a_company_with_a_legal_form_goes_even_if_not_listed(self) -> None:
        result = anonymize("Il servizio è erogato da Gamma Impianti Tecnici S.p.A. ai propri clienti.")
        assert "Gamma" not in result.text and "[AZIENDA_1]" in result.text

    def test_owners_and_staff_given_by_name_go_everywhere_in_the_document(self) -> None:
        anonymizer = Anonymizer({"Lucia Ferrante": "PERSONA", "Ferrante": "PERSONA"})
        first = anonymizer.anonymize("Il titolare Lucia Ferrante firma il contratto.")
        second = anonymizer.anonymize("Per conto della ditta, Ferrante approva le clausole.")
        assert "Ferrante" not in first.text + second.text

    def test_the_same_value_always_gets_the_same_placeholder(self) -> None:
        anonymizer = Anonymizer()
        a = anonymizer.anonymize("Scrivere a info@esempio-srl.it oppure a supporto@esempio-srl.it.")
        b = anonymizer.anonymize("Di nuovo: info@esempio-srl.it.")
        assert "[EMAIL_1]" in a.text and "[EMAIL_2]" in a.text and "[EMAIL_1]" in b.text


class TestWhatStays:
    def test_keeps_durations_notice_dates_and_amounts(self) -> None:
        text = ("Durata 36 mesi dal 01/01/2026, rinnovo tacito per 12 mesi, disdetta entro 90 giorni o tre mesi "
                "prima della scadenza; canone mensile di 1.250,00 euro; penale pari a 6 canoni.")
        assert anonymize(text).text == text

    def test_never_takes_a_number_of_days_or_an_article_for_a_phone(self) -> None:
        text = "Art. 12.3 - preavviso di 120 giorni; fattura n. 2026/1188 del 15.03.2026."
        assert anonymize(text).text == text

    def test_never_takes_a_date_for_a_phone_whatever_its_separator(self) -> None:
        # Found on a real contract: "in data 01.12.1992" had become a phone placeholder.
        text = "Aumento di Euro 1.000,00 in data 01.12.1992; scadenza 03/04/2027; proroga al 30-06-2027."
        assert anonymize(text).text == text
        assert anonymize("Assistenza: tel. 02.1234.5678.").text == "Assistenza: tel. [TELEFONO_1]."


class TestTheReportAndTheCheck:
    def test_reports_what_was_replaced_without_the_originals(self) -> None:
        result = anonymize(CLAUSE, {"Nuvolari Servizi Digitali S.r.l.": "FORNITORE"})
        assert result.replaced["FORNITORE"] == 1 and result.replaced["IBAN"] == 1
        assert all("Nuvolari" not in kind for kind in result.replaced)

    def test_the_check_finds_nothing_in_an_anonymized_text(self) -> None:
        names = ["Nuvolari Servizi Digitali S.r.l.", "Nuvolari", "Mario Bianchi"]
        result = anonymize(CLAUSE, {names[0]: "FORNITORE", names[1]: "FORNITORE"})
        assert pii_findings(result.text, names) == []

    def test_the_check_catches_what_slipped_through(self) -> None:
        leftover = "Contattare Beta Forniture S.r.l. a beta@esempio.it, P.IVA 01234567897, per Nuvolari."
        kinds = {kind for kind, _ in pii_findings(leftover, ["Nuvolari"])}
        assert {"AZIENDA", "EMAIL", "PIVA", "NOME"} <= kinds
