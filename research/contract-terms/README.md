# Contract terms: research

Can a local language model read **renewal and notice terms** from Italian contracts better than BCM's rules, without the mistakes that cost money? This folder answers that with measurements before any of it reaches the product.

**Status:** the code here is research only and is not deployed. Its result is: the decision rule measured here (rules and model must agree, the model must quote the contract) runs in BCM since 01/12/2026, rewritten in the backend ([ADR 0010](https://github.com/DonatoCorbacioDev/bcm-v2-backend/blob/main/docs/adr/0010-ai-terms-reading-rules-and-model-agree.md)).

## Layout

```
pipeline/      reusable code, tested (tests/)
  fields.py      the fields, and which ones are critical (they move a deadline)
  dataset.py     the corpus, with development and blind splits kept apart
  predictions.py what an extractor proposed, one shape for rules and models
  metrics.py     precision and recall per field, abstentions, critical errors, timings
  runs.py        every measured run kept in results/, with its configuration
notebooks/     the experiments, one question each
data/          inputs (rules export; later, anonymized PDFs and their labels)
results/       one JSON per measured run
```

## Method

- **Corpus:** hand-written Italian contract wording, invented, with the values each text states (`bcm-v2-backend/src/test/resources/contract-terms/corpus.json`, the single source; read in place, never copied).
- **Splits:** `dev` and `dev2` are for development: rules, prompts and checks may be tuned on them. `holdout` and `holdout3` are **blind**: measured, never tuned on, never added to development numbers. `holdout3` has already been looked at (30/11/2026), so a truly blind measure needs a new set (the anonymized PDFs).
- **Metrics,** counted the same way as the backend's `ContractTermsExtractorEvaluationTest` (a test cross-checks it): precision and recall per field and overall; abstentions (right ones, and missed values); **critical errors**: a wrong or invented value on a field that moves a deadline (renewal, notice, renewal length, end date); latency per case.
- **Every run is saved** in `results/` with the SHA-256 of the corpus and of the extractor, so a number is always tied to what produced it.

## Rules baseline

The backend writes what its rules propose, on demand only (a normal build skips it):

```
cd bcm-v2-backend
mvn test -Dtest=ContractTermsPredictionsExport -Dcontract.terms.export=<path>/research/contract-terms/data/rules_predictions.json
```

## Models on real contracts (step 2)

19 public general terms, anonymized, labelled by hand (`data/labels`), split once
before any model was tried: 11 development contracts, 8 blind tests.

The system measured, frozen before the blind tests were run (`pipeline/system.py`):

1. the backend rules and a local model (`qwen3:4b` through Ollama, temperature 0)
   each read the contract; the model gets only the passages about duration,
   renewal and notice (`pipeline/passages.py`);
2. a model answer must quote the contract word for word, and its number must be
   in the quote (`pipeline/verify.py`);
3. a notice taken from a clause about prices, changes or early withdrawal is
   dropped, and a field the contract states with different values is left
   empty (`pipeline/conflicts.py`);
4. **agreement**: a value is proposed only where the rules and the model give
   the same one. Everything else is left for the user to fill in.

`llama3.2:3b` was tried and dropped on the development split (it found 3 values out of 22).

**Decision rule, fixed before the blind run** (critical errors are wrong values
on auto-renewal, notice, renewal period or end date):

| Agreement system on the 8 blind contracts | In BCM |
|---|---|
| 0-1 critical errors and precision >= 0.9 | a suggestion: value and highlighted clause, confirmed by the user |
| 2-3 critical errors | only "clauses to check": the renewal clause highlighted in the PDF, no values |
| worse | not in BCM; the research stays documented |

## BCM's own implementation (step T3)

The system now runs inside BCM (bcm-v2-backend: ContractTermsGuards, ContractTermsAnalysisService,
OllamaContractTermsModel, Spring AI). `ContractTermsPredictionsExport#exportAgreement` runs BCM's
Java code, with the real qwen3:4b, on these documents; BCM stores a document's text without pages,
so the pages are joined.

Three runs on the 29 documents (all splits now seen), after two fixes found here: a notice list per
service that runs into the next sentence (c08) proposes nothing, and neither does an unfilled
template, with boxes to tick or blanks for days and months (c22):

| Split | Precision | Recall | Critical errors |
|---|---|---|---|
| dev (11) | 0.94-1.00 (1.00 with the template guard) | 0.71-0.81 | 0 with the template guard |
| blind (8) | 1.00 | 0.74-0.84 | 0 |
| blind2 (10) | 1.00 | 0.17-0.33 | 0 |

**The model is not deterministic** on this GPU, even at temperature 0 with a fixed seed: its
checked answers differed on 16 of 29 documents across three runs, the agreed terms on 8. The
differences are found / not found, not different values, so the agreement keeps them safe;
single-run numbers above and in the notebooks are best read as ranges. The fixes were written
looking at seen documents: a third blind set is needed before claiming the error rate again.

**Two guard fixes from the live test (09/12/2026).** A test contract written for the live app
showed its notice and its dates found by both rules and model, then dropped by two guards: a
heading "Rinnovo tacito e disdetta" ran into "si rinnova per periodi di 12 mesi", so the
conflict guard read the renewal's 12 months as a second notice; and the date guard wanted the
month in digits, so "1 febbraio 2026" never passed. Now a number the renewal rule reads as the
renewal's length is not counted as a notice, and a date passes when the whole date is written
out in the quote (day, month name, year, in that order). Measured on the same model answers for
all 29 labelled documents, before and after: rules, model and agreement give identical counts
on dev, blind and blind2 (no new term, no new error), and
on the test contract all five terms are kept. The backend's `ContractTermsGuards` has the same
two fixes.

## Privacy

Real contracts will be needed to measure what matters. They are handled as a client's would be:

- **Originals never enter Git.** They stay in `data/private/` or `data/pdf/raw/` (ignored by `.gitignore`), on the owner's machine.
- **Full texts never enter Git either, even anonymized:** they are third parties' documents and the repository is public. `scripts/build_dataset.py` fetches, extracts and anonymizes them into `data/private/`.
- **Only labels are committed** (`data/labels/<id>.json`): per field the value, its unit, a short anonymized quote and its page. Companies, people (owners, signatories, staff), VAT numbers, tax codes, IBANs, addresses, emails, phones and web sites become consistent placeholders (`[FORNITORE]`, `[PERSONA_1]`, `[IBAN_1]`, ...); dates, durations and notice periods stay as written. No source URL or company name is committed: they live in the private manifest.
- **The privacy test** (`tests/test_ct_labels_and_privacy.py`) fails if any committed data file still holds something shaped like an identifier; on the owner's machine it also looks for every real name in `data/private/names.json`. A person reads the labels once more before a commit.
- Models run **locally** (Ollama): no contract text is sent to an external model provider.

## Running

```
cd bcm-v2-ml
.venv/Scripts/python -m pytest research/contract-terms/tests
.venv/Scripts/jupyter lab research/contract-terms/notebooks
```
