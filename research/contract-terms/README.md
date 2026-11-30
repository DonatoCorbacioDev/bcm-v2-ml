# Contract terms: research

Can a local language model read **renewal and notice terms** from Italian contracts better than BCM's rules, without the mistakes that cost money? This folder answers that with measurements before any of it reaches the product.

**Status:** research only. Nothing here is used by the BCM application, and nothing is deployed.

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
