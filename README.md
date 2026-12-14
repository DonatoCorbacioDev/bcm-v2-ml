# bcm-v2-ml

FastAPI ML service for the BCM (Business Contracts Manager) platform. It connects
read-only to the shared MySQL database and exposes statistical/AI endpoints used
by the Spring Boot backend.

> **Status: switched off, being redone.** The risk score is trained on labels
> derived from the same rule-based formula it is meant to improve on, and the
> data behind it is synthetic: not reliable enough to alert a real customer.
> So the backend's daily high-risk notifications are off by default
> (`ml.risk-notifications.enabled`) and the dashboard widgets that used this
> service are hidden.
>
> **The AI that is live in BCM came out of this repository's research.**
> [`research/contract-terms`](./research/contract-terms/README.md) measured,
> on blind test sets, whether a small local model can read renewal and notice
> terms from Italian contracts without the mistakes that move a deadline. The
> decision rule it chose (rules and model must agree, the model must quote the
> contract) now runs in the backend with Ollama on BCM's own server: see
> [ADR 0010](https://github.com/DonatoCorbacioDev/bcm-v2-backend/blob/main/docs/adr/0010-ai-terms-reading-rules-and-model-agree.md).
> The FastAPI service below is not involved.

For methodology, performance metrics, training data, and limitations of every
model this service uses, see [MODEL_CARD.md](./MODEL_CARD.md).

## From research to production

```mermaid
flowchart LR
    src["Public Italian contracts<br/>fetched, text extracted"] --> anon["Anonymized<br/>kept off Git"]
    anon --> labels["Labelled by hand<br/>29 contracts: 11 dev, 8 + 10 blind"]
    labels --> dev["Dev set<br/>rules, models, guards tuned"]
    dev --> blind{"Blind sets<br/>0 critical errors?"}
    blind -->|no| dev
    blind -->|yes| adr["Decision written down<br/>ADR 0010"]
    adr --> java["Same rule in the backend<br/>ContractTermsGuards, Java"]
    java --> live["Live in BCM<br/>user confirms every value"]
    live -->|a live case the guards miss| dev
```

The Python pipeline in `research/contract-terms/pipeline` and the backend's Java guards are kept equal on purpose: a change is made in both, measured here on the labelled contracts with the same model answers, and only then shipped. The last loop of this kind was the live test of December 2026: two guards fixed, identical counts before and after. Once a blind set has been used to choose or fix something it is no longer blind: after these changes a new, never-used set is needed before claiming an error rate.

## Architecture

BCM is composed of 4 repositories:

| Repo             | Stack                          | Port |
|------------------|---------------------------------|------|
| [bcm-v2-backend](https://github.com/DonatoCorbacioDev/bcm-v2-backend)   | Spring Boot, MySQL, JWT          | 8090 |
| [bcm-v2-frontend](https://github.com/DonatoCorbacioDev/bcm-v2-frontend)  | Next.js, TypeScript, TanStack Query | 3000 |
| **bcm-v2-ml**    | FastAPI, SQLAlchemy, pandas/numpy | 8000 |
| [bcm-v2-docker](https://github.com/DonatoCorbacioDev/bcm-v2-docker)    | docker-compose for all services  | -    |

This service is **read-only** on the `contracts` and `financial_values` tables.
It never writes to the database.

- The frontend never calls this service directly. It calls the Spring Boot
  backend (`/forecast`, `/risk-scores`, `/anomalies` on `MlProxyController`),
  which proxies to this service — so every request is authenticated and
  tenant-scoped (`org_id` is derived from the JWT, not user input), and
  responses are cached (`MlCacheService`/`MlCacheRefresher`) instead of
  hitting FastAPI on every page load.
- The backend also calls `GET /risk-scores` daily (`RiskScoreRefresher`) to
  generate high-risk notifications, and `GET /forecast`/`GET /anomalies`
  nightly (`MlCacheRefresher`) to warm the cache.
- `GET /agent/insights` is proxied the same way, on `MlProxyController`
  (cached, tenant-scoped), and rendered in the dashboard's
  `AgentInsightsWidget` — including a free-text "ask the agent" follow-up
  (`POST /agent/ask`) and a one-click action to turn a suggested follow-up
  into a contract reminder.

## Endpoints

### `GET /health`
Liveness check used by the Docker healthcheck.

```json
{ "status": "ok" }
```

### `GET /forecast?months=3`
Aggregates `financial_values` by month/year and fits [Prophet](https://facebook.github.io/prophet/)
(trend + yearly seasonality) to return a forecast with a 95% confidence
interval. `months` must be between 1 and 24 (default 3). Falls back to a flat
forecast when there isn't enough history for Prophet to fit. See
[MODEL_CARD.md](./MODEL_CARD.md#1-financial-forecasting-get-forecast) for
details, including the `reliable` flag.

```json
{
  "historical": [{ "month": "2024-01", "amount": 12000.0 }],
  "forecast": [{ "month": "2024-02", "amount": 12500.0, "lower": 11800.0, "upper": 13200.0 }],
  "reliable": true
}
```

### `GET /risk-scores`
Rule-based risk score per contract (expiry + financial z-score per
organization), optionally supplemented with an ML-predicted score
(`mlScore`/`mlLevel`) from a trained classifier when `model/risk_model.joblib`
is present. See [MODEL_CARD.md](./MODEL_CARD.md#2-contract-risk-scoring-get-risk-scores)
for the full methodology, features, and measured performance.

The model is loaded only if its SHA-256 is the one in `model/risk_model.sha256`,
which is in Git (the model itself is not): `joblib.load` runs whatever code a
file carries, so a model swapped, corrupted or simply not the approved one is
refused, with an ERROR in the log, and scores come from the rules alone (OWASP
ASVS 1.5, safe deserialization). `scripts/train_risk_model.py` writes the new
hash next to the model: commit it, and deploy that same model file. The weekly
check on the production VM (bcm-v2-docker, `ops/maintenance/check-config.sh`)
fails while they differ.

- `expiry_score`: expired = 1.0, < 30 days = 0.8, < 90 days = 0.5, < 180 days =
  0.3, otherwise = 0.1 (no end date = 0.3)
- `risk_score = 0.6 * expiry_score + 0.4 * min(|z| / 3, 1.0)`
- `level`: `HIGH` (>= 0.65), `MEDIUM` (>= 0.35), `LOW` (otherwise)
- `anomalies`: `EXPIRED`, `EXPIRING_SOON`, `NO_END_DATE`, `UNUSUAL_VALUE` (`|z| > 2`)

```json
[
  { "contractId": 1, "customerName": "Acme", "riskScore": 0.82, "level": "HIGH", "anomalies": ["EXPIRED"], "mlScore": 0.91, "mlLevel": "HIGH" }
]
```

### `GET /anomalies`
Flags financial records that are statistically unusual for their
organization using an Isolation Forest (amount + cyclical month encoding).
Returns an empty list when the organization has fewer than 5 financial
records. See [MODEL_CARD.md](./MODEL_CARD.md#3-anomaly-detection-get-anomalies)
for details.

```json
[
  { "financialValueId": 42, "contractId": 1, "customerName": "Acme", "month": 6, "year": 2024, "financialAmount": 98000.0, "anomalyScore": -0.31, "severity": "HIGH" }
]
```

### `GET /agent/insights?months=3`
Combines `/risk-scores` and `/forecast` and asks a local [Ollama](https://ollama.com)
model to write a natural-language report (highest-risk contracts, financial
trend, recommended actions). The risk scoring and forecasting logic remain
fully rule-based/statistical — the model only interprets and summarizes the
results, it does not replace them. No data leaves the server.

If Ollama is unreachable, the endpoint still returns `200` with the raw
`riskScores`/`forecast` data, `report: null` and an `error` message.

See [docs/demo/agent_insights_example.md](./docs/demo/agent_insights_example.md)
for a real, unedited captured run against the synthetic dataset — including
the exact risk-score math for the highlighted contract and an honest take
on report quality.

```json
{
  "riskScores": [ ... ],
  "forecast": { "historical": [ ... ], "forecast": [ ... ] },
  "report": "1) Contratti a rischio piu alto...\n2) Trend finanziario...\n3) Azioni consigliate...",
  "error": null
}
```

## Running locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for tests

cp .env.example .env           # adjust DB_URL etc.

uvicorn app.main:app --reload
```

The service listens on `http://localhost:8000`.

### Ollama setup (for `/agent/insights`)

```bash
ollama pull llama3.2
ollama serve
```

## Running with Docker

Built and orchestrated from `bcm-v2-docker` via `docker-compose.yml`
(service `ml`, port 8000).

If Ollama runs on the host machine while this service runs in a container, set
`OLLAMA_URL=http://host.docker.internal:11434` for the `ml` service so it can
reach the host's Ollama instance.

## Environment variables

| Variable          | Default                      | Description |
|-------------------|-------------------------------|-------------|
| `DB_URL`          | *(required)*                  | SQLAlchemy connection string, e.g. `mysql+pymysql://user:pass@host:3306/bcm` |
| `CORS_ORIGINS`    | `http://localhost:3000`       | Comma-separated list of allowed browser origins |
| `OLLAMA_URL`      | `http://localhost:11434`      | Base URL of the local Ollama server |
| `OLLAMA_MODEL`    | `llama3.2`                    | Ollama model used for `/agent/insights` |
| `OLLAMA_TIMEOUT`  | `120.0`                        | Timeout (seconds) for the Ollama request (covers cold-start model loading) |
| `REPORT_LANGUAGE` | `italian`                     | Language of the generated report |

## Synthetic data

`scripts/seed_synthetic_data.py` is a standalone offline tool (not part of the
app or test suite) that seeds `contracts` and `financial_values` with a
realistic synthetic dataset, so `/forecast` and `/risk-scores` have enough
data to produce meaningful results in local/dev environments. It requires a
DB user with write access (this service's own `DB_URL` is read-only by
convention) and reuses existing `organizations`/`business_areas`/
`financial_types`. Synthetic rows are tagged with a `SYN-<org>-<seq>` contract
number so the script can be re-run safely (`--reset` clears previous synthetic
data first).

```bash
pip install -r requirements.txt -r scripts/requirements.txt
python scripts/seed_synthetic_data.py --db-url mysql+pymysql://<user>:<password>@localhost:3307/bcm --reset
```

See the script's module docstring for the full option list (`--contracts-per-org`,
`--min-months`/`--max-months`, `--outlier-ratio`, `--seed`) and for running it
from inside the `ml` container when no local Python is available.

## Testing

```bash
export DB_URL=sqlite:///./test.db CORS_ORIGINS=http://localhost:3000   # as in CI
pytest --cov=app --cov-report=term-missing
```

Line coverage is 100%. HTTP calls to Ollama are mocked in tests — no running
Ollama instance is required for the test suite or CI.

**Tenant isolation is tested on a real database.** [`tests/tenant_db.py`](./tests/tenant_db.py)
builds an in-memory SQLite database with two organizations, where one manager also has a
contract in the other one. Forecast, risk scores and anomalies are run against it: an
organization never reads the other's rows, and a manager only reads their own contracts
inside their organization.

**Mutation testing** (mutmut, configured in [`pyproject.toml`](./pyproject.toml), run by
hand, needs the same environment variables as the tests):

```bash
mutmut run          # then: mutmut results, mutmut show <name>
```

It covers the access checks (`security.py`, `services/scope.py`) and the numbers the service
returns (risk scoring and features, forecast, anomalies): 739/739 mutants killed. The first
run found that turning the organization filter into its opposite broke no test, because
those tests used a mocked session; the real-database tests above close that gap.

## License

This project is published as a personal portfolio project - see [LICENSE](./LICENSE) for full details.

**This project itself is NOT open source.** It is licensed under a **Custom Non-Commercial License**: available for review and educational purposes, but commercial use, redistribution, or SaaS offerings are prohibited without written permission.

For commercial licensing inquiries: donatocorbacio92@gmail.com
