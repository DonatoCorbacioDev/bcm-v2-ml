from tests.ids import uid
import asyncio
import logging
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from app.main import app, docs_urls, lifespan
from app.config import settings
from app.database import get_db


class MockSession:
    def query(self, *args):
        return self

    def join(self, *args):
        return self

    def filter(self, *args):
        return self

    def group_by(self, *args):
        return self

    def all(self):
        return []


def override_get_db():
    yield MockSession()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_forecast_default():
    response = client.get(f"/forecast?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert data == {"historical": [], "forecast": []}


def test_forecast_custom_months():
    response = client.get(f"/forecast?months=6&org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert "historical" in data
    assert "forecast" in data


def test_forecast_months_too_low():
    response = client.get(f"/forecast?months=0&org_id={uid(1)}")
    assert response.status_code == 422


def test_forecast_months_too_high():
    response = client.get(f"/forecast?months=25&org_id={uid(1)}")
    assert response.status_code == 422


def test_risk_scores_empty():
    response = client.get(f"/risk-scores?org_id={uid(1)}")
    assert response.status_code == 200
    assert response.json() == []


def test_agent_insights_success():
    with patch("app.services.agent._call_ollama", return_value="Generated report"):
        response = client.get(f"/agent/insights?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert data == {
        "riskScores": [],
        "forecast": {"historical": [], "forecast": []},
        "report": "Generated report",
        "error": None,
    }


def test_agent_insights_ollama_unavailable():
    with patch("app.services.agent._call_ollama", side_effect=httpx.ConnectError("refused")):
        response = client.get(f"/agent/insights?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert data["report"] is None
    assert "Servizio AI non disponibile" in data["error"]


def test_agent_insights_months_too_low():
    response = client.get(f"/agent/insights?months=0&org_id={uid(1)}")
    assert response.status_code == 422


def test_agent_insights_months_too_high():
    response = client.get(f"/agent/insights?months=25&org_id={uid(1)}")
    assert response.status_code == 422


def test_risk_scores_accepts_org_id():
    response = client.get(f"/risk-scores?org_id={uid(1)}")
    assert response.status_code == 200
    assert response.json() == []


def test_forecast_accepts_org_id():
    response = client.get(f"/forecast?org_id={uid(1)}")
    assert response.status_code == 200


def test_forecast_accepts_manager_id():
    response = client.get(f"/forecast?org_id={uid(1)}&manager_id={uid(42)}")
    assert response.status_code == 200


def test_risk_scores_accepts_manager_id():
    response = client.get(f"/risk-scores?org_id={uid(1)}&manager_id={uid(42)}")
    assert response.status_code == 200
    assert response.json() == []


def test_protected_endpoint_rejects_request_without_key_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    response = client.get(f"/risk-scores?org_id={uid(1)}")
    assert response.status_code == 401


def test_protected_endpoint_accepts_request_with_correct_key(monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    response = client.get(f"/risk-scores?org_id={uid(1)}", headers={"X-Internal-Api-Key": "secret"})
    assert response.status_code == 200


def test_scoped_endpoint_rejects_request_without_organization():
    # No organization never means "every organization": refused before any query.
    for path in ("/forecast", "/risk-scores", "/anomalies", "/agent/insights"):
        response = client.get(path)
        assert response.status_code == 401, path
        assert response.json()["detail"] == "Missing organization in internal claims"
    response = client.post("/agent/ask", json={"question": "ok"})
    assert response.status_code == 401


def test_scoped_endpoint_rejects_an_organization_that_is_not_a_uuid():
    response = client.get("/risk-scores?org_id=1")
    assert response.status_code == 422


def test_health_does_not_require_key(monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    response = client.get("/health")
    assert response.status_code == 200


async def _run_lifespan():
    async with lifespan(app):
        pass


def test_lifespan_raises_when_production_without_internal_api_key(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "")
    coro = _run_lifespan()
    with pytest.raises(RuntimeError, match="INTERNAL_API_KEY is unset"):
        asyncio.run(coro)


def test_lifespan_raises_when_production_without_claims_public_key(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(settings, "INTERNAL_CLAIMS_PUBLIC_KEY", "")
    lifespan = _run_lifespan()
    with pytest.raises(RuntimeError, match="INTERNAL_CLAIMS_PUBLIC_KEY is unset"):
        asyncio.run(lifespan)


def test_lifespan_no_warning_when_internal_api_key_set(monkeypatch, caplog):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(settings, "INTERNAL_CLAIMS_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(settings, "DB_SSL_CA", "/run/secrets/MYSQL_CA_CERT")
    with caplog.at_level(logging.WARNING):
        asyncio.run(_run_lifespan())
    assert not any("INTERNAL_API_KEY is unset" in r.message for r in caplog.records)


def test_lifespan_raises_when_production_without_database_ca(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "secret")
    monkeypatch.setattr(settings, "INTERNAL_CLAIMS_PUBLIC_KEY", "public-key")
    monkeypatch.setattr(settings, "DB_SSL_CA", "")
    lifespan = _run_lifespan()
    with pytest.raises(RuntimeError, match="DB_SSL_CA is unset"):
        asyncio.run(lifespan)


def test_anomalies_empty():
    with patch("app.services.anomaly_detection.compute_anomalies", return_value=[]):
        response = client.get(f"/anomalies?org_id={uid(1)}")
    assert response.status_code == 200
    assert response.json() == []


def test_anomalies_returns_flagged_records():
    fake = [{
        "financialValueId": 1, "contractId": 2, "customerName": "Acme",
        "month": 6, "year": 2025, "financialAmount": 999_999.0,
        "anomalyScore": -0.5, "severity": "HIGH",
    }]
    with patch("app.services.anomaly_detection.compute_anomalies", return_value=fake):
        response = client.get(f"/anomalies?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["severity"] == "HIGH"


def test_anomalies_accepts_org_id():
    with patch("app.services.anomaly_detection.compute_anomalies", return_value=[]):
        response = client.get(f"/anomalies?org_id={uid(3)}")
    assert response.status_code == 200


def test_anomalies_accepts_manager_id():
    with patch("app.services.anomaly_detection.compute_anomalies", return_value=[]) as mock_compute:
        response = client.get(f"/anomalies?org_id={uid(3)}&manager_id={uid(42)}")
    assert response.status_code == 200
    assert mock_compute.call_args.args[1:] == (uid(3), uid(42))


def test_lifespan_no_warning_in_development(monkeypatch, caplog):
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "")
    with caplog.at_level(logging.WARNING):
        asyncio.run(_run_lifespan())
    assert not any("INTERNAL_API_KEY is unset" in r.message for r in caplog.records)


def test_risk_scores_merges_ml_scores_when_present():
    fake_results = [{"contractId": 1, "customerName": "Acme", "riskScore": 0.5, "level": "MEDIUM", "anomalies": []}]
    fake_ml = {1: {"mlScore": 0.9, "mlLevel": "HIGH"}}
    with patch("app.routers.risk_scores.risk_scoring.compute_risk_scores", return_value=fake_results), \
         patch("app.routers.risk_scores.ml_risk_scoring.compute_ml_risk_scores", return_value=fake_ml):
        response = client.get(f"/risk-scores?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert data[0]["mlScore"] == 0.9
    assert data[0]["mlLevel"] == "HIGH"


def test_clause_risk_analysis_success():
    fake_result = {"clauses": [{"category": "auto-renewal", "excerpt": "...", "riskLevel": "HIGH", "reasoning": "..."}], "error": None}
    with patch("app.routers.clause_risk.clause_risk.analyze_clauses", return_value=fake_result):
        response = client.post("/clause-risk-analysis", json={"text": "Some contract text"})
    assert response.status_code == 200
    assert response.json() == fake_result


def test_clause_risk_analysis_requires_text_field():
    response = client.post("/clause-risk-analysis", json={})
    assert response.status_code == 422


def test_agent_ask_success():
    with patch("app.services.agent._call_ollama_chat",
               return_value={"role": "assistant", "content": "Answer text"}):
        response = client.post(f"/agent/ask?org_id={uid(1)}", json={"question": "Any contracts expiring soon?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Answer text", "error": None, "proposedAction": None}


def test_agent_ask_requires_question_field():
    response = client.post(f"/agent/ask?org_id={uid(1)}", json={})
    assert response.status_code == 422


def test_agent_ask_ollama_unavailable():
    with patch("app.services.agent._call_ollama_chat", side_effect=httpx.ConnectError("refused")):
        response = client.post(f"/agent/ask?org_id={uid(1)}", json={"question": "Any question"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] is None
    assert "Servizio AI non disponibile" in data["error"]


def test_agent_ask_accepts_org_id():
    with patch("app.services.agent._call_ollama_chat",
               return_value={"role": "assistant", "content": "ok"}) as mock_chat, \
         patch("app.services.agent.risk_scoring.compute_risk_scores", return_value=[]):
        response = client.post(f"/agent/ask?org_id={uid(3)}", json={"question": "ok"})
    assert response.status_code == 200
    mock_chat.assert_called_once()


def test_agent_ask_accepts_manager_id():
    tool_request = {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {"name": "get_risk_scores", "arguments": {}}}],
    }
    final_answer = {"role": "assistant", "content": "ok"}
    with patch("app.services.agent._call_ollama_chat", side_effect=[tool_request, final_answer]), \
         patch("app.services.agent.risk_scoring.compute_risk_scores", return_value=[]) as mock_risk:
        response = client.post(f"/agent/ask?org_id={uid(3)}&manager_id={uid(42)}", json={"question": "ok"})
    assert response.status_code == 200
    assert mock_risk.call_args.args[1:] == (uid(3), uid(42))


def test_risk_scores_skips_ml_merge_when_no_matching_contract():
    fake_results = [{"contractId": 99, "customerName": "Test", "riskScore": 0.3, "level": "LOW", "anomalies": []}]
    fake_ml = {1: {"mlScore": 0.9, "mlLevel": "HIGH"}}
    with patch("app.routers.risk_scores.risk_scoring.compute_risk_scores", return_value=fake_results), \
         patch("app.routers.risk_scores.ml_risk_scoring.compute_ml_risk_scores", return_value=fake_ml):
        response = client.get(f"/risk-scores?org_id={uid(1)}")
    assert response.status_code == 200
    data = response.json()
    assert "mlScore" not in data[0]


def test_docs_available_outside_production():
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_docs_disabled_in_production():
    from fastapi import FastAPI

    production = TestClient(FastAPI(**docs_urls("production")))

    for path in ("/docs", "/redoc", "/openapi.json"):
        assert production.get(path).status_code == 404
