from tests.ids import uid
import pytest
from unittest.mock import MagicMock

from sqlalchemy.orm import Session

from app.services.anomaly_detection import _severity, compute_anomalies


def _make_db(rows):
    db = MagicMock(spec=Session)
    result = MagicMock()
    result.all.return_value = rows
    db.execute.return_value = result
    return db


def _row(fv_id, contract_id, month, year, amount, name="Client"):
    r = MagicMock()
    r.id = fv_id
    r.contract_id = contract_id
    r.month_value = month
    r.year_value = year
    r.financial_amount = amount
    r.customer_name = name
    return r


class TestSeverity:
    def test_high_below_minus_02(self):
        assert _severity(-0.5) == "HIGH"
        assert _severity(-0.21) == "HIGH"

    def test_medium_between_thresholds(self):
        assert _severity(-0.19) == "MEDIUM"
        assert _severity(-0.06) == "MEDIUM"

    def test_low_above_minus_005(self):
        assert _severity(-0.04) == "LOW"
        assert _severity(0.0) == "LOW"
        assert _severity(0.3) == "LOW"


class TestComputeAnomalies:
    def test_returns_empty_when_below_min_records(self):
        rows = [_row(i, 1, 1, 2025, 1000.0) for i in range(4)]
        assert compute_anomalies(_make_db(rows), org_id=uid(1)) == []

    def test_returns_empty_when_no_records(self):
        assert compute_anomalies(_make_db([]), org_id=uid(1)) == []

    def test_detects_extreme_outlier(self):
        rows = [_row(i, 1, (i % 12) + 1, 2025, 1_000.0, "A") for i in range(10)]
        rows.append(_row(99, 2, 6, 2025, 10_000_000.0, "Outlier"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        assert len(results) > 0
        assert "Outlier" in [r["customerName"] for r in results]

    def test_result_has_all_required_fields(self):
        rows = [_row(i, 1, (i % 12) + 1, 2025, 1_000.0 * (i + 1), "A") for i in range(10)]
        rows.append(_row(99, 2, 3, 2025, 9_999_999.0, "Big"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        if results:
            r = results[0]
            assert all(k in r for k in [
                "financialValueId", "contractId", "customerName",
                "month", "year", "financialAmount", "anomalyScore", "severity",
            ])

    def test_results_sorted_by_score_ascending(self):
        rows = [_row(i, 1, (i % 12) + 1, 2025, 1_000.0, "A") for i in range(10)]
        rows.append(_row(97, 2, 3, 2025, 8_000_000.0, "B"))
        rows.append(_row(98, 3, 4, 2025, 9_000_000.0, "C"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        scores = [r["anomalyScore"] for r in results]
        assert scores == sorted(scores)

    def test_anomaly_score_and_amount_are_float(self):
        rows = [_row(i, 1, (i % 12) + 1, 2025, 500.0 * (i + 1), "A") for i in range(10)]
        rows.append(_row(99, 2, 6, 2025, 5_000_000.0, "Anomaly"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        for r in results:
            assert isinstance(r["anomalyScore"], float)
            assert isinstance(r["financialAmount"], float)

    def test_severity_in_valid_values(self):
        rows = [_row(i, 1, (i % 12) + 1, 2025, 500.0 * (i + 1), "A") for i in range(10)]
        rows.append(_row(99, 2, 6, 2025, 5_000_000.0, "Anomaly"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        for r in results:
            assert r["severity"] in ("LOW", "MEDIUM", "HIGH")

    def test_handles_none_financial_amount(self):
        rows = [_row(i, 1, 1, 2025, None if i == 5 else 1_000.0, "A") for i in range(10)]
        rows.append(_row(99, 2, 6, 2025, 5_000_000.0, "Big"))
        results = compute_anomalies(_make_db(rows), org_id=uid(1))
        assert isinstance(results, list)

    def test_db_execute_called_once(self):
        db = _make_db([])
        compute_anomalies(db, org_id=uid(1))
        db.execute.assert_called_once()

    def test_db_execute_called_with_org_id(self):
        db = _make_db([])
        compute_anomalies(db, org_id=uid(5))
        db.execute.assert_called_once()

    def test_db_execute_called_with_manager_id(self):
        db = _make_db([])
        compute_anomalies(db, org_id=uid(5), manager_id=uid(42))
        db.execute.assert_called_once()

    def test_manager_id_narrows_the_organization(self):
        # A MANAGER call keeps the organization filter and adds its own: the
        # two conditions are ANDed, so the manager can only narrow the scope.
        db = _make_db([])
        compute_anomalies(db, org_id=uid(5), manager_id=uid(42))
        compiled = str(db.execute.call_args[0][0].compile(
            compile_kwargs={"literal_binds": True}
        ))
        assert f"contracts.manager_id = '{uid(42)}'" in compiled
        assert f"financial_values.organization_id = '{uid(5)}'" in compiled

    def test_organization_filter_always_applied(self):
        db = _make_db([])
        compute_anomalies(db, org_id=uid(5))
        compiled = str(db.execute.call_args[0][0].compile(
            compile_kwargs={"literal_binds": True}
        ))
        assert f"financial_values.organization_id = '{uid(5)}'" in compiled
        assert "manager_id" not in compiled

    def test_refuses_without_organization(self):
        # No organization never means "every organization".
        db = _make_db([])
        with pytest.raises(ValueError):
            compute_anomalies(db, org_id=None)
        db.execute.assert_not_called()


# ── Exact limits and model inputs ─────────────────────────────────────────────


import numpy as np

from tests import tenant_db as t


@pytest.mark.parametrize("score, level", [(-0.2001, "HIGH"), (-0.2, "MEDIUM"), (-0.0501, "MEDIUM"), (-0.05, "LOW")])
def test_severity_limits_belong_to_the_milder_level(score, level):
    assert _severity(score) == level


def test_five_records_are_already_enough():
    rows = [_row(uid(i), uid(50), 1, 2024, 100.0) for i in range(4)] + [_row(uid(9), uid(50), 1, 2024, 90000.0)]
    assert compute_anomalies(_make_db(rows), org_id=uid(1)) != []


class _FakeForest:
    """Stands in for IsolationForest: records what the service feeds the model
    and flags the rows given a negative score."""
    def __init__(self):
        self.scores = []
        self.kwargs = None
        self.X = None

    def __call__(self, **kwargs):          # the service's IsolationForest(...)
        self.kwargs = kwargs
        return self

    def fit(self, X):
        self.X = X

    def predict(self, X):
        return np.array([-1 if s < 0 else 1 for s in self.scores])

    def decision_function(self, X):
        return np.array(self.scores)


@pytest.fixture
def forest(monkeypatch):
    fake = _FakeForest()
    monkeypatch.setattr("app.services.anomaly_detection.IsolationForest", fake)
    return fake


def test_model_settings_features_and_output_fields(forest):
    rows = [
        _row(uid(1), uid(50), 3, 2024, 100.0, "Alfa"),
        _row(uid(2), uid(50), 6, 2024, None, "Alfa"),
        _row(uid(3), uid(51), 9, 2024, 250.0, "Beta"),
        _row(uid(4), uid(51), 12, 2024, 100.0, "Beta"),
        _row(uid(5), uid(51), 1, 2025, 100.0, "Beta"),
    ]
    forest.scores = [0.1, -0.3, -0.1, 0.2, 0.3]

    result = compute_anomalies(_make_db(rows), org_id=uid(1))

    assert forest.kwargs == {"contamination": 0.1, "random_state": 42, "n_jobs": -1}
    months = np.array([3, 6, 9, 12, 1], dtype=float)
    expected = np.column_stack([
        [100.0, 0.0, 250.0, 100.0, 100.0],
        np.sin(2 * np.pi * months / 12),
        np.cos(2 * np.pi * months / 12),
    ])
    np.testing.assert_allclose(forest.X, expected)
    assert result == [
        {"financialValueId": uid(2), "contractId": uid(50), "customerName": "Alfa", "month": 6,
         "year": 2024, "financialAmount": 0.0, "anomalyScore": -0.3, "severity": "HIGH"},
        {"financialValueId": uid(3), "contractId": uid(51), "customerName": "Beta", "month": 9,
         "year": 2024, "financialAmount": 250.0, "anomalyScore": -0.1, "severity": "MEDIUM"},
    ]


# ── On a real database: whose records are read ───────────────────────────────

def test_anomalies_read_only_the_organization_and_name_the_counterparty(forest):
    db = t.new_session()
    alfa = t.counterparty(db, 1, "Alfa", t.ORG_A)
    gamma = t.counterparty(db, 3, "Gamma", t.ORG_B)
    a1 = t.contract(db, 1, t.ORG_A, t.MGR_1, alfa)
    a2 = t.contract(db, 2, t.ORG_A, t.MGR_2, alfa)
    b1 = t.contract(db, 3, t.ORG_B, t.MGR_1, gamma)
    for n in range(5):
        t.value(db, n, a1, t.ORG_A, 2024, n + 1, 100.0 + n)
    t.value(db, 5, a2, t.ORG_A, 2024, 6, 105.0)
    for n in range(6, 12):
        t.value(db, n, b1, t.ORG_B, 2024, n - 5, 9999.0)
    db.commit()
    forest.scores = [-0.1] * 6          # flag every row the query returned

    result = compute_anomalies(db, org_id=t.ORG_A)
    assert sorted((r["financialValueId"], r["customerName"], r["financialAmount"]) for r in result) == [
        (uid(300 + n), "Alfa", 100.0 + n) for n in range(6)
    ]

    forest.scores = [-0.1] * 5
    result = compute_anomalies(db, org_id=t.ORG_A, manager_id=t.MGR_1)
    assert sorted(r["financialValueId"] for r in result) == [uid(300 + n) for n in range(5)]
