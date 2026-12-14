"""Unit tests for app/services/ml_risk_scoring.py"""

from tests.ids import uid
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.services import ml_risk_scoring
from app.services.ml_risk_scoring import (
    LEVEL_MAP,
    STATUS_CODE,
    _build_feature_matrix,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_contract(cid, status="ACTIVE", end_date=None, org_id=uid(1)):
    c = MagicMock()
    c.id = cid
    c.status = status
    c.end_date = end_date
    c.organization_id = org_id
    return c


def _reset_model_cache():
    ml_risk_scoring._model = None
    ml_risk_scoring._model_loaded = False


# ---------------------------------------------------------------------------
# _build_feature_matrix
# ---------------------------------------------------------------------------

class TestBuildFeatureMatrix:
    def test_empty_contracts_returns_empty_array(self):
        X = _build_feature_matrix([], {}, {}, {}, {})
        assert X.shape == (0, 7)

    def test_active_contract_with_end_date(self):
        future = date.today() + timedelta(days=60)
        c = _make_contract(1, end_date=future)
        X = _build_feature_matrix([c], {1: 10000.0}, {1: 500.0}, {1: 12}, {1: (10000.0, 1000.0)})
        row = X[0]
        assert row[0] == pytest.approx(60.0, abs=1)   # days_until_expiry
        assert row[1] == 0.0                            # ACTIVE
        assert row[2] == 1.0                            # has_end_date
        assert row[3] == pytest.approx(10000.0)         # total
        assert row[4] == pytest.approx(12.0)            # count
        assert row[5] == pytest.approx(500.0)           # std

    def test_contract_without_end_date_uses_365(self):
        c = _make_contract(1, end_date=None)
        X = _build_feature_matrix([c], {}, {}, {}, {})
        assert X[0, 0] == pytest.approx(365.0)
        assert X[0, 2] == 0.0  # has_end_date = 0

    def test_expired_contract_has_negative_days(self):
        past = date.today() - timedelta(days=10)
        c = _make_contract(1, status="EXPIRED", end_date=past)
        X = _build_feature_matrix([c], {}, {}, {}, {})
        assert X[0, 0] < 0
        assert X[0, 1] == float(STATUS_CODE["EXPIRED"])

    def test_z_score_computed_from_org_stats(self):
        c = _make_contract(1, org_id=uid(5))
        org_stats = {uid(5): (5000.0, 1000.0)}
        X = _build_feature_matrix([c], {1: 7000.0}, {}, {}, org_stats)
        assert X[0, 6] == pytest.approx(2.0)  # (7000 - 5000) / 1000

    def test_z_score_zero_when_no_org_stats(self):
        c = _make_contract(1, org_id=uid(99))
        X = _build_feature_matrix([c], {1: 5000.0}, {}, {}, {})
        assert X[0, 6] == pytest.approx(0.0)

    def test_unknown_status_maps_to_zero(self):
        c = _make_contract(1, status="UNKNOWN")
        X = _build_feature_matrix([c], {}, {}, {}, {})
        assert X[0, 1] == 0.0

    def test_multiple_contracts_correct_row_count(self):
        contracts = [_make_contract(i) for i in range(5)]
        X = _build_feature_matrix(contracts, {}, {}, {}, {})
        assert X.shape == (5, 7)


# ---------------------------------------------------------------------------
# _load_model
# ---------------------------------------------------------------------------

class TestLoadModel:
    def setup_method(self):
        _reset_model_cache()

    def teardown_method(self):
        _reset_model_cache()

    def test_returns_none_when_model_file_missing(self, tmp_path):
        with patch("app.services.ml_risk_scoring.MODEL_PATH", tmp_path / "missing.joblib"):
            result = ml_risk_scoring._load_model()
        assert result is None

    @staticmethod
    def _approved_model(tmp_path):
        """A model file with its expected hash next to it, as in model/."""
        import joblib
        model_file = tmp_path / "risk_model.joblib"
        joblib.dump({"dummy": True}, model_file)
        (tmp_path / "risk_model.sha256").write_text(
            f"{ml_risk_scoring.file_digest(model_file)}  risk_model.joblib\n", encoding="ascii")
        return model_file

    def test_loads_model_when_its_hash_is_the_approved_one(self, tmp_path):
        model_file = self._approved_model(tmp_path)
        with patch("app.services.ml_risk_scoring.MODEL_PATH", model_file):
            result = ml_risk_scoring._load_model()
        assert result == {"dummy": True}

    def test_a_model_other_than_the_approved_one_never_reaches_joblib(self, tmp_path, caplog):
        model_file = self._approved_model(tmp_path)
        model_file.write_bytes(model_file.read_bytes() + b"tampered")
        with patch("app.services.ml_risk_scoring.MODEL_PATH", model_file), \
                patch("joblib.load") as load:
            result = ml_risk_scoring._load_model()
        assert result is None
        load.assert_not_called()
        assert any(r.levelname == "ERROR" and "NOT loaded" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("content", [None, "", "not-a-hash  risk_model.joblib\n", "ABC" * 30])
    def test_no_valid_expected_hash_means_no_model(self, tmp_path, caplog, content):
        model_file = self._approved_model(tmp_path)
        digest_file = tmp_path / "risk_model.sha256"
        if content is None:
            digest_file.unlink()
        else:
            digest_file.write_text(content, encoding="ascii")
        with patch("app.services.ml_risk_scoring.MODEL_PATH", model_file), \
                patch("joblib.load") as load:
            result = ml_risk_scoring._load_model()
        assert result is None
        load.assert_not_called()
        assert any(r.levelname == "ERROR" for r in caplog.records)

    def test_the_repository_pins_the_model_it_expects(self):
        """model/risk_model.sha256 is in Git and well formed: production checks against it."""
        expected = ml_risk_scoring._expected_digest(ml_risk_scoring.MODEL_PATH)
        assert expected is not None

    def test_caches_model_after_first_load(self, tmp_path):
        with patch("app.services.ml_risk_scoring.MODEL_PATH", tmp_path / "missing.joblib"):
            r1 = ml_risk_scoring._load_model()
            r2 = ml_risk_scoring._load_model()  # second call: no re-attempt
        assert r1 is None
        assert r2 is None
        assert ml_risk_scoring._model_loaded is True

    def test_returns_none_on_corrupt_file(self, tmp_path):
        # Approved by hash but unreadable: joblib's own failure, still no model.
        bad_file = tmp_path / "bad.joblib"
        bad_file.write_bytes(b"not a joblib file")
        (tmp_path / "bad.sha256").write_text(
            f"{ml_risk_scoring.file_digest(bad_file)}  bad.joblib\n", encoding="ascii")
        with patch("app.services.ml_risk_scoring.MODEL_PATH", bad_file):
            result = ml_risk_scoring._load_model()
        assert result is None


# ---------------------------------------------------------------------------
# compute_ml_risk_scores
# ---------------------------------------------------------------------------

class TestComputeMlRiskScores:
    def setup_method(self):
        _reset_model_cache()

    def teardown_method(self):
        _reset_model_cache()

    def test_returns_empty_dict_when_model_not_loaded(self):
        with patch.object(ml_risk_scoring, "_load_model", return_value=None):
            db = MagicMock()
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))
        assert result == {}

    def test_returns_empty_dict_when_no_contracts(self):
        mock_model = MagicMock()
        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            db = MagicMock()
            db.query.return_value.filter.return_value.all.return_value = []
            db.query.return_value.all.return_value = []
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))
        assert result == {}

    def test_returns_ml_scores_for_contracts(self):
        future = date.today() + timedelta(days=200)
        contracts = [_make_contract(1, end_date=future, org_id=uid(1))]

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.6, 0.3, 0.1]])
        mock_model.predict.return_value = np.array([0])  # LOW

        fv_row = MagicMock()
        fv_row.contract_id = 1
        fv_row.total = 10000.0
        fv_row.std = 500.0
        fv_row.count = 12

        db = MagicMock()
        db.query.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = [fv_row]

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        assert 1 in result
        assert result[1]["mlScore"] == pytest.approx(0.1, abs=1e-4)
        assert result[1]["mlLevel"] == "LOW"

    def test_financial_values_are_filtered_by_organization_too(self):
        """OWASP Multi-Tenant: the totals query names the organization, not only its contracts."""
        future = date.today() + timedelta(days=200)
        contracts = [_make_contract(1, end_date=future, org_id=uid(1))]
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.6, 0.3, 0.1]])
        mock_model.predict.return_value = np.array([0])

        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = []

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        criteria = [str(c) for call in db.query.return_value.filter.call_args_list for c in call.args]
        assert any("financial_values.organization_id" in c for c in criteria), criteria

    def test_returns_empty_dict_when_prediction_raises(self):
        future = date.today() + timedelta(days=100)
        contracts = [_make_contract(1, end_date=future)]

        mock_model = MagicMock()
        mock_model.predict_proba.side_effect = RuntimeError("prediction error")

        fv_row = MagicMock()
        fv_row.contract_id = 1
        fv_row.total = 5000.0
        fv_row.std = 0.0
        fv_row.count = 1

        db = MagicMock()
        db.query.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = [fv_row]

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        assert result == {}

    def test_high_risk_contract_maps_correctly(self):
        past = date.today() - timedelta(days=5)
        # ACTIVE with a past end date: the nightly scheduler hasn't marked it
        # EXPIRED yet, so it is still scored.
        contracts = [_make_contract(1, status="ACTIVE", end_date=past, org_id=uid(1))]

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.05, 0.10, 0.85]])
        mock_model.predict.return_value = np.array([2])  # HIGH

        fv_row = MagicMock()
        fv_row.contract_id = 1
        fv_row.total = 50000.0
        fv_row.std = 0.0
        fv_row.count = 6

        db = MagicMock()
        db.query.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = [fv_row]

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        assert result[1]["mlScore"] == pytest.approx(0.85, abs=1e-4)
        assert result[1]["mlLevel"] == "HIGH"

    def test_skips_cancelled_and_expired_contracts(self):
        future = date.today() + timedelta(days=100)
        past = date.today() - timedelta(days=10)
        contracts = [
            _make_contract(1, status="ACTIVE", end_date=future),
            _make_contract(2, status="CANCELLED", end_date=past),
            _make_contract(3, status="DRAFT", end_date=future),
            _make_contract(4, status="EXPIRED", end_date=past),
        ]

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
        mock_model.predict.return_value = np.array([0, 2])

        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = []

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        # Only ACTIVE/DRAFT rows reach the model, and each score lands on the
        # right contract id.
        assert mock_model.predict_proba.call_args.args[0].shape[0] == 2
        assert result == {
            1: {"mlScore": 0.1, "mlLevel": "LOW"},
            3: {"mlScore": 0.7, "mlLevel": "HIGH"},
        }

    def test_returns_empty_dict_when_only_closed_contracts(self):
        past = date.today() - timedelta(days=10)
        contracts = [_make_contract(1, status="CANCELLED", end_date=past)]

        mock_model = MagicMock()
        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = contracts
        db.query.return_value.filter.return_value.group_by.return_value.all.return_value = []

        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            result = ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1))

        assert result == {}
        mock_model.predict_proba.assert_not_called()

    def test_refuses_without_org_id(self):
        # No organization never means "every organization".
        mock_model = MagicMock()
        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            db = MagicMock()
            with pytest.raises(ValueError):
                ml_risk_scoring.compute_ml_risk_scores(db, org_id=None)
        db.query.assert_not_called()

    def test_manager_id_narrows_the_organization(self):
        # A MANAGER caller keeps the organization filter and adds its own.
        mock_model = MagicMock()
        with patch.object(ml_risk_scoring, "_load_model", return_value=mock_model):
            db = MagicMock()
            db.query.return_value.filter.return_value.filter.return_value.all.return_value = []
            ml_risk_scoring.compute_ml_risk_scores(db, org_id=uid(1), manager_id=uid(42))
        db.query.return_value.filter.assert_called_once()
        db.query.return_value.filter.return_value.filter.assert_called_once()


# ── build_org_stats / build_feature_row: exact values ────────────────────────

from datetime import date as _date
from types import SimpleNamespace

from app.services.risk_features import build_feature_row, build_org_stats


def test_org_stats_count_a_contract_without_amounts_as_zero():
    contracts = [SimpleNamespace(id="c1", organization_id="o"), SimpleNamespace(id="c2", organization_id="o")]
    mean, std = build_org_stats(contracts, {"c1": 0.5})["o"]
    assert mean == 0.25
    assert std == pytest.approx(0.353553, abs=1e-6)   # sample std, kept even below 1


def test_org_stats_of_a_single_contract_use_a_spread_of_one():
    # Without computing a sample spread of one value first (numpy would warn: no degrees of freedom).
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert build_org_stats([SimpleNamespace(id="c1", organization_id="o")], {"c1": 7.0}) == {"o": (7.0, 1.0)}


def test_feature_row_counts_days_from_the_given_day():
    row = build_feature_row(_date(2020, 1, 31), "ACTIVE", 0.0, 0, 0.0, None, {}, today=_date(2020, 1, 1))
    assert row[0] == 30.0
