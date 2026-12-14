from tests.ids import uid
import pytest
from unittest.mock import MagicMock, patch
from app.services.forecasting import compute_forecast


class FVMock:
    def __init__(self, year, month, amount):
        self.year_value = year
        self.month_value = month
        self.financial_amount = amount


def make_session(rows):
    # Every forecast query is filtered by organization first.
    session = MagicMock()
    session.query.return_value.filter.return_value.all.return_value = rows
    return session


def make_org_session(rows):
    session = MagicMock()
    session.query.return_value.filter.return_value.all.return_value = rows
    return session


def test_forecast_empty_db():
    result = compute_forecast(make_session([]), 3, org_id=uid(1))
    assert result == {"historical": [], "forecast": []}


def test_forecast_single_point():
    rows = [FVMock(2024, 1, 10000.0)]
    result = compute_forecast(make_session(rows), 3, org_id=uid(1))
    assert len(result["historical"]) == 1
    assert len(result["forecast"]) == 3
    for f in result["forecast"]:
        assert f["amount"] >= 0.0


def test_forecast_two_points():
    rows = [FVMock(2024, 1, 10000.0), FVMock(2024, 2, 12000.0)]
    result = compute_forecast(make_session(rows), 2, org_id=uid(1))
    assert len(result["historical"]) == 2
    assert len(result["forecast"]) == 2
    for f in result["forecast"]:
        assert f["lower"] <= f["amount"]
        assert f["upper"] >= f["amount"]


def test_forecast_multiple_points_with_stddev():
    rows = [
        FVMock(2024, 1, 10000.0),
        FVMock(2024, 2, 11000.0),
        FVMock(2024, 3, 12000.0),
        FVMock(2024, 4, 13000.0),
    ]
    result = compute_forecast(make_session(rows), 3, org_id=uid(1))
    assert len(result["historical"]) == 4
    assert len(result["forecast"]) == 3
    for item in result["historical"]:
        assert "month" in item
        assert "amount" in item
    for f in result["forecast"]:
        assert f["lower"] <= f["amount"] <= f["upper"]


def test_forecast_aggregates_same_month():
    rows = [FVMock(2024, 1, 5000.0), FVMock(2024, 1, 5000.0)]
    result = compute_forecast(make_session(rows), 1, org_id=uid(1))
    assert len(result["historical"]) == 1
    assert result["historical"][0]["amount"] == 10000.0


def test_forecast_negative_trend_clamps_to_zero():
    rows = [
        FVMock(2024, 1, 50000.0),
        FVMock(2024, 2, 30000.0),
        FVMock(2024, 3, 10000.0),
        FVMock(2024, 4, 1000.0),
    ]
    result = compute_forecast(make_session(rows), 6, org_id=uid(1))
    for f in result["forecast"]:
        assert f["amount"] >= 0.0
        assert f["lower"] >= 0.0


def test_forecast_with_org_id_filters_query():
    rows = [FVMock(2024, 1, 10000.0)]
    session = make_org_session(rows)
    result = compute_forecast(session, 3, org_id=uid(7))
    session.query.return_value.filter.assert_called_once()
    assert len(result["historical"]) == 1


def test_forecast_refuses_without_org_id():
    # No organization never means "every organization".
    session = make_session([FVMock(2024, 1, 10000.0)])
    with pytest.raises(ValueError):
        compute_forecast(session, 3, org_id=None)
    session.query.assert_not_called()


def test_forecast_with_manager_id_joins_and_filters_by_manager():
    rows = [FVMock(2024, 1, 10000.0)]
    session = MagicMock()
    org_scoped = session.query.return_value.filter.return_value
    org_scoped.join.return_value.filter.return_value.all.return_value = rows

    result = compute_forecast(session, 3, org_id=uid(7), manager_id=uid(42))

    org_scoped.join.return_value.filter.assert_called_once()
    assert len(result["historical"]) == 1


def test_forecast_manager_id_narrows_the_organization():
    # A MANAGER caller gets both filters: organization first, then manager —
    # never the manager instead of the organization.
    rows = [FVMock(2024, 1, 10000.0)]
    session = MagicMock()
    org_scoped = session.query.return_value.filter.return_value
    org_scoped.join.return_value.filter.return_value.all.return_value = rows

    compute_forecast(session, 3, org_id=uid(7), manager_id=uid(42))

    session.query.return_value.filter.assert_called_once()
    org_scoped.join.return_value.filter.assert_called_once()


def months_of_history(n):
    return [FVMock(2022 + i // 12, i % 12 + 1, 10000.0) for i in range(n)]


def test_forecast_reliable_flag_false_when_fewer_than_24_months():
    result = compute_forecast(make_session(months_of_history(6)), 3, org_id=uid(1))
    assert result["reliable"] is False


def test_forecast_reliable_flag_false_just_below_threshold():
    # Regression test: 12-23 months used to report reliable=True while
    # Prophet was still fit without yearly seasonality (threshold 24).
    result = compute_forecast(make_session(months_of_history(23)), 3, org_id=uid(1))
    assert result["reliable"] is False


def test_forecast_reliable_flag_true_when_24_or_more_months():
    result = compute_forecast(make_session(months_of_history(24)), 3, org_id=uid(1))
    assert result["reliable"] is True


@patch("app.services.forecasting.Prophet")
def test_seasonality_and_reliable_share_one_threshold(prophet_cls):
    # The two decisions must flip at the same history length, never apart.
    from app.services.forecasting import MIN_MONTHS_FOR_SEASONALITY
    prophet_cls.return_value.predict.side_effect = RuntimeError("skip fit")
    for n in (MIN_MONTHS_FOR_SEASONALITY - 1, MIN_MONTHS_FOR_SEASONALITY):
        result = compute_forecast(make_session(months_of_history(n)), 3, org_id=uid(1))
        yearly = prophet_cls.call_args.kwargs["yearly_seasonality"]
        assert yearly is result["reliable"]


def test_forecast_single_point_is_not_reliable():
    rows = [FVMock(2024, 1, 10000.0)]
    result = compute_forecast(make_session(rows), 3, org_id=uid(1))
    assert result["reliable"] is False


def test_forecast_prophet_exception_falls_back_to_flat():
    rows = [FVMock(2024, m, 10000.0) for m in range(1, 4)]
    with patch("app.services.forecasting._prophet_forecast", side_effect=RuntimeError("Stan error")):
        result = compute_forecast(make_session(rows), 2, org_id=uid(1))
    assert len(result["forecast"]) == 2
    for f in result["forecast"]:
        assert f["amount"] >= 0.0
        assert "lower" in f
        assert "upper" in f


# ── On a real database: what the query actually returns ──────────────────────

import logging

import pandas as pd

from app.services.forecasting import _flat_forecast, _prophet_forecast
from tests import tenant_db as t


@pytest.fixture
def two_orgs():
    db = t.new_session()
    a1 = t.contract(db, 1, t.ORG_A, t.MGR_1)
    a2 = t.contract(db, 2, t.ORG_A, t.MGR_2)
    b1 = t.contract(db, 3, t.ORG_B, t.MGR_1)
    t.value(db, 1, a1, t.ORG_A, 2024, 1, 100.0)
    t.value(db, 2, a2, t.ORG_A, 2024, 1, 1000.0)
    t.value(db, 3, b1, t.ORG_B, 2024, 1, 50000.0)
    t.value(db, 4, b1, t.ORG_B, 2024, 3, 7.0)
    db.commit()
    return db


def test_forecast_reads_only_its_own_organization(two_orgs):
    result = compute_forecast(two_orgs, 2, org_id=t.ORG_A)
    assert result["historical"] == [{"month": "2024-01", "amount": 1100.0}]
    assert result["forecast"] == [
        {"month": "2024-02", "amount": 1100.0, "lower": 990.0, "upper": 1210.0},
        {"month": "2024-03", "amount": 1100.0, "lower": 990.0, "upper": 1210.0},
    ]


def test_forecast_for_a_manager_reads_only_their_contracts_in_the_organization(two_orgs):
    # MGR_1 also has a contract in organization B: it must stay out.
    result = compute_forecast(two_orgs, 1, org_id=t.ORG_A, manager_id=t.MGR_1)
    assert result["historical"] == [{"month": "2024-01", "amount": 100.0}]


def test_forecast_of_an_organization_without_data_is_empty(two_orgs):
    assert compute_forecast(two_orgs, 3, org_id=uid(9)) == {"historical": [], "forecast": []}


# ── The numbers it returns ────────────────────────────────────────────────────

def test_flat_forecast_rounds_to_cents_with_a_ten_percent_band():
    assert _flat_forecast(1234.567, 1) == [{"amount": 1234.57, "lower": 1111.11, "upper": 1358.02}]


def test_flat_forecast_rounds_every_bound_to_cents():
    assert _flat_forecast(1.234, 1) == [{"amount": 1.23, "lower": 1.11, "upper": 1.36}]


def test_flat_forecast_lower_bound_stops_at_zero_not_above():
    assert _flat_forecast(0.5, 1) == [{"amount": 0.5, "lower": 0.45, "upper": 0.55}]


def test_historical_amounts_are_rounded_to_cents():
    result = compute_forecast(make_session([FVMock(2024, 1, 1234.567)]), 1, org_id=uid(1))
    assert result["historical"] == [{"month": "2024-01", "amount": 1234.57}]


@pytest.mark.parametrize("asked, given", [(0, 1), (1, 1), (24, 24), (30, 24)])
def test_forecast_horizon_is_kept_between_one_and_24_months(asked, given):
    result = compute_forecast(make_session([FVMock(2024, 1, 10.0)]), asked, org_id=uid(1))
    assert len(result["forecast"]) == given


def test_two_months_of_history_already_go_to_prophet():
    rows = [FVMock(2024, 1, 10.0), FVMock(2024, 2, 20.0)]
    with patch("app.services.forecasting._prophet_forecast", return_value=["prophet"]) as fit:
        result = compute_forecast(make_session(rows), 30, org_id=uid(1))
    assert result["forecast"] == ["prophet"]
    df, horizon = fit.call_args.args
    assert horizon == 24
    assert list(df.columns) == ["ds", "y"]
    assert list(df["ds"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-02-01"]
    assert list(df["y"]) == [10.0, 20.0]


def test_prophet_failure_repeats_the_last_month_and_says_why(caplog):
    rows = [FVMock(2024, 1, 100.0), FVMock(2024, 2, 200.0), FVMock(2024, 3, 300.0)]
    with patch("app.services.forecasting._prophet_forecast", side_effect=RuntimeError("Stan error")):
        with caplog.at_level(logging.WARNING, logger="app.services.forecasting"):
            result = compute_forecast(make_session(rows), 2, org_id=uid(1))
    assert result["forecast"] == [
        {"month": "2024-04", "amount": 300.0, "lower": 270.0, "upper": 330.0},
        {"month": "2024-05", "amount": 300.0, "lower": 270.0, "upper": 330.0},
    ]
    assert [r.getMessage() for r in caplog.records] == [
        "Prophet failed (Stan error), falling back to flat forecast"
    ]


@patch("app.services.forecasting.Prophet")
def test_prophet_settings_and_how_its_output_is_read(prophet_cls):
    model = prophet_cls.return_value
    model.make_future_dataframe.return_value = "future"
    model.predict.return_value = pd.DataFrame({
        "ds": pd.to_datetime(["2024-03-01", "2024-04-01", "2024-05-01"]),
        "yhat": [999.0, -5.0, 1234.567],
        "yhat_lower": [999.0, -1.0, 0.5678],
        "yhat_upper": [999.0, 10.123, 2000.004],
    })
    df = pd.DataFrame({"ds": pd.to_datetime(["2024-01-01", "2024-02-01"]), "y": [1.0, 2.0]})

    result = _prophet_forecast(df, 2)

    prophet_cls.assert_called_once_with(
        yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
        interval_width=0.95, seasonality_mode="additive",
    )
    model.fit.assert_called_once_with(df)
    model.make_future_dataframe.assert_called_once_with(periods=2, freq="MS")
    model.predict.assert_called_once_with("future")
    # Only the last h rows; amount and lower never below zero, upper as given.
    assert result == [
        {"month": "2024-04", "amount": 0.0, "lower": 0.0, "upper": 10.12},
        {"month": "2024-05", "amount": 1234.57, "lower": 0.57, "upper": 2000.0},
    ]
