from tests.ids import uid
import pytest
from datetime import date, timedelta
from unittest.mock import MagicMock
from app.services.risk_scoring import (
    _expiry_score, _z_score, _level, _build_org_stats, compute_risk_scores,
)


class CounterpartyMock:
    def __init__(self, name):
        self.name = name


class ContractMock:
    def __init__(self, id, name, end_date, org_id, status="ACTIVE"):
        self.id = id
        self.counterparty = CounterpartyMock(name)
        self.end_date = end_date
        self.organization_id = org_id
        self.status = status


class FVRowMock:
    def __init__(self, contract_id, total):
        self.contract_id = contract_id
        self.total = total


# ── _expiry_score ──────────────────────────────────────────────────────────────

def test_expiry_no_end_date():
    score, anomalies = _expiry_score(None)
    assert score == 0.3
    assert anomalies == ["NO_END_DATE"]

def test_expiry_expired():
    score, anomalies = _expiry_score(date.today() - timedelta(days=1))
    assert score == 1.0
    assert anomalies == ["EXPIRED"]

def test_expiry_expiring_soon():
    score, anomalies = _expiry_score(date.today() + timedelta(days=15))
    assert score == 0.8
    assert anomalies == ["EXPIRING_SOON"]

def test_expiry_within_90_days():
    score, anomalies = _expiry_score(date.today() + timedelta(days=60))
    assert score == 0.5
    assert anomalies == []

def test_expiry_within_180_days():
    score, anomalies = _expiry_score(date.today() + timedelta(days=120))
    assert score == 0.3
    assert anomalies == []

def test_expiry_far_future():
    score, anomalies = _expiry_score(date.today() + timedelta(days=365))
    assert score == 0.1
    assert anomalies == []


# ── _z_score ───────────────────────────────────────────────────────────────────

def test_z_score_unusual_high():
    stats = {1: (5000.0, 1000.0)}
    z, anomalies = _z_score(12000.0, 1, stats)
    assert anomalies == ["UNUSUAL_VALUE"]

def test_z_score_unusual_low():
    stats = {1: (5000.0, 1000.0)}
    z, anomalies = _z_score(0.0, 1, stats)
    assert anomalies == ["UNUSUAL_VALUE"]

def test_z_score_normal():
    stats = {1: (5000.0, 1000.0)}
    _, anomalies = _z_score(5000.0, 1, stats)
    assert anomalies == []

def test_z_score_no_org_id():
    z, anomalies = _z_score(5000.0, None, {})
    assert z == 0.0
    assert anomalies == []

def test_z_score_org_not_in_stats():
    z, anomalies = _z_score(5000.0, 99, {})
    assert z == 0.0


# ── _level ─────────────────────────────────────────────────────────────────────

def test_level_high():
    assert _level(0.65) == "HIGH"
    assert _level(1.0) == "HIGH"

def test_level_medium():
    assert _level(0.35) == "MEDIUM"
    assert _level(0.64) == "MEDIUM"

def test_level_low():
    assert _level(0.0) == "LOW"
    assert _level(0.34) == "LOW"


# ── _build_org_stats ───────────────────────────────────────────────────────────

def test_build_org_stats_single_contract():
    contracts = [ContractMock(1, "A", None, 1)]
    stats = _build_org_stats(contracts, {1: 5000.0})
    assert stats[1][0] == 5000.0
    assert stats[1][1] == 1.0  # default std when single item

def test_build_org_stats_multiple_contracts():
    contracts = [ContractMock(1, "A", None, 1), ContractMock(2, "B", None, 1)]
    stats = _build_org_stats(contracts, {1: 4000.0, 2: 6000.0})
    assert stats[1][0] == 5000.0
    assert stats[1][1] > 0

def test_build_org_stats_zero_std_fallback():
    contracts = [ContractMock(1, "A", None, 1), ContractMock(2, "B", None, 1)]
    stats = _build_org_stats(contracts, {1: 5000.0, 2: 5000.0})
    assert stats[1][1] == 1.0  # std=0 replaced with 1.0


# ── compute_risk_scores ────────────────────────────────────────────────────────

def make_risk_session(contracts, fv_rows):
    # Both queries are filtered by organization first.
    session = MagicMock()
    contracts_q = MagicMock()
    contracts_q.filter.return_value.all.return_value = contracts
    fv_q = MagicMock()
    fv_q.filter.return_value.group_by.return_value.all.return_value = fv_rows
    session.query.side_effect = [contracts_q, fv_q]
    return session


def make_manager_risk_session(contracts, fv_rows):
    # Organization filter, then the manager's narrowing filter, on both queries.
    session = MagicMock()
    contracts_q = MagicMock()
    contracts_q.filter.return_value.filter.return_value.all.return_value = contracts
    fv_q = MagicMock()
    fv_q.filter.return_value.filter.return_value.group_by.return_value.all.return_value = fv_rows
    session.query.side_effect = [contracts_q, fv_q]
    return session, contracts_q, fv_q


def test_compute_risk_scores_empty():
    session = MagicMock()
    session.query.return_value.filter.return_value.all.return_value = []
    assert compute_risk_scores(session, org_id=uid(1)) == []


def test_compute_risk_scores_refuses_without_org_id():
    # No organization never means "every organization".
    session = MagicMock()
    with pytest.raises(ValueError):
        compute_risk_scores(session, org_id=None)
    session.query.assert_not_called()


def test_compute_risk_scores_sorted_descending():
    today = date.today()
    contracts = [
        ContractMock(1, "Expired Corp", today - timedelta(days=10), 1),
        ContractMock(2, "Soon Ltd", today + timedelta(days=15), 1),
        ContractMock(3, "Far Inc", today + timedelta(days=365), 1),
        ContractMock(4, "No Date SA", None, 1),
    ]
    fv_rows = [FVRowMock(c.id, 10000.0) for c in contracts]
    result = compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1))
    assert len(result) == 4
    for i in range(len(result) - 1):
        assert result[i]["riskScore"] >= result[i + 1]["riskScore"]


def test_compute_risk_scores_structure():
    today = date.today()
    contracts = [ContractMock(1, "Acme", today - timedelta(days=5), 1)]
    fv_rows = [FVRowMock(1, 50000.0)]
    result = compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1))
    assert len(result) == 1
    item = result[0]
    assert item["contractId"] == 1
    assert item["customerName"] == "Acme"
    assert 0.0 <= item["riskScore"] <= 1.0
    assert item["level"] in ("HIGH", "MEDIUM", "LOW")
    assert "EXPIRED" in item["anomalies"]


def test_compute_risk_scores_unusual_value():
    today = date.today()
    # With 5 contracts at 1000 and 1 at 100000: z ≈ 2.04 > 2 → UNUSUAL_VALUE
    contracts = [ContractMock(i, f"Normal{i}", today + timedelta(days=365), 1) for i in range(1, 6)]
    contracts.append(ContractMock(6, "Outlier", today + timedelta(days=365), 1))
    fv_rows = [FVRowMock(i, 1000.0) for i in range(1, 6)]
    fv_rows.append(FVRowMock(6, 100000.0))
    result = compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1))
    outlier = next(r for r in result if r["contractId"] == 6)
    assert "UNUSUAL_VALUE" in outlier["anomalies"]


def test_compute_risk_scores_skips_cancelled_and_expired_contracts():
    # Regression test: a cancelled contract with a past end date showed up as
    # "HIGH / EXPIRED" in the dashboard's recommended actions.
    today = date.today()
    contracts = [
        ContractMock(1, "Active", today + timedelta(days=15), 1, status="ACTIVE"),
        ContractMock(2, "Draft", today + timedelta(days=365), 1, status="DRAFT"),
        ContractMock(3, "Cancelled", today - timedelta(days=10), 1, status="CANCELLED"),
        ContractMock(4, "Expired", today - timedelta(days=10), 1, status="EXPIRED"),
    ]
    fv_rows = [FVRowMock(c.id, 10000.0) for c in contracts]
    result = compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1))
    assert sorted(r["contractId"] for r in result) == [1, 2]


def test_compute_risk_scores_keeps_closed_contracts_in_value_baseline():
    # Closed contracts are not scored but still shape the org's value
    # baseline, same as at training time: without the four cancelled
    # contracts at 1000, the 100000 contract would not stand out.
    today = date.today()
    far = today + timedelta(days=365)
    contracts = [ContractMock(i, f"Old{i}", far, 1, status="CANCELLED") for i in range(1, 5)]
    contracts.append(ContractMock(5, "Normal", far, 1))
    contracts.append(ContractMock(6, "Outlier", far, 1))
    fv_rows = [FVRowMock(i, 1000.0) for i in range(1, 6)]
    fv_rows.append(FVRowMock(6, 100000.0))
    result = compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1))
    assert sorted(r["contractId"] for r in result) == [5, 6]
    outlier = next(r for r in result if r["contractId"] == 6)
    assert "UNUSUAL_VALUE" in outlier["anomalies"]


def test_compute_risk_scores_only_closed_contracts_returns_empty():
    today = date.today()
    contracts = [ContractMock(1, "Cancelled", today - timedelta(days=10), 1, status="CANCELLED")]
    fv_rows = [FVRowMock(1, 10000.0)]
    assert compute_risk_scores(make_risk_session(contracts, fv_rows), org_id=uid(1)) == []


def make_org_risk_session(contracts, fv_rows):
    session = MagicMock()
    contracts_q = MagicMock()
    contracts_q.filter.return_value.all.return_value = contracts
    fv_q = MagicMock()
    fv_q.filter.return_value.group_by.return_value.all.return_value = fv_rows
    session.query.side_effect = [contracts_q, fv_q]
    return session


def test_compute_risk_scores_with_org_id_filters_query():
    today = date.today()
    contracts = [ContractMock(1, "Acme", today - timedelta(days=5), 7)]
    fv_rows = [FVRowMock(1, 50000.0)]
    session = make_org_risk_session(contracts, fv_rows)

    result = compute_risk_scores(session, org_id=uid(7))

    assert len(result) == 1
    assert result[0]["contractId"] == 1


def test_compute_risk_scores_with_manager_id_filters_contracts_and_totals():
    today = date.today()
    contracts = [ContractMock(1, "Acme", today - timedelta(days=5), 7)]
    fv_rows = [FVRowMock(1, 50000.0)]
    session, _, _ = make_manager_risk_session(contracts, fv_rows)

    result = compute_risk_scores(session, org_id=uid(7), manager_id=uid(42))

    assert len(result) == 1
    assert result[0]["contractId"] == 1


def test_compute_risk_scores_manager_id_narrows_the_organization():
    # A MANAGER's contracts and totals keep the organization filter and add
    # the manager's own: never the manager instead of the organization.
    today = date.today()
    contracts = [ContractMock(1, "Acme", today - timedelta(days=5), 7)]
    fv_rows = [FVRowMock(1, 50000.0)]

    session, contracts_q, fv_q = make_manager_risk_session(contracts, fv_rows)

    compute_risk_scores(session, org_id=uid(7), manager_id=uid(42))

    contracts_q.filter.assert_called_once()
    contracts_q.filter.return_value.filter.assert_called_once()
    fv_q.filter.assert_called_once()
    fv_q.filter.return_value.filter.assert_called_once()


# ── Exact limits ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("days, expected", [
    (-1, (1.0, ["EXPIRED"])),
    (0, (0.8, ["EXPIRING_SOON"])),      # ends today: not expired yet
    (29, (0.8, ["EXPIRING_SOON"])),
    (30, (0.5, [])),
    (89, (0.5, [])),
    (90, (0.3, [])),
    (179, (0.3, [])),
    (180, (0.1, [])),
])
def test_expiry_score_limits(days, expected):
    assert _expiry_score(date.today() + timedelta(days=days)) == expected


def test_z_score_divides_by_the_spread_and_two_is_not_yet_unusual():
    assert _z_score(200.0, "org", {"org": (100.0, 50.0)}) == (2.0, [])
    assert _z_score(201.0, "org", {"org": (100.0, 50.0)}) == (2.02, ["UNUSUAL_VALUE"])


# ── On a real database: what is scored, and the exact score ──────────────────

from tests import tenant_db as t


@pytest.fixture
def two_orgs():
    db = t.new_session()
    alfa = t.counterparty(db, 1, "Alfa", t.ORG_A)
    beta = t.counterparty(db, 2, "Beta", t.ORG_A)
    a1 = t.contract(db, 1, t.ORG_A, t.MGR_1, alfa)
    a2 = t.contract(db, 2, t.ORG_A, t.MGR_2, beta)
    t.contract(db, 3, t.ORG_A, t.MGR_1)                 # no counterparty, no amounts
    b1 = t.contract(db, 4, t.ORG_B, t.MGR_1, alfa)
    t.value(db, 1, a1, t.ORG_A, 2024, 1, 60.0)
    t.value(db, 2, a1, t.ORG_A, 2024, 2, 40.0)
    t.value(db, 3, a2, t.ORG_A, 2024, 1, 300.0)
    t.value(db, 4, b1, t.ORG_B, 2024, 1, 1_000_000.0)
    t.value(db, 5, a1, t.ORG_B, 2024, 3, 5000.0)        # a stray row filed under B: not A's money
    db.commit()
    return db


def test_risk_scores_read_only_the_organization_and_sum_each_contract(two_orgs):
    # Totals 100, 300, 0: mean 133.33, sample std 152.75.
    result = compute_risk_scores(two_orgs, org_id=t.ORG_A)
    assert [(r["contractId"], r["customerName"], r["riskScore"]) for r in result] == [
        (uid(202), "Beta", 0.2055),
        (uid(203), None, 0.1764),
        (uid(201), "Alfa", 0.0891),
    ]


def test_risk_scores_for_a_manager_cover_only_their_contracts_in_the_organization(two_orgs):
    # MGR_1 also has a contract in organization B; totals 100 and 0: z = +-0.7071.
    result = compute_risk_scores(two_orgs, org_id=t.ORG_A, manager_id=t.MGR_1)
    assert sorted((r["contractId"], r["riskScore"]) for r in result) == [
        (uid(201), 0.1543), (uid(203), 0.1543),
    ]


def test_risk_score_value_part_is_capped_at_three_standard_deviations():
    db = t.new_session()
    for n in range(11):
        t.contract(db, n, t.ORG_A, t.MGR_1)
    big = t.contract(db, 11, t.ORG_A, t.MGR_1)
    t.value(db, 1, big, t.ORG_A, 2024, 1, 1200.0)
    db.commit()
    # z = 3.175 for the big one: 0.6 * 0.1 + 0.4 * 1.0; the others z = -0.2887.
    scores = [r["riskScore"] for r in compute_risk_scores(db, org_id=t.ORG_A)]
    assert scores == [0.46] + [0.0985] * 11
