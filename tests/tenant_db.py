"""A real (in-memory SQLite) database with two organizations, for tests that must
prove what a query filters, not only that a filter was called.

Organization A (uid(1)) has two managers, uid(11) and uid(12); organization B
(uid(2)) reuses manager uid(11), so a manager filter that replaced the
organization filter instead of narrowing it would leak B's rows.
"""
from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import Contract, Counterparty, FinancialValue
from tests.ids import uid

ORG_A, ORG_B = uid(1), uid(2)
MGR_1, MGR_2 = uid(11), uid(12)
FAR = date(2099, 1, 1)


def new_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def counterparty(db, n, name, org):
    db.add(Counterparty(id=uid(100 + n), name=name, type="SUPPLIER", organization_id=org))
    return uid(100 + n)


def contract(db, n, org, manager, cp=None, status="ACTIVE", end=FAR):
    db.add(Contract(id=uid(200 + n), counterparty_id=cp, status=status, end_date=end,
                    organization_id=org, manager_id=manager))
    return uid(200 + n)


def value(db, n, contract_id, org, year, month, amount):
    db.add(FinancialValue(id=uid(300 + n), contract_id=contract_id, organization_id=org,
                          year_value=year, month_value=month, financial_amount=amount))
    return uid(300 + n)
