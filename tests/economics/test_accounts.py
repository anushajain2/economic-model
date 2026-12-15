"""AC-1 and the rule that money and people are conserved in any quarter."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine import accounts as a
from ripple_engine.conventions import FloatArray, Sector, Situation, Status
from ripple_engine.population import population_check, start_counts
from ripple_engine.types import HouseholdState, PersonState

pytestmark = pytest.mark.economics

HOUSEHOLDS, FIRMS, GOVERNMENT, REST_OF_WORLD = Sector
WEIGHTS = np.array([2.0, 3.0, 5.0])
ROUTES = [(kind, *route) for kind, rule in a.KINDS.items() for route in sorted(rule.routes)]


def test_ac_1_hand_worked_quarter() -> None:
    """Households 100 + 10 - 80 - 20; government 20 - 10; firms 80 - 100."""
    ledger = a.Ledger(quarter=0)
    ledger = a.post(ledger, "wages", FIRMS, HOUSEHOLDS, 100.0)
    ledger = a.post(ledger, "consumption", HOUSEHOLDS, FIRMS, 80.0)
    ledger = a.post(ledger, "tax_income", HOUSEHOLDS, GOVERNMENT, 20.0)
    ledger = a.post(ledger, "benefits", GOVERNMENT, HOUSEHOLDS, 10.0)

    net = a.net_lending(ledger)
    assert net[HOUSEHOLDS] == 10.0
    assert net[GOVERNMENT] == 10.0
    assert net[FIRMS] == -20.0
    assert net[REST_OF_WORLD] == 0.0
    assert (a.flow_matrix(ledger).sum(axis=1) == 0).all()

    now = a.roll_stocks(a.Stocks(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), ledger)
    assert now == a.Stocks(
        households_savings=10.0,
        households_debt=0.0,
        households_arrears=0.0,
        firms_net_financial=-20.0,
        government_debt=-10.0,
        rest_of_world_net=0.0,
    )


@dataclass(frozen=True)
class Quarter:
    prev: a.Stocks
    now: a.Stocks
    ledger: a.Ledger
    households_prev: HouseholdState
    households_now: HouseholdState

    def check(self) -> None:
        a.check(
            self.prev, self.now, self.ledger, self.households_prev, self.households_now, WEIGHTS
        )


def household_state(
    savings: FloatArray, debt: FloatArray, arrears: FloatArray, income: FloatArray, out: FloatArray
) -> HouseholdState:
    situations = np.zeros((savings.size, len(Situation)), dtype=np.bool_)
    return HouseholdState(savings, debt, arrears, income, out[:, None], situations)


def make_quarter(flows: list[tuple[tuple[str, Sector, Sector], list[int]]]) -> Quarter:
    """A quarter whose household records are worked out here, without using the accounts code.

    Each flow has an amount per household record; its national amount is the weighted sum.
    """
    ledger = a.Ledger(quarter=3)
    income, spending, credit, arrears, repaid = (np.zeros(3) for _ in range(5))
    for (kind, payer, payee), per_record in flows:
        each = np.array(per_record, dtype=np.float64)
        detail = {"paid": WEIGHTS * each, "received": WEIGHTS * each}
        ledger = a.post(ledger, kind, payer, payee, float(WEIGHTS @ each), detail)
        if HOUSEHOLDS not in (payer, payee):
            continue
        if kind == "consumption":
            spending += each
        elif kind == "credit_draw":
            credit += each
        elif kind == "arrears":
            arrears += each
        elif kind == "debt_repayment":
            repaid += each
        else:
            income += each if payee is HOUSEHOLDS else -each

    start = np.array([6_400.0, 0.0, 50.0])
    zero = np.zeros(3)
    households_prev = household_state(start, 2 * start, start, zero, zero)
    households_now = household_state(
        start + income - spending + credit + arrears - repaid,
        2 * start + credit - repaid,
        start + arrears,
        income,
        spending,
    )
    prev = a.opening_stocks(households_prev, WEIGHTS, 1e6, 2e6, 3e6)
    return Quarter(prev, a.roll_stocks(prev, ledger), ledger, households_prev, households_now)


FLOWS = st.lists(
    st.tuples(
        st.sampled_from(ROUTES),
        st.lists(st.integers(0, 10**9), min_size=3, max_size=3),
    ),
    min_size=1,
    max_size=25,
)


@settings(max_examples=1000, deadline=None)
@given(FLOWS)
def test_any_valid_quarter_passes(
    flows: list[tuple[tuple[str, Sector, Sector], list[int]]],
) -> None:
    quarter = make_quarter(flows)
    quarter.check()
    assert abs(a.net_lending(quarter.ledger).sum()) <= 1.0


@settings(max_examples=1000, deadline=None)
@given(FLOWS, st.data())
def test_any_tampered_amount_fails(
    flows: list[tuple[tuple[str, Sector, Sector], list[int]]], data: st.DataObject
) -> None:
    """Change one side of one payment, or both sides of one that crosses sectors.

    A payment between firms that is wrong by the same amount on both sides moves no money
    between sectors, so only its breakdown by industry can show it: see the next test.
    """
    quarter = make_quarter(flows)
    postings = list(quarter.ledger.postings)
    i = data.draw(st.integers(0, len(postings) - 1))
    # Breakdowns are dropped so that the sector and household checks have to find it.
    target = replace(postings[i], detail=None)
    sides = ["paid", "received"] + (["both"] if target.payer is not target.payee else [])
    side = data.draw(st.sampled_from(sides))
    gross = float(np.abs(a.flow_matrix(quarter.ledger)).sum())
    extra = 2.0 + 1e-6 * gross  # comfortably above the tolerance
    paid = target.paid + (extra if side != "received" else 0.0)
    received = target.received + (extra if side != "paid" else 0.0)
    postings[i] = replace(target, paid=paid, received=received)
    tampered = replace(quarter, ledger=replace(quarter.ledger, postings=tuple(postings)))
    with pytest.raises(a.AccountingError):
        tampered.check()


def test_tampered_payment_between_firms_is_caught_by_its_breakdown() -> None:
    quarter = make_quarter([(("intermediate", FIRMS, FIRMS), [10, 10, 10])])
    wrong = replace(quarter.ledger.postings[0], paid=150.0, received=150.0)
    tampered = replace(quarter, ledger=replace(quarter.ledger, postings=(wrong,)))
    with pytest.raises(a.AccountingError, match=r"intermediate.*50"):
        tampered.check()


@given(st.lists(st.sampled_from(Status), min_size=4, max_size=4))
def test_people_are_conserved_however_they_move(statuses: list[Status]) -> None:
    weights = np.array([1_700.0, 0.3, 12.5, 900.0])
    start = start_counts(people([Status.EMPLOYED] * 4), weights)
    population_check(people(statuses), weights, start, quarter=2)


def people(statuses: list[Status]) -> PersonState:
    n = len(statuses)
    codes, amounts = np.zeros(n, dtype=np.int64), np.zeros(n)
    return PersonState(
        status=np.array(statuses, dtype=np.int64),
        industry=codes,
        occupation=codes,
        state=codes,
        wage=amounts,
        hours=amounts,
        quarters_out=codes,
        ui_weeks_left=codes,
        reservation=amounts,
        retraining_left=codes,
    )
