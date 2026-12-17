import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from ripple_engine import accounts as a
from ripple_engine.conventions import Sector, Situation
from ripple_engine.types import HouseholdState

HOUSEHOLDS, FIRMS, GOVERNMENT, REST_OF_WORLD = Sector
WEIGHTS = np.array([2.0, 3.0])


def households(**changes: Any) -> HouseholdState:
    """Two household records, with weights 2 and 3."""
    values: dict[str, Any] = {
        "savings": np.zeros(2),
        "credit_used": np.zeros(2),
        "arrears": np.zeros(2),
        "income": np.zeros(2),
        "spending": np.zeros((2, 2)),
        "situations": np.zeros((2, len(Situation)), dtype=np.int64),
    }
    return HouseholdState(**(values | changes))


def quarter() -> dict[str, Any]:
    """Wages of $20 each; spending $14; $5 borrowed, $2 repaid and $1 of bills unpaid.

    Savings change by 20 - 14 + 5 + 1 - 2 = $10 each. National amounts are 5 times as large.
    """
    ledger = a.Ledger(quarter=7)
    ledger = a.post(
        ledger,
        "wages",
        FIRMS,
        HOUSEHOLDS,
        100.0,
        {"paid": np.array([70.0, 30.0]), "received": np.array([40.0, 60.0])},
    )
    ledger = a.post(ledger, "consumption", HOUSEHOLDS, FIRMS, 70.0)
    ledger = a.post(ledger, "credit_draw", FIRMS, HOUSEHOLDS, 25.0)
    ledger = a.post(ledger, "arrears", FIRMS, HOUSEHOLDS, 5.0)
    ledger = a.post(ledger, "debt_repayment", HOUSEHOLDS, FIRMS, 10.0)
    before = households(savings=np.array([100.0, 0.0]), credit_used=np.array([2.0, 4.0]))
    after = households(
        savings=np.array([110.0, 10.0]),
        credit_used=np.array([5.0, 7.0]),
        arrears=np.array([1.0, 1.0]),
        income=np.array([20.0, 20.0]),
        spending=np.array([[10.0, 4.0], [14.0, 0.0]]),
    )
    prev = a.opening_stocks(before, WEIGHTS, 1_000.0, 500.0, 0.0)
    return {
        "prev": prev,
        "now": a.roll_stocks(prev, ledger),
        "ledger": ledger,
        "households_prev": before,
        "households_now": after,
        "weights": WEIGHTS,
    }


# --- posting ---


def test_post_adds_to_a_new_ledger() -> None:
    empty = a.Ledger(quarter=0)
    ledger = a.post(empty, "exports", REST_OF_WORLD, FIRMS, 3.0)
    assert empty.postings == ()
    assert (ledger.postings[0].paid, ledger.postings[0].received) == (3.0, 3.0)


def test_post_accepts_zero() -> None:
    assert a.post(a.Ledger(quarter=0), "tax_ai", FIRMS, GOVERNMENT, 0.0).postings


@pytest.mark.parametrize("amount", [-1.0, math.nan, math.inf])
def test_post_rejects_negative_or_non_finite_amounts(amount: float) -> None:
    with pytest.raises(a.AccountingError, match=r"quarter 4.*wages"):
        a.post(a.Ledger(quarter=4), "wages", FIRMS, HOUSEHOLDS, amount)


def test_post_rejects_unknown_kinds_and_wrong_directions() -> None:
    with pytest.raises(a.AccountingError, match="balancing_item"):
        a.post(a.Ledger(quarter=0), "balancing_item", FIRMS, HOUSEHOLDS, 1.0)
    with pytest.raises(a.AccountingError, match="wages"):
        a.post(a.Ledger(quarter=0), "wages", HOUSEHOLDS, FIRMS, 1.0)


def test_kinds_and_directions() -> None:
    """Written out by hand: one wrong direction here would flip a sign everywhere."""
    h, f, g, r = Sector
    assert {kind: set(rule.routes) for kind, rule in a.KINDS.items()} == {
        "wages": {(f, h)},
        "dividends": {(f, h), (f, r)},
        "benefits": {(g, h)},
        "private_income": {(f, h)},
        "policy_payments": {(g, h)},
        "tax_refunds": {(g, h)},
        "wage_subsidy": {(g, f)},
        "production_subsidy": {(g, f)},
        "other_means": {(f, h), (h, f)},
        "debt_payments": {(h, f)},
        "plan_savings": {(h, f)},
        "consumption": {(h, f), (h, r)},
        "government_purchases": {(g, f), (g, r)},
        "investment": {(f, f), (f, r)},
        "intermediate": {(f, f), (f, r)},
        "exports": {(r, f)},
        "tax_income": {(h, g)},
        "tax_payroll": {(h, g)},
        "tax_corporate": {(f, g)},
        "tax_production": {(f, g)},
        "tax_ai": {(f, g)},
        "credit_draw": {(f, h)},
        "arrears": {(f, h)},
        "debt_repayment": {(h, f)},
        "arrears_repayment": {(h, f)},
    }
    financial = {kind for kind, rule in a.KINDS.items() if rule.financial}
    assert financial == {"credit_draw", "arrears", "debt_repayment", "arrears_repayment"}


# --- flows and stocks ---


def test_flow_matrix_signs() -> None:
    matrix = a.flow_matrix(quarter()["ledger"])
    rows = dict(zip(a.KINDS, matrix, strict=True))
    np.testing.assert_array_equal(rows["wages"], [100.0, -100.0, 0.0, 0.0])
    np.testing.assert_array_equal(rows["consumption"], [-70.0, 70.0, 0.0, 0.0])
    np.testing.assert_array_equal(rows["exports"], [0.0, 0.0, 0.0, 0.0])


def test_payments_between_firms_net_to_zero() -> None:
    ledger = a.post(a.Ledger(quarter=0), "intermediate", FIRMS, FIRMS, 5.0)
    assert (a.flow_matrix(ledger) == 0).all()


def test_borrowing_is_not_income() -> None:
    np.testing.assert_array_equal(a.net_lending(quarter()["ledger"]), [30.0, -30.0, 0.0, 0.0])


def test_roll_stocks_with_credit_arrears_and_repayment() -> None:
    """Savings 200 + 30 + 25 + 5 - 10; debt 16 + 25 - 10; arrears 0 + 5; firms 1,000 - 30."""
    assert quarter()["now"] == a.Stocks(
        households_savings=250.0,
        households_debt=31.0,
        households_arrears=5.0,
        firms_net_financial=970.0,
        government_debt=500.0,
        rest_of_world_net=0.0,
    )


# --- the guardrail ---


def test_check_passes_a_balanced_quarter() -> None:
    a.check(**quarter())


def test_check_names_the_kind_and_the_gap() -> None:
    q = quarter()
    broken = replace(q["ledger"].postings[0], paid=90.0, received=100.0, detail=None)
    q["ledger"] = replace(q["ledger"], postings=(broken, *q["ledger"].postings[1:]))
    with pytest.raises(a.AccountingError, match=r"quarter 7.*wages.*10\.0") as caught:
        a.check(**q)
    assert (caught.value.quarter, caught.value.gap) == (7, 10.0)


def test_check_rejects_a_breakdown_that_does_not_add_up() -> None:
    q = quarter()
    detail = {"paid": np.array([70.0, 25.0])}
    broken = replace(q["ledger"].postings[0], detail=detail)
    q["ledger"] = replace(q["ledger"], postings=(broken, *q["ledger"].postings[1:]))
    with pytest.raises(a.AccountingError, match=r"wages.*paid.*5\.0"):
        a.check(**q)


def test_check_rejects_postings_that_bypassed_post() -> None:
    q = quarter()
    bad = a.Posting("wages", FIRMS, HOUSEHOLDS, paid=-5.0, received=-5.0)
    q["ledger"] = replace(q["ledger"], postings=(*q["ledger"].postings, bad))
    with pytest.raises(a.AccountingError, match="wages"):
        a.check(**q)


@pytest.mark.parametrize(
    "stock",
    [
        "households_savings",
        "households_debt",
        "households_arrears",
        "firms_net_financial",
        "government_debt",
        "rest_of_world_net",
    ],
)
def test_check_rejects_a_stock_that_changed_on_its_own(stock: str) -> None:
    q = quarter()
    q["now"] = replace(q["now"], **{stock: getattr(q["now"], stock) + 5.0})
    with pytest.raises(a.AccountingError, match=stock):
        a.check(**q)


def test_check_names_the_household_whose_budget_is_off() -> None:
    q = quarter()
    q["households_now"] = replace(q["households_now"], savings=np.array([110.0, 15.0]))
    with pytest.raises(a.AccountingError, match=r"household 1\b.*5\.0"):
        a.check(**q)


def test_check_rejects_a_household_balance_that_is_not_finite() -> None:
    q = quarter()
    q["households_now"] = replace(q["households_now"], savings=np.array([110.0, np.inf]))
    with pytest.raises(a.AccountingError, match="household 1"):
        a.check(**q)


def test_check_compares_household_totals_with_the_sector() -> None:
    """Each record balances, but together they spent $15 that the ledger never saw."""
    q = quarter()
    q["households_now"] = replace(
        q["households_now"],
        income=np.array([20.0, 25.0]),
        spending=np.array([[10.0, 4.0], [14.0, 5.0]]),
    )
    with pytest.raises(a.AccountingError, match=r"spending.*15\.0"):
        a.check(**q)


def test_check_allows_rounding_but_nothing_more() -> None:
    q = quarter()
    now = q["now"]
    a.check(**(q | {"now": replace(now, government_debt=now.government_debt + 0.9)}))
    with pytest.raises(a.AccountingError):
        a.check(**(q | {"now": replace(now, government_debt=now.government_debt + 1.1)}))
