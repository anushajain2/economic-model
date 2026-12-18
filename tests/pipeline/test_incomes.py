"""Who receives income from owning, saving and benefits, worked out by hand."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from ripple_engine import government
from ripple_engine.conventions import Status
from ripple_engine.households import earner_rank
from ripple_engine.run import simulate_quarters
from ripple_engine.setup import prepare

from pipeline import incomes as n
from pipeline.population import incomes as p
from tests.fixtures.toy import law
from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

ACCOUNTS = {
    "net_dividends": 1_000.0,
    "dividends_abroad": 200.0,
    "personal_dividends": 1_250.0,
    "plan_dividends": 125.0,
    "direct_dividends": 1_125.0,
    "proprietors_income": 500.0,
    "business_tax_returns": 300.0,
}


BEFORE = {
    "direct_dividends": 1_000.0,
    "business_tax_returns": 250.0,
    "rent": 50.0,
    "interest": 400.0,
}
RETURNS = n.TaxReturns(business=900.0, dividends=200.0, interest=100.0)


def test_dividends_by_who_receives_them() -> None:
    """Of 1,000 paid, 200 goes abroad and a tenth of the rest to employers' plans: 720 is left.
    People get 1,125 in all, so 405 comes from abroad."""
    paid = n.owner_payments(ACCOUNTS, BEFORE, RETURNS)
    assert paid.dividends == pytest.approx(720)
    assert paid.received == pytest.approx(405)
    assert paid.paid_out == pytest.approx(720 + 200 + 500)
    assert paid.foreign_share == pytest.approx(200 / 1_420)


def test_tax_returns_show_where_dividends_come_from() -> None:
    """Families had 200 of 1,000 in dividends on their returns. They also had 900 of business
    income, 600 more than the 300 from rent and businesses that aren't
    companies, so that came from private companies. The last 200 stays in retirement accounts."""
    paid = n.owner_payments(ACCOUNTS, BEFORE, RETURNS)
    assert paid.listed == pytest.approx(0.2)
    assert paid.private == pytest.approx(0.6)
    with pytest.raises(ValueError, match="of all dividends"):
        n.owner_payments(ACCOUNTS, BEFORE, replace(RETURNS, business=1_500.0))


def test_part_of_interest_is_on_tax_returns() -> None:
    """A quarter of it, 100 of 400, and all rent: 60 + 800 / 4 of 860."""
    accounts = {"interest": 800.0, "rent": 60.0, "plans_own": 5.0, "plans_employer": 6.0}
    found = n.savings(accounts, BEFORE, RETURNS)
    assert found.interest_and_rent == 860
    assert found.taxed == pytest.approx(260 / 860)


def test_returns_stand_for_every_home() -> None:
    wealth = pd.DataFrame(
        {"weight": [1.0, 3.0], "business_income": [8.0, 0], "dividends": [0, 4.0], "interest": 1.0}
    )
    assert n.tax_returns(wealth, 100.0) == n.TaxReturns(200.0, 300.0, 100.0)


def test_each_owner_gets_their_kind_of_income() -> None:
    """One home has listed shares, one a business, and one a retirement account."""
    paid = n.owner_payments(ACCOUNTS, BEFORE, RETURNS)
    weights, one = np.full(3, 2.0), np.eye(3)
    found = p.owner_income(5 * one[0], 7 * one[1], 3 * one[1], 9 * one[2], weights, paid)
    total = 720 + 500
    shares = np.array([0.2 * 720, 0.6 * 720 + 500, 0.2 * 720])
    np.testing.assert_allclose(found.share, shares / total / 2)
    np.testing.assert_allclose(found.dividend_part, [1, 0, 0])
    # 200 of the 500 in business profit isn't on tax returns.
    np.testing.assert_allclose(found.business_part, [0, (0.6 * 720 + 300) / shares[1], 0])
    np.testing.assert_allclose(found.from_abroad, np.array([0.2, 0.6, 0.2]) * 405 / 2)
    np.testing.assert_allclose(found.abroad_dividends, [0.2 * 405 / 2, 0, 0])
    np.testing.assert_allclose(found.abroad_business, [0, 0.6 * 405 / 2, 0])


def test_only_people_with_retirement_accounts_save_in_them() -> None:
    """Savers earn 2 x 800 in wages. 80 is 5% of it, and 60 is 3% of their pay of 2 x 1,000."""
    totals = n.Savings(0.0, 0.0, plans_own=80.0, plans_employer=60.0)
    own, employer = p.plan_rates(
        np.array([800.0, 800.0]),
        np.array([1_000.0, 1_000.0]),
        np.array([True, False]),
        np.array([2.0, 5.0]),
        totals,
    )
    assert own.tolist() == [pytest.approx(0.05), 0]
    assert employer.tolist() == [pytest.approx(0.03), 0]


def people() -> pd.DataFrame:
    """A retired person, and a couple of whom one works and one is looking."""
    return pd.DataFrame(
        {
            "status": [Status.RETIRED, Status.EMPLOYED, Status.UNEMPLOYED],
            "medicare": [True, False, False],
            "medicaid": [True, False, True],
            "employer_insurance": [True, True, True],
            "social_security": [4_000.0, 0.0, 0.0],
            "other_income": [-5.0, 100.0, 0.0],
        }
    )


def test_benefits_go_to_the_people_who_get_them() -> None:
    national = {
        "social_benefits": 1_000.0,
        "tax_credits": 50.0,
        "social_security": 400.0,
        "medicare": 200.0,
        "medicaid": 100.0,
        "unemployment_benefits": 20.0,
    } | dict.fromkeys(n.ASSISTANCE, 10.0)
    totals = n.benefits(national)
    assert totals.assistance == 60
    assert totals.other == pytest.approx(1_000 - 50 - 400 - 200 - 100 - 20 - 60)
    found = p.benefit_income(people(), np.array([0, 1, 1]), np.array([10.0, 10.0]), totals)
    assert found.medical.tolist() == [25, 5]
    assert found.social_security.tolist() == [40, 0]
    # Unemployment benefit is paid as claims, so it isn't here.
    assert found.other.tolist() == [3, pytest.approx(3 + 17)]
    assert found.total.sum() * 10 == pytest.approx(950 - 20)
    with pytest.raises(ValueError, match="more than the total"):
        n.benefits(national | {"social_benefits": 800.0})


def test_employers_pay_for_the_care_of_workers_and_their_children() -> None:
    """The retired person's plan isn't counted. Two adults and two children share 800."""
    care = p.employer_care(
        people(), np.array([0, 1, 1]), np.array([0, 2]), np.array([10.0, 10.0]), 800.0
    )
    assert care.tolist() == [0, 80]


def test_other_means_let_every_home_pay_for_its_base_year() -> None:
    """Homes with money left over pay for those that are short. The engine's own first quarter
    then leaves every home that keeps its pay with enough."""
    plain = toy_snapshot(rules=law.FULL)
    uneven = np.where(np.arange(plain.households.hh_weight.size) % 3, 0.2, 1.2)
    homes = replace(
        plain.households, hh_flexible_budget=plain.households.hh_flexible_budget * uneven
    )
    payouts = prepare(plain, toy_scenario(), toy_params()).base_dividends
    cash = homes.p_wage * law.CASH_SHARE
    units = government.tax_units(homes, earner_rank(homes))
    taxes = government.usual_taxes(cash, payouts, units, homes, law.FULL).total
    means = p.other_means(homes, cash, payouts, taxes, law.FULL)
    assert homes.hh_weight @ means == pytest.approx(0, abs=1e-3)
    assert (means > 1).any()
    assert (means < -1).any()
    helped = replace(homes, hh_other_means=means)
    setup = prepare(replace(plain, households=helped), toy_scenario(), toy_params())
    flows = next(simulate_quarters(setup, 1, None))[0].flows
    spending = homes.hh_housing_cost + homes.hh_committed_other + homes.hh_flexible_budget
    left = flows.disposable - spending
    pay = np.bincount(homes.p_household, weights=homes.p_wage * (homes.p_status == Status.EMPLOYED))
    same = (flows.wages > pay - 1e-6) & (flows.unemployment == 0)  # some have started a job
    assert same.mean() > 0.5
    assert left[same].min() > -1e-6
    unchanged = np.isclose(flows.wages, pay) & (flows.unemployment == 0)
    assert (unchanged & (means > 0)).any()
    np.testing.assert_allclose(left[unchanged & (means > 0)], 0, atol=1)
