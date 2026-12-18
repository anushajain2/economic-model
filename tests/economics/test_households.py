"""Engine 5: hand-worked incomes, taxes, benefits and budgets."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine import government as g
from ripple_engine import households as h
from ripple_engine.conventions import (
    CategoryGroup,
    Filing,
    HouseholdKind,
    Situation,
    Status,
)
from ripple_engine.firms import payouts
from ripple_engine.rules_eval import filing_status, pension, schedule_tax
from ripple_engine.run import run, run_baseline, simulate_quarters
from ripple_engine.scenario import RevenueUse, baseline_of
from ripple_engine.setup import prepare
from ripple_engine.types import HouseholdState, RulesArrays

from tests.fixtures import records
from tests.fixtures.toy import law
from tests.fixtures.toy.policies import CUTS, toy_policies
from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

pytestmark = pytest.mark.economics

HOUSING, GROCERIES, EATING_OUT = (
    CategoryGroup.HOUSING,
    CategoryGroup.GROCERIES,
    CategoryGroup.EATING_OUT,
)


# --- benefits ---


def test_hh_1_unemployment_benefit() -> None:
    """Half of weekly pay, up to $500, for 26 weeks."""
    out = records.people(2, status=Status.UNEMPLOYED, ui_weeks_left=26)
    weekly_pay = np.array([1_400.0, 800.0])
    assert g.weekly_benefit(weekly_pay, out.state, law.SIMPLE, 1.0).tolist() == [500.0, 400.0]
    paid, left = g.ui_benefits(out, weekly_pay * 13, law.SIMPLE, 1.0)
    assert paid.tolist() == [6_500.0, 5_200.0]
    paid, left = g.ui_benefits(replace(out, ui_weeks_left=left), weekly_pay * 13, law.SIMPLE, 1.0)
    assert paid.tolist() == [6_500.0, 5_200.0]
    assert left.tolist() == [0, 0]
    paid, _ = g.ui_benefits(replace(out, ui_weeks_left=left), weekly_pay * 13, law.SIMPLE, 1.0)
    assert paid.tolist() == [0.0, 0.0]


def test_claims_running_at_the_start_are_usual_income() -> None:
    """Pay of $800 a week gives the toy law's $400; with 20 weeks left, 13 are paid in the first
    quarter: $5,200 of usual income. The first quarter leaves the home's money from other
    sources as it was."""
    snapshot = toy_snapshot()
    data = snapshot.households
    person = int(np.flatnonzero(data.p_status == Status.UNEMPLOYED)[0])
    claim = replace(
        data,
        p_ui_weeks=np.where(np.arange(data.p_status.size) == person, 20, data.p_ui_weeks),
    )
    cash = np.where(np.arange(data.p_status.size) == person, 800.0 * 13, 0.0)
    rules = snapshot.rules
    assert g.starting_benefits(cash, claim, rules).sum() == 5_200.0
    payouts, taxes = np.zeros(data.hh_weight.size), 0.0
    added = g.usual_income(cash, payouts, taxes, claim, rules)
    added -= g.usual_income(cash, payouts, taxes, data, rules)
    home = data.p_household[person]
    assert added[home] == 5_200.0 and np.delete(added, home).max() == 0.0
    cash_share = snapshot.labour.cash_share[data.p_industry[person]]
    pay = np.where(np.arange(data.p_status.size) == person, 800.0 * 13 / cash_share, data.p_wage)
    claim = replace(claim, p_wage=pay)
    ready = prepare(replace(snapshot, households=claim), toy_scenario(), toy_params())
    flows = next(simulate_quarters(ready, 1, None))[1]
    assert flows.households.unemployment[home] == pytest.approx(5_200.0)
    assert flows.households.other_means[home] == pytest.approx(data.hh_other_means[home])


def test_benefit_settings_scale_the_amount_and_the_weeks() -> None:
    state = np.array([0, 1])
    weekly = g.weekly_benefit(np.array([800.0, 20.0]), state, law.SIMPLE, 1.5)
    assert weekly.tolist() == [600.0, 60.0]  # the second gets the state's $40 minimum x 1.5
    assert g.benefit_weeks(state, law.SIMPLE, 0.5).tolist() == [13, 10]


def test_early_pension_follows_the_formula() -> None:
    """90% of the first $1,000 a month, 30% of the next $4,000, 15% above; 70% for going early."""
    monthly = pension(np.array([500.0, 3_000.0, 7_000.0]), law.SIMPLE)
    np.testing.assert_allclose(monthly, [0.7 * 450, 0.7 * 1_500, 0.7 * 2_400])


# --- taxes ---


def test_toy_tax_schedule() -> None:
    """10% to $10,000, then 20%: $25,000 owes 1,000 + 3,000."""
    starts, rates = np.array([[0.0, 10_000.0]]), np.array([[0.1, 0.2]])
    assert schedule_tax(np.array([25_000.0]), starts, rates)[0] == pytest.approx(4_000)


def only(**incomes: np.ndarray) -> g.Incomes:
    """These kinds of income, and none of the others."""
    nothing = np.zeros(next(iter(incomes.values())).size)
    return g.Incomes(**{name: incomes.get(name, nothing) for name in g.Incomes.__annotations__})


def file_return(
    incomes: g.Incomes,
    state: np.ndarray,
    rules: RulesArrays,
    filing: np.ndarray | None = None,
    children: np.ndarray | None = None,
) -> g.TaxBreakdown:
    """Taxes of single people without children, unless told otherwise."""
    nobody = np.zeros(state.size, dtype=np.int64)
    filing = nobody if filing is None else filing
    return g.income_taxes(incomes, filing, nobody if children is None else children, state, rules)


def single_home(**incomes: float) -> g.TaxBreakdown:
    """A year's taxes for someone who lives alone in state 1, from yearly amounts."""
    quarterly = {name: np.array([amount / 4]) for name, amount in incomes.items()}
    taxes = file_return(only(**quarterly), np.array([1]), law.FULL)
    return replace(taxes, federal=4 * taxes.federal, state=4 * taxes.state)


def test_dividends_are_taxed_at_their_own_lower_rates() -> None:
    """28,000 of rent, with or without 10,000 of dividends on top.

    After the deduction the rent leaves 20,000: 1,000 + 10,000 x 20% = 3,000. Dividends then
    fill the slice from 20,000 to 30,000, which is above 12,000, at 8% = 800. As more rent the
    same 10,000 would owe 2,000.
    """
    assert single_home(property=28_000).federal[0] == pytest.approx(3_000)
    assert single_home(property=28_000, dividends=10_000).federal[0] == pytest.approx(3_800)
    assert single_home(property=38_000).federal[0] == pytest.approx(5_000)


def test_people_with_little_else_owe_nothing_on_dividends() -> None:
    """20,000 of dividends less 8,000 leaves 12,000, all inside the band taxed at 0%."""
    assert single_home(dividends=20_000).federal[0] == 0


def test_part_of_business_profit_is_not_taxed() -> None:
    """28,000 of profit leaves 20,000 taxable. A quarter of the profit is 7,000, more than a
    quarter of what's taxable, 5,000. That leaves 15,000: 1,000 + 5,000 x 20%."""
    assert single_home(property=28_000, business=28_000).federal[0] == pytest.approx(2_000)


@pytest.mark.parametrize(
    ("rent", "benefits", "taxed"),
    [
        (0.0, 12_000.0, 0.0),  # half of 12,000 is only just 6,000
        (2_000.0, 12_000.0, 1_000.0),  # half of the 2,000 above 6,000
        (4_000.0, 12_000.0, 2_300.0),  # 80% of the 1,000 above 9,000, and half of 3,000
        (50_000.0, 12_000.0, 9_600.0),  # never more than 80%
    ],
)
def test_social_security_is_taxed_only_next_to_other_income(
    rent: float, benefits: float, taxed: float
) -> None:
    with_benefits = single_home(property=rent, social_security=benefits)
    same = single_home(property=rent + taxed)
    assert with_benefits.federal[0] == pytest.approx(same.federal[0])
    assert with_benefits.state[0] == single_home(property=rent).state[0]  # states leave it out


money = st.floats(0, 60_000)


@settings(max_examples=300, deadline=None)
@given(
    kind=st.integers(0, 4),
    state=st.integers(0, 1),
    children=st.tuples(*[st.integers(0, 2)] * 3),
    pay=st.tuples(money, money),
    unemployment=money,
    other=money,
    business_part=st.floats(0, 1),
    dividends=st.floats(0, 200_000),
    social_security=st.floats(0, 12_000),
)
def test_taxes_match_a_separate_calculator(
    kind: int,
    state: int,
    children: tuple[int, int, int],
    pay: tuple[float, float],
    unemployment: float,
    other: float,
    business_part: float,
    dividends: float,
    social_security: float,
) -> None:
    """Quarterly amounts through the engine, and yearly ones bracket by bracket by hand."""
    home = np.array([0, 0])
    incomes = g.Incomes(
        cash_wages=np.array([sum(pay)]),
        unemployment=np.array([unemployment]),
        property=np.array([other]),
        business=np.array([other * business_part]),
        dividends=np.array([dividends]),
        social_security=np.array([social_security]),
        payroll_tax=g.household_payroll_tax(np.array(pay), home, 1, law.FULL),
    )
    filing = filing_status(np.array([kind]))
    taxes = file_return(incomes, np.array([state]), law.FULL, filing, np.array([sum(children)]))
    by_hand = law.yearly_taxes(
        law.FULL,
        state,
        int(filing_status(np.array([kind]))[0]),
        sum(children),
        [4 * amount for amount in pay],
        4 * unemployment,
        4 * other,
        4 * other * business_part,
        4 * dividends,
        4 * social_security,
    )
    for name, expected in by_hand.items():
        assert 4 * getattr(taxes, name)[0] == pytest.approx(expected, abs=1e-4), name


@pytest.mark.parametrize(("pay", "expected"), [(12_000.0, 1_030.0), (4_000.0, 0.0)])
def test_state_credits_and_deducting_federal_tax(pay: float, expected: float) -> None:
    """A single person earns 48,000 a year in state 0.

    Federal tax: 48,000 - 8,000 = 40,000 taxed, 1,000 + 30,000 x 20% = 7,000. Half of it is 3,500,
    over the limit of 3,000. State: 48,000 - 2,000 - 3,000 = 43,000 taxed, 900 + 13,000 x 5% =
    1,550, less the credit of 520. On 16,000 a year the credit is more than the tax.
    """
    here = replace(
        law.FULL,
        state_credit=np.full((2, 3), 520.0),
        state_federal_share=np.full((2, 3), 0.5),
        state_federal_most=np.full((2, 3), 3_000.0),
    )
    incomes = only(cash_wages=np.array([pay]))
    taxes = file_return(incomes, np.array([0]), here)
    assert 4 * taxes.state[0] == pytest.approx(expected)


def test_fifty_worked_households() -> None:
    """Taxes in a table anyone can check line by line, from the invented law in law.py."""
    path = Path(law.__file__).with_name("households_expected.csv")
    with path.open() as file:
        rows = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(file)]
    assert len(rows) == 50
    column = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    homes = np.arange(50)
    pay = np.concatenate([column["pay_1"], column["pay_2"]]) / 4
    incomes = only(
        cash_wages=(column["pay_1"] + column["pay_2"]) / 4,
        unemployment=column["unemployment"] / 4,
        property=column["other_income"] / 4,
        payroll_tax=g.household_payroll_tax(pay, np.tile(homes, 2), 50, law.FULL),
    )
    state, filing, children = (
        column[name].astype(np.int64) for name in ("state", "filing", "children")
    )
    taxes = file_return(incomes, state, law.FULL, filing, children)
    for found, name in (
        (taxes.federal, "federal"),
        (taxes.state, "state_tax"),
        (taxes.payroll, "payroll"),
    ):
        np.testing.assert_allclose(4 * found, column[name], atol=0.006, err_msg=name)


def test_adults_who_are_not_a_couple_file_their_own_returns() -> None:
    """A couple with a grown child and a friend, and a mother with two children and her father."""
    data = toy_snapshot().households
    mixed = replace(
        data,
        hh_kind=np.array([HouseholdKind.OTHER, HouseholdKind.OTHER, HouseholdKind.COUPLE]),
        hh_children=np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1]]),
        p_household=np.array([0, 0, 0, 0, 1, 1, 2, 2]),
        p_marital=np.array([0, 4, 0, 4, 2, 0, 4, 4]),  # the father's wife lives elsewhere
    )
    rank = np.array([1, 2, 0, 3, 0, 1, 1, 0])
    units = g.tax_units(mixed, rank)
    together = units.person
    assert together[0] == together[2]  # the couple
    assert np.unique(together).size == 6  # they, the child, the friend, mother, father, 1 couple
    assert units.home[together].tolist() == mixed.p_household.tolist()
    filing = [Filing(units.filing[one]).name for one in together]
    assert filing == ["MARRIED", "SINGLE", "MARRIED", "SINGLE", "HEAD", "SINGLE"] + ["MARRIED"] * 2
    assert units.children[together].tolist() == [1, 0, 1, 0, 2, 0, 1, 1]
    assert units.part[together].tolist() == [0.5, 0.25, 0.5, 0.25, 0.5, 0.5, 1, 1]


def test_sharing_a_home_does_not_raise_taxes() -> None:
    """Two friends who each earn 12,000 a quarter owe what they would living alone."""
    alone = single_home(cash_wages=48_000).federal[0]
    data = toy_snapshot().households
    n = data.hh_kind.size
    friends = replace(
        data,
        hh_kind=np.full(n, int(HouseholdKind.OTHER)),
        hh_children=np.zeros((n, 3), dtype=np.int64),
        p_marital=np.full(data.p_household.size, 4),
    )
    units = g.tax_units(friends, h.earner_rank(friends))
    pay = np.full(data.p_household.size, 12_000.0)
    nothing = replace(friends, hh_private_taxed=np.zeros(n), hh_social_security=np.zeros(n))
    incomes = g.split_incomes(pay, 0 * pay, np.zeros(n), units, nothing, law.FULL)
    taxes = g.household_taxes(incomes, units, nothing, np.ones(n, dtype=np.int64), law.FULL)
    adults = np.bincount(data.p_household)
    np.testing.assert_allclose(4 * taxes.federal, alone * adults)


def test_credits_can_pay_out_more_than_the_tax() -> None:
    """A single parent of two earning $15,000.

    Below the $12,000 deduction there is $3,000 to tax: $300. Child credit: 300 against it,
    then 15% of earnings above 2,500 = 1,875 of the 3,700 left. Earned income credit: 40%.
    """
    taxes = law.yearly_taxes(law.FULL, 1, 2, 2, [15_000.0], 0.0, 0.0)
    assert taxes["federal"] == pytest.approx(-1_875 - 6_000)


# --- what companies and government pay out ---


def test_dividends_at_home() -> None:
    """$1 million with 30% owned abroad leaves $700,000, split by ownership."""
    weights, shares = np.array([10.0, 20.0]), np.array([3.0, 2.0])
    each = h.dividend_income(1e6, 0.3, shares, weights)
    assert weights @ each == pytest.approx(700_000)
    assert each[0] / each[1] == pytest.approx(1.5)


def test_corporate_tax_comes_before_dividends() -> None:
    profit = np.array([1_000.0, -200.0])
    tax = g.corporate_tax(profit, np.array([0.75, 1.0]), 0.2)
    np.testing.assert_allclose(tax, [150.0, 0.0])
    assert payouts(profit - tax, np.array([0.4, 0.4]))[0].tolist() == [340.0, 0.0]


def test_the_federal_rate_leaves_state_corporate_tax_alone() -> None:
    profit = np.array([1_000.0, -200.0])
    share, state = np.full(2, 0.5), np.full(2, 0.04)
    low, high = (g.corporate_tax(profit, share, rate, state) for rate in (0.2, 0.3))
    np.testing.assert_allclose(low, [140.0, 0.0])
    np.testing.assert_allclose(high - low, [50.0, 0.0])


def test_a_billion_shared_among_two_million_adults_is_500_each() -> None:
    adults = records.people(4)
    weights = np.full(4, 500_000.0)
    split = g.split_revenue(
        1e9, RevenueUse(equal_payment_per_adult=1.0, deficit_reduction=0.0), adults, weights
    )
    assert g.policy_payments(split, adults, weights).tolist() == [500.0] * 4


def test_payments_reach_only_the_people_they_are_for() -> None:
    people = records.people(
        4,
        status=[Status.EMPLOYED, Status.UNEMPLOYED, Status.UNEMPLOYED, Status.RETRAINING],
        laid_off=[True, True, False, True],
    )
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    uses = RevenueUse(
        displaced_worker_payment=0.25, retraining=0.5, wage_subsidy=0.25, deficit_reduction=0.0
    )
    split = g.split_revenue(800.0, uses, people, weights)
    assert g.policy_payments(split, people, weights).tolist() == [0.0, 100.0, 0.0, 100.0]
    assert split.to_firms == 200.0
    nobody = replace(people, status=np.zeros(4, dtype=np.int64))
    unspent = g.split_revenue(800.0, uses, nobody, weights)
    assert (unspent.to_displaced, unspent.to_retraining) == (0.0, 0.0)


# --- budgets ---


def pay_for(
    savings: float, credit: float, disposable: float, fixed: float, flexible: float, **owed: float
) -> tuple[HouseholdState, h.Financing]:
    before = records.households(
        1,
        2,
        savings=np.array([float(savings)]),
        **{name: np.array([value]) for name, value in owed.items()},
    )
    return h.budget(
        before,
        np.array([float(disposable)]),
        np.array([[fixed, 0.0]]),
        np.array([[0.0, flexible]]),
        np.array([float(credit)]),
        before.situations,
    )


def test_hh_2_savings_cover_a_gap() -> None:
    """Income 18,000 less tax 2,700, against 9,600 fixed and 7,500 flexible: 1,800 short."""
    now, _ = pay_for(6_400, 0, 18_000 - 2_700, 9_600, 7_500)
    assert now.savings[0] == 4_600
    assert now.spending.tolist() == [[9_600, 7_500]]


def test_hh_2_cushion() -> None:
    months = h.cushion_months(np.array([6_400.0]), np.array([9_600.0]), np.zeros(1))
    assert months[0] == pytest.approx(2.0)


def test_hh_3_savings_then_credit_then_unpaid_bills() -> None:
    now, paid = pay_for(1_000, 500, 8_000, 9_000, 1_000)
    assert (now.savings[0], paid.credit_drawn[0], paid.arrears_added[0]) == (0, 500, 500)


def test_a_surplus_is_saved_after_paying_what_is_owed() -> None:
    now, _ = pay_for(1_000, 0, 10_700, 9_000, 1_000)
    assert now.savings[0] == 1_700
    now, paid = pay_for(1_000, 500, 10_700, 9_000, 1_000, arrears=200.0, credit_used=400.0)
    assert (paid.arrears_repaid[0], paid.credit_repaid[0], now.savings[0]) == (200, 400, 1_100)


def test_flexible_spending_stops_before_bills_go_unpaid() -> None:
    """$10,000 for $9,000 of fixed costs, $600 of groceries and $800 of eating out."""
    group = np.array([HOUSING, GROCERIES, EATING_OUT])
    kept = h.within_means(
        np.array([[0.0, 600.0, 800.0]]),
        group,
        np.array([10_000.0]),
        np.array([[9_000.0, 0.0, 0.0]]),
        records.households(1, 3),
        np.zeros(1),
    )
    np.testing.assert_allclose(kept, [[0.0, 600.0, 400.0]])


def test_unpaid_bills_are_settled_before_anything_optional() -> None:
    """The same household, now owing $300 from before."""
    kept = h.within_means(
        np.array([[0.0, 600.0, 800.0]]),
        np.array([HOUSING, GROCERIES, EATING_OUT]),
        np.array([10_000.0]),
        np.array([[9_000.0, 0.0, 0.0]]),
        records.households(1, 3, arrears=np.array([300.0])),
        np.zeros(1),
    )
    np.testing.assert_allclose(kept, [[0.0, 600.0, 100.0]])


def test_hh_4_the_deepest_cut_wins() -> None:
    """Laid off with under a month of savings cuts eating out by 50%; a pay cut halves that."""
    both = np.zeros((1, len(Situation)), dtype=np.int64)
    both[0, [Situation.MAIN_EARNER_LAID_OFF, Situation.HOURS_OR_PAY_CUT]] = 1
    plan = h.combine_policies(both, np.array([0]), toy_policies())
    assert plan.cut[0, CategoryGroup.EATING_OUT] == CUTS[0] == 0.5
    assert plan.cut[0, CategoryGroup.GROCERIES] == 0.25
    assert plan.situation[0] == Situation.MAIN_EARNER_LAID_OFF


def test_hh_5_a_regular_payment_raises_spending_by_the_plans_share() -> None:
    """A quarter of the $400 goes into spending. Fixed costs stay as they were."""
    group = np.array([HOUSING, GROCERIES, EATING_OUT])
    normal = h.SpendingPlan(np.array([[900.0, 0.0, 0.0]]), np.array([[0.0, 300.0, 100.0]]))
    plan = h.HouseholdPlan(np.zeros((1, 6)), np.array([0.25]), np.array([0]), np.array([-1]))
    fixed, flexible = h.planned_spending(normal, group, plan, np.array([400.0]), np.ones(3))
    assert fixed.tolist() == [[900.0, 0.0, 0.0]]
    np.testing.assert_allclose(flexible, [[0.0, 375.0, 125.0]])


@settings(max_examples=300, deadline=None)
@given(*[st.floats(0, 1e5)] * 8)
def test_no_household_ever_creates_or_loses_money(
    savings: float,
    limit: float,
    used: float,
    arrears: float,
    income: float,
    fixed: float,
    flexible: float,
    more: float,
) -> None:
    owed = {"arrears": arrears, "credit_used": min(used, limit)}
    now, paid = pay_for(savings, limit, income, fixed, flexible, **owed)
    new_debt = paid.credit_drawn + paid.arrears_added
    repaid = paid.credit_repaid + paid.arrears_repaid
    expected = savings + income - now.spending.sum() + new_debt - repaid
    assert now.savings[0] == pytest.approx(expected[0], abs=1e-6)
    assert min(now.savings[0], now.arrears[0], now.credit_used[0]) >= 0
    assert now.credit_used[0] <= limit + 1e-9
    richer, _ = pay_for(savings, limit, income + more, fixed, flexible, **owed)
    assert richer.savings[0] >= now.savings[0] - 1e-6
    assert richer.spending.sum() >= now.spending.sum() - 1e-6


# --- in full runs ---


def test_a_run_with_every_tax_rule_matches_the_separate_calculator() -> None:
    """Follow a run and work out each household's taxes by hand, from its own people."""
    snapshot = toy_snapshot(rules=law.FULL)
    scenario = toy_scenario(horizon_quarters=8)
    params, data = toy_params(), snapshot.households
    normal = run_baseline(snapshot, scenario, params, seed=2).quarters
    setup = prepare(snapshot, scenario, params)
    filing = filing_status(data.hh_kind)
    benefits = 0.0
    for population, _ in simulate_quarters(setup, 2, normal):
        people, flows = population.before.persons, population.flows
        claims, _ = g.ui_benefits(people, people.wage * 0.8, law.FULL, 1.0)
        totals = {"federal": 0.0, "state": 0.0, "payroll": 0.0}
        for home in range(data.hh_weight.size):
            adults = np.flatnonzero(data.p_household == home)
            apart = data.hh_kind[home] == HouseholdKind.OTHER
            for number, together in enumerate([[one] for one in adults] if apart else [adults]):
                part = len(together) / len(adults)  # of income that isn't from work
                cash = [
                    4
                    * flows.pay[one]
                    * (1.0 if people.status[one] == Status.GIG_PART_TIME else 0.8)
                    for one in together
                ]
                by_hand = law.yearly_taxes(
                    law.FULL,
                    int(people.state[adults[0]]),
                    int(filing[home]),
                    int(data.hh_children[home].sum()) * (number == 0),
                    cash,
                    4 * sum(claims[one] for one in together),
                    4 * part * (flows.dividends[home] + flows.private[home]),
                    4 * part * flows.dividends[home],  # the toy's owners run their own businesses
                )
                for name, tax in by_hand.items():
                    totals[name] += data.hh_weight[home] * tax / 4
        assert data.hh_weight @ flows.federal_tax == pytest.approx(totals["federal"])
        assert data.hh_weight @ flows.state_tax == pytest.approx(totals["state"])
        assert data.hh_weight @ flows.payroll_tax == pytest.approx(totals["payroll"])
        benefits += float(flows.unemployment.sum())
    assert benefits > 0


def scenario_diff(**changes: object) -> dict[str, np.ndarray]:
    snapshot = toy_snapshot(copies=20)
    return dict(run(snapshot, toy_scenario(**changes), toy_params(), seed=1).diff)


def test_an_ai_dividend_leaves_households_with_more() -> None:
    """Pay out all of a higher corporate tax, with and without it, for the same AI."""
    tax = {"corporate_tax": {"mode": "points", "change": 0.1}}
    to_adults = {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0}
    kept = scenario_diff(policy=tax)
    paid = scenario_diff(policy=tax | {"revenue_use": to_adults})
    assert (kept["payments.total"] == 0).all()
    assert (paid["payments.total"] > 0).all()
    for name in ("income.disposable.total", "spending.total", "output.industry"):
        assert paid[name][-1].sum() > kept[name][-1].sum(), name
    poorest, richest = (paid["income.real.fifth"] - kept["income.real.fifth"])[-1][[0, 4]]
    assert poorest > 0
    starting = run_baseline(toy_snapshot(), toy_scenario(), toy_params(), 1).series
    incomes = starting["income.real.fifth"][0]
    assert poorest / incomes[0] > richest / incomes[4]


def test_first_payment_is_exactly_the_extra_tax() -> None:
    """Base-year profit x three quarters x 10 points, shared equally."""
    snapshot = toy_snapshot()
    no_ai = scenario_dict()["ai"] | {"spread": 0.0}
    policy = {
        "corporate_tax": {"mode": "points", "change": 0.1},
        "revenue_use": {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0},
    }
    result = run(snapshot, toy_scenario(ai=no_ai, policy=policy), toy_params(), seed=1)
    profit = 60_000_000 - 36_471_724 - 923_775
    assert result.scenario["payments.total"][0] == pytest.approx(0.075 * profit, abs=2)


def test_generous_benefits_help_people_out_of_work() -> None:
    usual, higher = (
        scenario_diff(policy={"unemployment_benefits": {"formula_scale": scale}})
        for scale in (1.0, 1.5)
    )
    name = "benefits.unemployment.total"
    assert higher[name].sum() > usual[name].sum()


def test_nothing_changes_in_a_run_without_changes() -> None:
    scenario = baseline_of(toy_scenario())
    result = run(toy_snapshot(), scenario, toy_params(), seed=3)
    assert all((values == 0).all() for values in result.diff.values())
