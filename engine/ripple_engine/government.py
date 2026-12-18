"""Taxes, unemployment benefits and what policy revenue is spent on.

Dimension letters: H households, P adults, U tax units, I industries. Money is dollars a quarter.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import (
    COUPLE,
    MARRIED,
    QUARTERS_PER_YEAR,
    WEEKS_PER_QUARTER,
    Filing,
    FloatArray,
    HouseholdKind,
    Status,
    Unit,
)
from ripple_engine.rules_eval import (
    child_tax_credit,
    dividend_tax,
    earned_income_credit,
    filing_status,
    payroll_tax,
    schedule_tax,
    taxed_social_security,
)
from ripple_engine.scenario import RevenueUse
from ripple_engine.types import (
    ArrayBundle,
    BoolArray,
    HouseholdArrays,
    IntArray,
    PersonState,
    RulesArrays,
    array,
)

# --- unemployment benefits ---


def weekly_benefit(
    weekly_pay: FloatArray, state: IntArray, rules: RulesArrays, scale: float
) -> FloatArray:
    """min(max(share x weekly pay, minimum), maximum) x scale, dollars a week, [P].

    weekly_pay: wages and salary before losing the job. Someone with no past pay gets nothing.
    """
    amount = rules.ui_share[state] * weekly_pay
    capped = np.minimum(np.maximum(amount, rules.ui_min[state]), rules.ui_max[state])
    benefit: FloatArray = np.where(weekly_pay > 0, capped, 0.0) * scale
    return benefit


def benefit_weeks(state: IntArray, rules: RulesArrays, scale: float) -> IntArray:
    """Weeks of benefit for someone laid off now: the state's maximum x scale, rounded, [P]."""
    weeks: IntArray = np.rint(rules.ui_weeks[state] * scale).astype(np.int64)
    return weeks


def ui_benefits(
    persons: PersonState, cash_pay: FloatArray, rules: RulesArrays, scale: float
) -> tuple[FloatArray, IntArray]:
    """(paid, weeks left): weekly benefit x min(13, weeks left) for people out of work, [P].

    cash_pay: last quarterly wages and salary. Only people with weeks left get any: those who
    claimed when they lost their job.
    """
    waiting = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.RETRAINING)
    weeks = np.where(waiting, np.minimum(persons.ui_weeks_left, WEEKS_PER_QUARTER), 0)
    weekly = weekly_benefit(cash_pay / WEEKS_PER_QUARTER, persons.state, rules, scale)
    return weekly * weeks, persons.ui_weeks_left - weeks


# --- taxes ---


@dataclass(frozen=True, eq=False)
class TaxUnits:
    """People who file one tax return together. U units; a home has one or more."""

    person: IntArray  # unit of each adult, [P]
    home: IntArray  # home of each unit, [U]
    filing: IntArray  # `Filing` code, [U]
    children: IntArray  # [U]
    part: FloatArray  # share of its home's adults, [U]


def tax_units(data: HouseholdArrays, rank: IntArray) -> TaxUnits:
    """One unit for each home, except homes with adults besides a couple or a single person.

    There, married adults file in pairs, in the order they are listed, and everyone else files
    alone. Children belong to the main earner's unit. rank: 0 for each home's main earner, [P].
    """
    home = data.p_household
    shared = data.hh_kind[home] == HouseholdKind.OTHER
    married = shared & (data.p_marital == MARRIED)
    order = np.lexsort((np.arange(home.size), ~married, home))
    place = np.empty_like(order)
    start = np.searchsorted(home[order], home[order], side="left")
    place[order] = np.arange(home.size) - start  # married adults of each home come first
    number_married = np.bincount(home, weights=married, minlength=data.hh_kind.size)[home]
    in_pairs = number_married // COUPLE * COUPLE
    paired = married & (place < in_pairs)
    number = np.where(shared, np.where(paired, place // COUPLE, place), 0)
    _, unit = np.unique(np.stack([home, number]), axis=1, return_inverse=True)
    unit = unit.reshape(-1).astype(np.int64)

    n_units = int(unit.max()) + 1
    homes, filing = np.zeros(n_units, dtype=np.int64), np.zeros(n_units, dtype=np.int64)
    homes[unit] = home
    alone = filing_status(data.hh_kind)
    filing[unit] = np.where(shared, np.where(paired, Filing.MARRIED, Filing.SINGLE), alone[home])
    children = np.zeros(n_units, dtype=np.int64)
    main = rank == 0
    children[unit[main]] = data.hh_children.sum(axis=1)[home[main]]
    parent = (children > 0) & (filing == Filing.SINGLE)
    adults = np.bincount(home, minlength=data.hh_kind.size)
    return TaxUnits(
        person=unit,
        home=homes,
        filing=np.where(parent, int(Filing.HEAD), filing),
        children=children,
        part=np.bincount(unit, minlength=n_units) / adults[homes],
    )


@dataclass(frozen=True, eq=False)
class Incomes(ArrayBundle):
    """Taxable income by kind, [U]. Wages leave out what employers pay on top of them, and what
    people put into retirement plans."""

    cash_wages: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)
    unemployment: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)
    property: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)  # profit, pensions, rent
    business: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)  # the profit in property
    dividends: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)  # on top of property
    social_security: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)
    payroll_tax: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)


@dataclass(frozen=True, eq=False)
class TaxBreakdown(ArrayBundle):
    """Tax by home, or by tax unit. Federal tax is negative where credits are paid out."""

    federal: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)
    state: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)
    payroll: FloatArray = array("U", unit=Unit.DOLLARS_PER_QUARTER)

    @property
    def total(self) -> FloatArray:
        return self.federal + self.state + self.payroll


def household_payroll_tax(
    cash_pay: FloatArray, household: IntArray, n_households: int, rules: RulesArrays
) -> FloatArray:
    """Payroll tax a quarter, worked out person by person and added up by household, [H]."""
    by_person = payroll_tax(cash_pay * QUARTERS_PER_YEAR, rules) / QUARTERS_PER_YEAR
    return np.bincount(household, weights=by_person, minlength=n_households)


def household_taxes(
    incomes: Incomes, units: TaxUnits, data: HouseholdArrays, state: IntArray, rules: RulesArrays
) -> TaxBreakdown:
    """Taxes of every home, adding up its tax units, [H].

    incomes: by unit. state: where each home pays, [H].
    """
    n = data.hh_kind.size
    taxes = income_taxes(incomes, units.filing, units.children, state[units.home], rules)

    def by_home(values: FloatArray) -> FloatArray:
        return np.bincount(units.home, weights=values, minlength=n).astype(np.float64)

    return TaxBreakdown(by_home(taxes.federal), by_home(taxes.state), by_home(taxes.payroll))


def split_incomes(
    cash_pay: FloatArray,
    unemployment: FloatArray,
    payouts: FloatArray,
    units: TaxUnits,
    data: HouseholdArrays,
    rules: RulesArrays,
) -> Incomes:
    """What each tax unit has to declare, [U].

    cash_pay, unemployment: by person. payouts: what each home gets as an owner. Income that
    isn't from work is split equally among the adults of a home.
    """
    n = units.home.size

    def by_unit(values: FloatArray) -> FloatArray:
        return np.bincount(units.person, weights=values, minlength=n).astype(np.float64)

    def shared(values: FloatArray) -> FloatArray:
        part: FloatArray = values[units.home] * units.part
        return part

    profit = data.hh_business_part * payouts
    return Incomes(
        cash_wages=by_unit(cash_pay) * (1 - data.hh_plan_own[units.home]),
        unemployment=by_unit(unemployment),
        property=shared(profit + data.hh_private_taxed),
        business=shared(profit),
        dividends=shared(data.hh_dividend_part * payouts + data.hh_private_dividends),
        social_security=shared(data.hh_social_security),
        payroll_tax=household_payroll_tax(cash_pay, units.person, n, rules),
    )


def income_taxes(
    incomes: Incomes, filing: IntArray, children: IntArray, state: IntArray, rules: RulesArrays
) -> TaxBreakdown:
    """Federal and state income tax and payroll tax, as if this quarter lasted all year, [U].

    Federal: the rate schedule on income above the standard deduction, less the child and
    earned income credits. Dividends have their own lower rates, part of business profit is
    deducted, and Social Security counts in part, for people with enough other income.
    State: its own schedule on income above its deductions, less its personal credit, which is
    never paid out. A few states deduct part of the federal tax owed, and some don't tax
    unemployment benefits. Social Security is left out, as in most states. Other benefits and
    policy payments aren't taxed. Profits from selling shares and homes aren't counted at all.
    """
    earnings = incomes.cash_wages * QUARTERS_PER_YEAR
    benefits = incomes.unemployment * QUARTERS_PER_YEAR
    dividends = incomes.dividends * QUARTERS_PER_YEAR
    other = earnings + benefits + incomes.property * QUARTERS_PER_YEAR + dividends
    income = other + taxed_social_security(
        incomes.social_security * QUARTERS_PER_YEAR, other, filing, rules
    )

    taxable = np.maximum(income - rules.federal_deduction[filing], 0)
    profit = np.minimum(incomes.business * QUARTERS_PER_YEAR, np.maximum(taxable - dividends, 0))
    taxable = taxable - rules.business_deduction * profit
    like_pay = np.maximum(taxable - dividends, 0)
    federal = schedule_tax(like_pay, rules.federal_start[filing], rules.federal_rate[filing])
    federal = federal + dividend_tax(taxable, dividends, filing, rules)
    federal = federal - child_tax_credit(children, income, earnings, federal, filing, rules)
    federal = federal - earned_income_credit(children, income, earnings, filing, rules)

    untaxed = np.where(rules.ui_taxed_by_state[state], 0.0, benefits)
    for_federal = np.minimum(
        rules.state_federal_share[state, filing] * np.maximum(federal, 0),
        rules.state_federal_most[state, filing],
    )
    deducted = rules.state_deduction[state, filing] + for_federal
    at_home = np.maximum(other - untaxed - deducted, 0)
    local = schedule_tax(at_home, rules.state_start[state, filing], rules.state_rate[state, filing])
    local = np.maximum(local - rules.state_credit[state, filing], 0)
    return TaxBreakdown(
        federal=federal / QUARTERS_PER_YEAR,
        state=local / QUARTERS_PER_YEAR,
        payroll=incomes.payroll_tax,
    )


def corporate_tax(
    profit: FloatArray, corporate_share: FloatArray, rate: float, state: FloatArray | float = 0.0
) -> FloatArray:
    """(rate x corporate share + state) x max(profit, 0), [I].

    rate: the federal rate. state: state and local tax per dollar of profit, which the federal
    rate doesn't change. A loss pays no tax and earns no refund.
    """
    tax: FloatArray = (rate * corporate_share + state) * np.maximum(profit, 0)
    return tax


# --- what policy revenue pays for ---


@dataclass(frozen=True)
class RevenueSplit:
    """Where this quarter's policy revenue goes, in weighted national dollars.

    Money meant for a group with nobody in it stays with the government.
    """

    to_adults: float
    to_displaced: float
    to_retraining: float
    to_firms: float


def split_revenue(
    revenue: float, shares: RevenueUse, persons: PersonState, weights: FloatArray
) -> RevenueSplit:
    """Revenue x each use's share. What isn't spent reduces the deficit."""
    displaced = bool((weights[displaced_people(persons)] > 0).any())
    training = bool((weights[persons.status == Status.RETRAINING] > 0).any())
    return RevenueSplit(
        to_adults=revenue * shares.equal_payment_per_adult,
        to_displaced=revenue * shares.displaced_worker_payment * displaced,
        to_retraining=revenue * shares.retraining * training,
        to_firms=revenue * shares.wage_subsidy,
    )


def displaced_people(persons: PersonState) -> BoolArray:
    """Adults who were laid off and are still looking for work, [P]."""
    waiting: BoolArray = persons.laid_off & (persons.status == Status.UNEMPLOYED)
    return waiting


def policy_payments(split: RevenueSplit, persons: PersonState, weights: FloatArray) -> FloatArray:
    """Payment to each adult: each pot divided equally among the adults it is for, [P].

    weights: real adults per record. Invariant: sum(weight x payment) equals the pots.
    """
    everyone = np.ones(weights.size, dtype=np.bool_)
    paid = np.zeros(weights.size)
    for pot, group in (
        (split.to_adults, everyone),
        (split.to_displaced, displaced_people(persons)),
        (split.to_retraining, persons.status == Status.RETRAINING),
    ):
        if pot > 0:
            paid += np.where(group, pot / float(weights[group].sum()), 0.0)
    return paid


def starting_benefits(
    cash_pay: FloatArray, data: HouseholdArrays, rules: RulesArrays
) -> FloatArray:
    """Unemployment benefit in the first quarter under the law as it is, from the claims running
    at the start, [P]. cash_pay: wages of everyone's last job, as in `ui_benefits`."""
    weeks = np.where(
        data.p_status == Status.UNEMPLOYED, np.minimum(data.p_ui_weeks, WEEKS_PER_QUARTER), 0
    )
    weekly = weekly_benefit(cash_pay / WEEKS_PER_QUARTER, data.hh_state[data.p_household], rules, 1)
    paid: FloatArray = weekly * weeks
    return paid


def usual_taxes(
    cash_pay: FloatArray,
    payouts: FloatArray,
    units: TaxUnits,
    data: HouseholdArrays,
    rules: RulesArrays,
) -> TaxBreakdown:
    """Every home's base-year taxes, [H].

    cash_pay: wages of people at work, [P]. payouts: what each home is paid as an owner, [H].
    """
    cash = cash_pay * (data.p_status == Status.EMPLOYED)
    benefit = starting_benefits(cash_pay, data, rules)
    incomes = split_incomes(cash, benefit, payouts, units, data, rules)
    return household_taxes(incomes, units, data, data.hh_state, rules)


def usual_income(
    cash_pay: FloatArray,
    payouts: FloatArray,
    taxes: FloatArray,
    data: HouseholdArrays,
    rules: RulesArrays,
) -> FloatArray:
    """Every home's base-year income after taxes, debts and plan savings, [H].

    Leaves out money from other sources. cash_pay, payouts: as in `usual_taxes`.
    """

    def by_home(values: FloatArray) -> FloatArray:
        n = data.hh_weight.size
        at_work = values * (data.p_status == Status.EMPLOYED)
        return np.bincount(data.p_household, weights=at_work, minlength=n).astype(np.float64)

    pay = by_home(data.p_wage)
    plans = data.hh_plan_own * by_home(cash_pay) + data.hh_plan_employer * pay
    paid = starting_benefits(cash_pay, data, rules)
    benefit = np.bincount(data.p_household, weights=paid, minlength=pay.size).astype(np.float64)
    received = pay + payouts + data.hh_public_income + data.hh_private_income + data.hh_own_rent
    received = received + benefit
    result: FloatArray = received - taxes - plans - data.hh_min_debt_payment
    return result
