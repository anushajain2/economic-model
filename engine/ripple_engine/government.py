"""Taxes, unemployment benefits and what policy revenue is spent on.

Dimension letters: H households, P adults, I industries. Money is dollars a quarter.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import (
    QUARTERS_PER_YEAR,
    WEEKS_PER_QUARTER,
    FloatArray,
    Status,
    Unit,
)
from ripple_engine.rules_eval import (
    child_tax_credit,
    earned_income_credit,
    filing_status,
    payroll_tax,
    schedule_tax,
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

    cash_pay: last quarterly wages and salary. Everyone entitled claims automatically.
    """
    waiting = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.RETRAINING)
    weeks = np.where(waiting, np.minimum(persons.ui_weeks_left, WEEKS_PER_QUARTER), 0)
    weekly = weekly_benefit(cash_pay / WEEKS_PER_QUARTER, persons.state, rules, scale)
    return weekly * weeks, persons.ui_weeks_left - weeks


# --- taxes ---


@dataclass(frozen=True, eq=False)
class Incomes(ArrayBundle):
    """Household income by kind. Wages leave out what employers pay on top of them."""

    cash_wages: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    unemployment: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    property: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)  # dividends, pensions, rent
    payroll_tax: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)


@dataclass(frozen=True, eq=False)
class TaxBreakdown(ArrayBundle):
    """Tax by household. Federal tax is negative where credits are paid out."""

    federal: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    state: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    payroll: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)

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
    incomes: Incomes, data: HouseholdArrays, state: IntArray, rules: RulesArrays
) -> TaxBreakdown:
    """Federal and state income tax and payroll tax, as if this quarter lasted all year, [H].

    Federal: the rate schedule on income above the standard deduction, less the child and
    earned income credits. State: its own schedule on income above its deductions, less its
    personal credit, which is never paid out. A few states deduct part of the federal tax owed,
    and some don't tax unemployment benefits. Public benefits and policy payments aren't taxed.
    Dividends are taxed like other income, which overstates tax on qualified dividends.
    """
    filing = filing_status(data.hh_kind)
    children = data.hh_children.sum(axis=1)
    earnings = incomes.cash_wages * QUARTERS_PER_YEAR
    benefits = incomes.unemployment * QUARTERS_PER_YEAR
    income = earnings + benefits + incomes.property * QUARTERS_PER_YEAR

    taxable = np.maximum(income - rules.federal_deduction[filing], 0)
    federal = schedule_tax(taxable, rules.federal_start[filing], rules.federal_rate[filing])
    federal = federal - child_tax_credit(children, income, earnings, federal, filing, rules)
    federal = federal - earned_income_credit(children, income, earnings, filing, rules)

    untaxed = np.where(rules.ui_taxed_by_state[state], 0.0, benefits)
    for_federal = np.minimum(
        rules.state_federal_share[state, filing] * np.maximum(federal, 0),
        rules.state_federal_most[state, filing],
    )
    deducted = rules.state_deduction[state, filing] + for_federal
    at_home = np.maximum(income - untaxed - deducted, 0)
    local = schedule_tax(at_home, rules.state_start[state, filing], rules.state_rate[state, filing])
    local = np.maximum(local - rules.state_credit[state, filing], 0)
    return TaxBreakdown(
        federal=federal / QUARTERS_PER_YEAR,
        state=local / QUARTERS_PER_YEAR,
        payroll=incomes.payroll_tax,
    )


def corporate_tax(profit: FloatArray, corporate_share: FloatArray, rate: float) -> FloatArray:
    """rate x corporate share x max(profit, 0), [I]. A loss pays no tax and earns no refund."""
    tax: FloatArray = rate * corporate_share * np.maximum(profit, 0)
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
