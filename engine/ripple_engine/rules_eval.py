"""Works out taxes and credits from the law, for many households at once.

Amounts are annual dollars. Dimension letters: H households, R tax rates.
"""

import numpy as np

from ripple_engine.conventions import (
    BENEFITS_COUNTED,
    MAX_EITC_CHILDREN,
    Filing,
    FloatArray,
    HouseholdKind,
)
from ripple_engine.types import IntArray, RulesArrays

# Filing status by household kind. Adults in other households file on their own, so treating
# them as one single filer overstates their tax a little.
_FILING = np.array(
    [
        {
            HouseholdKind.COUPLE: Filing.MARRIED,
            HouseholdKind.COUPLE_PARENTS: Filing.MARRIED,
            HouseholdKind.SINGLE_PARENT: Filing.HEAD,
        }.get(kind, Filing.SINGLE)
        for kind in HouseholdKind
    ]
)


def filing_status(kind: IntArray) -> IntArray:
    """`Filing` code by household, [H]."""
    status: IntArray = _FILING[kind]
    return status


def schedule_tax(income: FloatArray, starts: FloatArray, rates: FloatArray) -> FloatArray:
    """Tax = sum_r (rate_r - rate_r-1) x max(income - start_r, 0), [H].

    starts, rates: each household's own schedule, [H, R]. Each rate applies only to the income
    above its start, so more income never leaves less after tax (while rates are below 1).
    """
    steps = np.diff(rates, axis=1, prepend=0.0)
    tax: FloatArray = (steps * np.maximum(income[:, None] - starts, 0)).sum(axis=1)
    return tax


def dividend_tax(
    taxable: FloatArray, dividends: FloatArray, filing: IntArray, rules: RulesArrays
) -> FloatArray:
    """D(taxable) - D(taxable - dividends), with D the schedule for dividends, [H].

    Dividends are the top slice of taxable income, so other income decides where they start.
    """
    starts = rules.federal_dividend_start[filing]
    rates = np.broadcast_to(rules.federal_dividend_rate, starts.shape)
    below = np.maximum(taxable - dividends, 0)
    return schedule_tax(taxable, starts, rates) - schedule_tax(below, starts, rates)


def taxed_social_security(
    benefits: FloatArray, other: FloatArray, filing: IntArray, rules: RulesArrays
) -> FloatArray:
    """The part of Social Security that counts as income, [H].

    With c = other income + half of benefits: the first share of c above the lower start, plus
    from the higher start on the second share of c. Never more than each share of benefits.
    """
    low, high = rules.benefits_taxed_start[filing].T
    first, second = rules.benefits_taxed_share
    counted = other + BENEFITS_COUNTED * benefits
    lower = np.minimum(np.minimum(counted, high) - low, benefits)
    upper = np.maximum(counted - high, 0)
    total = first * np.maximum(lower, 0) + second * upper
    part: FloatArray = np.minimum(total, second * benefits)
    return part


def payroll_tax(pay: FloatArray, rules: RulesArrays) -> FloatArray:
    """Social Security up to the yearly cap, plus Medicare, both shares, by person, [P]."""
    capped = np.minimum(pay, rules.social_security_cap)
    tax: FloatArray = capped * rules.social_security_rate + pay * rules.medicare_rate
    return tax


def child_tax_credit(
    children: IntArray,
    income: FloatArray,
    earnings: FloatArray,
    tax: FloatArray,
    filing: IntArray,
    rules: RulesArrays,
) -> FloatArray:
    """Credit per child, less a share of income above the fade start, [H].

    What exceeds the tax owed is refunded only up to a limit per child and to a share of
    earnings above a floor.
    """
    fade = rules.child_credit_fade_rate * np.maximum(
        income - rules.child_credit_fade_start[filing], 0
    )
    credit = np.maximum(rules.child_credit * children - fade, 0)
    against_tax = np.minimum(credit, tax)
    earned = rules.child_credit_earnings_rate * np.maximum(
        earnings - rules.child_credit_earnings_floor, 0
    )
    limit = np.minimum(rules.child_credit_refundable * children, earned)
    total: FloatArray = against_tax + np.minimum(credit - against_tax, limit)
    return total


def earned_income_credit(
    children: IntArray,
    income: FloatArray,
    earnings: FloatArray,
    filing: IntArray,
    rules: RulesArrays,
) -> FloatArray:
    """rate x earnings up to a limit, less fade rate x income above the fade start, [H]."""
    row = np.minimum(children, MAX_EITC_CHILDREN)
    credit = rules.eitc_rate[row] * np.minimum(earnings, rules.eitc_earnings[row])
    above = np.maximum(np.maximum(income, earnings) - rules.eitc_fade_start[filing, row], 0)
    left: FloatArray = np.maximum(credit - rules.eitc_fade_rate[row] * above, 0)
    return left


def pension(monthly_pay: FloatArray, rules: RulesArrays) -> FloatArray:
    """Monthly Social Security for someone who claims as early as allowed, [P].

    rate_1 x pay up to the first bend + rate_2 x pay between bends + rate_3 x pay above, times
    the early-claim share. Uses last pay in place of average lifetime pay.
    """
    starts = np.concatenate([np.zeros(1), rules.pension_bends])
    shape = (monthly_pay.size, starts.size)
    full = schedule_tax(
        monthly_pay, np.broadcast_to(starts, shape), np.broadcast_to(rules.pension_rates, shape)
    )
    early: FloatArray = full * rules.pension_early_share
    return early
