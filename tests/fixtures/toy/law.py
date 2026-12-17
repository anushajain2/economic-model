"""Invented tax and benefit rules, and a plain calculator to check the engine's against.

None of these amounts come from real law. `SIMPLE` only taxes pay, so the toy books can be worked
out by hand. `FULL` uses every rule the engine knows. The calculator is written separately from
the engine, one household at a time.
"""

from typing import Any

import numpy as np
from ripple_engine.types import RulesArrays

NONE, STATES = np.zeros, 2
NO_TAX_START = 1e9

PAYROLL_RATE = 0.125  # with 80% of pay in cash, 10% of all pay
CASH_SHARE = 0.8

_COMMON: dict[str, Any] = {
    "price_parities": np.ones((2, 3)),
    "min_wage": np.array([7.0, 15.0]),
    "ui_share": np.array([0.5, 0.6]),
    "ui_min": np.array([50.0, 40.0]),
    "ui_max": np.array([500.0, 450.0]),
    "ui_weeks": np.array([26, 20]),
    "pension_age": np.array(62),
    "pension_bends": np.array([1000.0, 5000.0]),
    "pension_rates": np.array([0.9, 0.3, 0.15]),
    "pension_early_share": np.array(0.7),
}

_NO_EXTRAS: dict[str, Any] = {
    name: np.zeros((2, 3)) for name in ("state_credit", "state_federal_share", "state_federal_most")
}

SIMPLE = RulesArrays(
    **_COMMON,
    ui_taxed_by_state=np.array([False, False]),
    federal_start=np.tile([0.0, NO_TAX_START], (3, 1)),
    federal_rate=np.zeros((3, 2)),
    federal_deduction=np.zeros(3),
    federal_dividend_start=np.tile([0.0, NO_TAX_START, NO_TAX_START], (3, 1)),
    federal_dividend_rate=np.zeros(3),
    business_deduction=np.array(0.0),
    benefits_taxed_start=np.full((3, 2), NO_TAX_START),
    benefits_taxed_share=np.zeros(2),
    state_start=np.tile([0.0, NO_TAX_START], (2, 3, 1)),
    state_rate=np.zeros((2, 3, 2)),
    state_deduction=np.zeros((2, 3)),
    **_NO_EXTRAS,
    social_security_rate=np.array(0.0),
    social_security_cap=np.array(NO_TAX_START),
    medicare_rate=np.array(PAYROLL_RATE),
    child_credit=np.array(0.0),
    child_credit_refundable=np.array(0.0),
    child_credit_earnings_floor=np.array(0.0),
    child_credit_earnings_rate=np.array(0.0),
    child_credit_fade_start=np.zeros(3),
    child_credit_fade_rate=np.array(0.0),
    eitc_rate=np.zeros(4),
    eitc_earnings=np.zeros(4),
    eitc_fade_start=np.zeros((3, 4)),
    eitc_fade_rate=np.zeros(4),
)

FULL = RulesArrays(
    **_COMMON,
    ui_taxed_by_state=np.array([True, False]),
    federal_start=np.array([[0.0, 10_000.0], [0.0, 20_000.0], [0.0, 15_000.0]]),
    federal_rate=np.tile([0.1, 0.2], (3, 1)),
    federal_deduction=np.array([8_000.0, 16_000.0, 12_000.0]),
    federal_dividend_start=np.array(
        [[0.0, 12_000.0, 90_000.0], [0.0, 24_000.0, 150_000.0], [0.0, 18_000.0, 120_000.0]]
    ),
    federal_dividend_rate=np.array([0.0, 0.08, 0.15]),
    business_deduction=np.array(0.25),
    benefits_taxed_start=np.array([[6_000.0, 9_000.0], [8_000.0, 12_000.0], [6_000.0, 9_000.0]]),
    benefits_taxed_share=np.array([0.5, 0.8]),
    state_start=np.tile([0.0, 30_000.0], (2, 3, 1)),
    state_rate=np.stack([np.tile([0.03, 0.05], (3, 1)), np.tile([0.0, 0.08], (3, 1))]),
    state_deduction=np.array([[2_000.0, 4_000.0, 3_000.0], [5_000.0, 10_000.0, 7_000.0]]),
    **_NO_EXTRAS,
    social_security_rate=np.array(0.12),
    social_security_cap=np.array(60_000.0),
    medicare_rate=np.array(0.03),
    child_credit=np.array(2_000.0),
    child_credit_refundable=np.array(1_500.0),
    child_credit_earnings_floor=np.array(2_500.0),
    child_credit_earnings_rate=np.array(0.15),
    child_credit_fade_start=np.array([100_000.0, 150_000.0, 100_000.0]),
    child_credit_fade_rate=np.array(0.05),
    eitc_rate=np.array([0.08, 0.3, 0.4, 0.45]),
    eitc_earnings=np.array([8_000.0, 12_000.0, 16_000.0, 16_000.0]),
    eitc_fade_start=np.array([[10_000.0] + [22_000.0] * 3, [17_000.0] + [29_000.0] * 3] * 2)[:3],
    eitc_fade_rate=np.array([0.08, 0.16, 0.2, 0.2]),
)


def _schedule(income: float, starts: Any, rates: Any) -> float:
    """Walk up the brackets, taxing the slice of income inside each."""
    tax, tops = 0.0, [*starts[1:], float("inf")]
    for start, top, rate in zip(starts, tops, rates, strict=True):
        if income > start:
            tax += (min(income, top) - start) * rate
    return tax


def _taxed_benefits(law: RulesArrays, filing: int, other: float, benefits: float) -> float:
    """Social Security that counts as income: nothing for people with little besides it."""
    low, high = (float(one) for one in law.benefits_taxed_start[filing])
    first, second = (float(one) for one in law.benefits_taxed_share)
    counted = other + benefits / 2
    if counted <= low:
        return 0.0
    lower = min(first * benefits, first * (counted - low))
    if counted <= high:
        return lower
    return min(second * (counted - high) + min(lower, first * (high - low)), second * benefits)


def yearly_taxes(
    law: RulesArrays,
    state: int,
    filing: int,
    children: int,
    pay: list[float],
    unemployment: float,
    property_income: float,
    business: float = 0.0,
    dividends: float = 0.0,
    social_security: float = 0.0,
) -> dict[str, float]:
    """Federal, state and payroll tax for one household, in dollars a year.

    business: the part of property income that is profit from a business. Dividends and Social
    Security come on top of property income.
    """
    earned = sum(pay)
    before_benefits = earned + unemployment + property_income + dividends
    income = before_benefits + _taxed_benefits(law, filing, before_benefits, social_security)

    taxable = max(income - float(law.federal_deduction[filing]), 0.0)
    part = float(law.business_deduction)
    taxable -= min(part * business, part * max(taxable - dividends, 0.0))
    # Dividends are the top slice of income, taxed by their own schedule.
    like_pay = max(taxable - dividends, 0.0)
    owed = _schedule(like_pay, law.federal_start[filing], law.federal_rate[filing])
    starts, rates = law.federal_dividend_start[filing], law.federal_dividend_rate
    owed += _schedule(taxable, starts, rates) - _schedule(like_pay, starts, rates)

    over = max(income - float(law.child_credit_fade_start[filing]), 0.0)
    credit = max(float(law.child_credit) * children - float(law.child_credit_fade_rate) * over, 0.0)
    used = min(credit, owed)
    above_floor = max(earned - float(law.child_credit_earnings_floor), 0.0)
    refund = min(
        credit - used,
        float(law.child_credit_refundable) * children,
        float(law.child_credit_earnings_rate) * above_floor,
    )

    row = min(children, 3)
    eitc = float(law.eitc_rate[row]) * min(earned, float(law.eitc_earnings[row]))
    if max(income, earned) > law.eitc_fade_start[filing, row]:
        past = max(income, earned) - float(law.eitc_fade_start[filing, row])
        eitc = max(eitc - float(law.eitc_fade_rate[row]) * past, 0.0)

    here = before_benefits - (0.0 if law.ui_taxed_by_state[state] else unemployment)
    federal = owed - used - refund - eitc
    part = float(law.state_federal_share[state, filing]) * max(federal, 0.0)
    part = min(part, float(law.state_federal_most[state, filing]))
    local = _schedule(
        max(here - float(law.state_deduction[state, filing]) - part, 0.0),
        law.state_start[state, filing],
        law.state_rate[state, filing],
    )
    payroll = sum(
        min(one, float(law.social_security_cap)) * float(law.social_security_rate)
        + one * float(law.medicare_rate)
        for one in pay
    )
    local = max(local - float(law.state_credit[state, filing]), 0.0)
    return {"federal": federal, "state": local, "payroll": payroll}
