"""Share out national totals of income from owning, saving and benefits among households.

Surveys say who receives each kind of income; the accounts say how much there is. H households.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine import government
from ripple_engine.conventions import FloatArray, Status
from ripple_engine.types import BoolArray, HouseholdArrays, IntArray

from pipeline.incomes import Benefits, OwnerPayments, Savings


def spread(total: float, by: FloatArray, weights: FloatArray, what: str) -> FloatArray:
    """total, in proportion to by, so that sum(weights x result) = total."""
    national = float(weights @ by)
    if national <= 0:
        raise ValueError(f"nobody in the survey gets {what}")
    result: FloatArray = total * by / national
    return result


@dataclass(frozen=True, eq=False)
class OwnerIncome:
    """Each household's part of what owners are paid, [H] each. Dollars are a quarter."""

    share: FloatArray  # of all that stays at home; sum(weights x share) = 1
    business_part: FloatArray  # of it, taxed as business profit
    dividend_part: FloatArray  # of it, taxed as dividends
    from_abroad: FloatArray
    abroad_business: FloatArray  # the part of from_abroad taxed as business profit
    abroad_dividends: FloatArray  # and the part taxed as dividends


def owner_income(
    dividends: FloatArray,
    business: FloatArray,
    own_business: FloatArray,
    accounts: FloatArray,
    weights: FloatArray,
    paid: OwnerPayments,
) -> OwnerIncome:
    """Each payment in proportion to what families report of the same kind.

    dividends, business: on their tax returns. own_business: the part of business income from
    businesses that people run alone, which is where income is mostly left off tax returns.
    accounts: savings in retirement accounts, whose dividends aren't taxed.
    """
    by_business = spread(1.0, business, weights, "business income")
    listed = paid.listed * spread(1.0, dividends, weights, "dividends")
    private = paid.private * by_business
    saved = (1 - paid.listed - paid.private) * spread(1.0, accounts, weights, "savings")
    each = listed + private + saved  # of every dollar of dividends
    unreported = paid.business - paid.business_taxed
    profit = paid.business_taxed * by_business + spread(
        unreported, own_business, weights, "income from their own business"
    )
    received = paid.dividends * each + profit
    at_home = float(weights @ received)

    def part(amount: FloatArray) -> FloatArray:
        return np.divide(amount, received, out=np.zeros_like(received), where=received > 0)

    return OwnerIncome(
        share=received / at_home,
        business_part=part(paid.dividends * private + paid.business_taxed * by_business),
        dividend_part=part(paid.dividends * listed),
        from_abroad=paid.received * each,
        abroad_business=paid.received * private,
        abroad_dividends=paid.received * listed,
    )


def plan_rates(
    cash: FloatArray, pay: FloatArray, saver: BoolArray, weights: FloatArray, totals: Savings
) -> tuple[FloatArray, FloatArray]:
    """(share of wages that workers save, share of pay that employers add), [H] each.

    One rate for everyone with money in a retirement account, and zero for the rest. cash,
    pay: by household, dollars a quarter.
    """

    def rate(total: float, base: FloatArray) -> FloatArray:
        earned = float(weights @ np.where(saver, base, 0.0))
        if not 0 <= total < earned:
            raise ValueError(f"{total:,.0f} a quarter saved out of pay of {earned:,.0f}")
        return np.where(saver, total / earned, 0.0)

    return rate(totals.plans_own, cash), rate(totals.plans_employer, pay)


@dataclass(frozen=True, eq=False)
class BenefitIncome:
    """Dollars a quarter, [H] each."""

    medical: FloatArray  # care that government pays for
    social_security: FloatArray
    other: FloatArray  # everything else in cash or food stamps

    @property
    def total(self) -> FloatArray:
        return self.medical + self.social_security + self.other


def benefit_income(
    adults: pd.DataFrame, home: IntArray, weights: FloatArray, benefits: Benefits
) -> BenefitIncome:
    """Split benefits among the people who get them.

    Equally: Medicare and Medicaid among people enrolled, unemployment benefits among people
    looking for work, and help for low incomes among people on Medicaid, whose limits are
    similar. In proportion to what people reported: Social Security, and the rest by the
    survey's "other income", which is where it asks about veterans' benefits.
    """
    n, weight = weights.size, weights[home]
    people = adults.assign(looking=adults["status"] == Status.UNEMPLOYED)

    def share(total: float, name: str, what: str) -> FloatArray:
        by = people[name].to_numpy(dtype=np.float64)
        each = spread(total, np.maximum(by, 0), weight, what)
        return np.bincount(home, weights=each, minlength=n).astype(np.float64)

    return BenefitIncome(
        medical=share(benefits.medicare, "medicare", "Medicare")
        + share(benefits.medicaid, "medicaid", "Medicaid"),
        social_security=share(benefits.social_security, "social_security", "Social Security"),
        other=share(benefits.unemployment, "looking", "unemployment benefits")
        + share(benefits.assistance, "medicaid", "help for low incomes")
        + share(benefits.other, "other_income", "other benefits"),
    )


def employer_care(
    adults: pd.DataFrame, home: IntArray, children: IntArray, weights: FloatArray, total: float
) -> FloatArray:
    """Care paid for by employers' insurance, the same for each person covered, [H].

    Covered: adults with insurance from an employer in homes where someone works, and the
    children who live with them.
    """
    n = weights.size
    working = np.bincount(home, weights=adults["status"] == Status.EMPLOYED, minlength=n) > 0
    insured = np.bincount(home, weights=adults["employer_insurance"], minlength=n)
    people = np.where(working & (insured > 0), insured + children, 0.0)
    return spread(total, people, weights, "insurance from an employer")


def other_means(
    data: HouseholdArrays, cash_pay: FloatArray, payouts: FloatArray, taxes: FloatArray
) -> FloatArray:
    """What lets every home pay for its base-year spending, dollars a quarter, [H].

    Income and spending come from surveys of different families, and both miss some money, so
    one home's don't match though the national totals nearly do. Homes that are short get the
    difference, and homes with money left over pay for it in proportion to what they have left.
    cash_pay: wages of people at work, [P]. payouts: what each home is paid as an owner, [H].
    taxes: what it pays, [H].
    Invariant: sum(weights x result) = 0.
    """
    income = government.usual_income(cash_pay, payouts, taxes, data)
    left = income - data.hh_housing_cost - data.hh_committed_other - data.hh_flexible_budget
    short, spare = np.maximum(-left, 0), np.maximum(left, 0)
    needed, available = float(data.hh_weight @ short), float(data.hh_weight @ spare)
    if needed == 0 or available == 0:
        return np.zeros_like(left)
    moved = min(needed, available)
    result: FloatArray = short * moved / needed - spare * moved / available
    return result
