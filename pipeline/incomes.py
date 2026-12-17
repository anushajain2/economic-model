"""National totals of what owners, savers and people on benefits receive.

Amounts are dollars a quarter, from the national accounts, unless a name says otherwise.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.sources import BASE_YEAR
from pipeline.sources.fed_scf import SURVEY_YEAR

HELD_ABROAD, ALL_SHARES = "FL263064105", "FL893064105"
REPORT_YEAR = SURVEY_YEAR - 1  # families in the wealth survey report the year before
EARLIER = ("direct_dividends", "business_tax_returns", "rent", "interest")  # totals for then


@dataclass(frozen=True)
class TaxReturns:
    """Income that families had on their tax returns, from the wealth survey, for the nation."""

    business: float  # profit of businesses, partnerships and private companies, and rent
    dividends: float
    interest: float


def tax_returns(wealth: pd.DataFrame, homes: float) -> TaxReturns:
    """Averages per family times the number of homes."""

    def total(name: str) -> float:
        return homes * float(np.average(wealth[name], weights=wealth["weight"]))

    return TaxReturns(
        business=total("business_income"),
        dividends=total("dividends"),
        interest=total("interest"),
    )


@dataclass(frozen=True)
class OwnerPayments:
    """What companies and businesses pay their owners, and what owners receive from abroad.

    Dividends paid to employers' retirement plans are left out: the plans belong to the company
    sector, and people receive that money later as pensions.
    """

    dividends: float  # from companies here, straight to people here
    abroad: float  # from companies here to owners abroad
    business: float  # profit of people who own a business that isn't a company
    business_taxed: float  # the part of it that is on tax returns
    received: float  # dividends from companies abroad to people here
    # Parts of people's dividends. The rest is paid inside their own retirement accounts.
    listed: float  # on tax returns as dividends
    private: float  # from companies whose profit is on their owners' tax returns

    @property
    def paid_out(self) -> float:
        return self.dividends + self.abroad + self.business

    @property
    def foreign_share(self) -> float:
        return self.abroad / self.paid_out


def owner_payments(
    national: Mapping[str, float], earlier: Mapping[str, float], returns: TaxReturns
) -> OwnerPayments:
    """Split the accounts' dividends by who receives them and by how they are taxed.

    The accounts don't split dividends by kind of company, but families say what was on their
    tax returns. Business profit on them that the accounts don't count as rent, or as profit
    of businesses that aren't companies, came from private companies. earlier: the accounts for
    the year of those returns.
    """
    stay = national["net_dividends"] - national["dividends_abroad"]
    in_plans = national["plan_dividends"] / national["personal_dividends"]
    dividends = stay * (1 - in_plans)
    before = earlier["direct_dividends"]
    listed = returns.dividends / before
    own = earlier["business_tax_returns"] + earlier["rent"]
    private = (returns.business - own) / before
    if listed < 0 or private < 0 or listed + private > 1:
        raise ValueError(f"tax returns have {listed:.0%} and {private:.0%} of all dividends")
    return OwnerPayments(
        dividends=dividends,
        abroad=national["dividends_abroad"],
        business=national["proprietors_income"],
        business_taxed=national["business_tax_returns"],
        received=max(national["direct_dividends"] - dividends, 0.0),
        listed=listed,
        private=private,
    )


def owned_abroad(table: pd.DataFrame) -> float:
    """Share of US company shares owned abroad in the base year."""
    now = table[table["year"] == BASE_YEAR].set_index("series")["value"]
    return float(now[HELD_ABROAD] / now[ALL_SHARES])


@dataclass(frozen=True)
class Savings:
    """What people draw from savings, and what goes into retirement plans."""

    interest_and_rent: float  # paid in cash
    taxed: float  # share of interest and rent that is on tax returns
    plans_own: float  # put in by workers
    plans_employer: float  # put in by their employers


@dataclass(frozen=True)
class Benefits:
    """Government payments to people. Tax credits are left out: the tax rules pay those."""

    social_security: float
    medicare: float
    medicaid: float
    unemployment: float
    assistance: float  # food stamps and cash for people with low incomes
    other: float  # veterans' benefits, grants for students and the rest


ASSISTANCE = ("snap", "ssi", "state_ssi", "family_aid", "general_aid", "energy_aid")


def savings(
    national: Mapping[str, float], earlier: Mapping[str, float], returns: TaxReturns
) -> Savings:
    """Rent is taxed, and interest as far as it was on tax returns. The rest of it is earned
    inside retirement accounts, isn't taxed, or goes to charities."""
    on_returns = min(returns.interest / earlier["interest"], 1.0)
    paid = national["interest"] + national["rent"]
    return Savings(
        interest_and_rent=paid,
        taxed=(national["rent"] + on_returns * national["interest"]) / paid,
        plans_own=national["plans_own"],
        plans_employer=national["plans_employer"],
    )


def benefits(national: Mapping[str, float]) -> Benefits:
    named = {
        "social_security": national["social_security"],
        "medicare": national["medicare"],
        "medicaid": national["medicaid"],
        "unemployment": national["unemployment_benefits"],
        "assistance": sum(national[name] for name in ASSISTANCE),
    }
    other = national["social_benefits"] - national["tax_credits"] - sum(named.values())
    if other <= 0:
        raise ValueError("benefits by kind are more than the total")
    return Benefits(**named, other=other)


@dataclass(frozen=True)
class HouseholdTotals:
    """Everything households get besides pay, and the health care that others pay for."""

    owners: OwnerPayments
    savings: Savings
    benefits: Benefits
    employer_care: float  # paid by insurance from employers
    medicines: float  # spending on medicines and medical supplies, whoever pays
    free_banking: float  # services banks give instead of interest: income and spending at once


def household_totals(
    national: Mapping[str, float], earlier: Mapping[str, float], returns: TaxReturns
) -> HouseholdTotals:
    """earlier: the accounts for `REPORT_YEAR`, the year of the returns."""
    return HouseholdTotals(
        owners=owner_payments(national, earlier, returns),
        savings=savings(national, earlier, returns),
        benefits=benefits(national),
        employer_care=national["employer_care"],
        medicines=national["medicines"],
        free_banking=national["free_banking"],
    )
