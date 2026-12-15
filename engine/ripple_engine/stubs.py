"""Temporary stand-ins for modules that don't exist yet.

Each keeps the accounts balanced and repeats the base year. They are replaced one at a time,
and this file disappears when the last one is.
"""

from dataclasses import dataclass, replace

import numpy as np

from ripple_engine.conventions import FloatArray, Status
from ripple_engine.types import HouseholdArrays, HouseholdState, PersonState


@dataclass(frozen=True)
class CompanyResponse:
    """What companies do with freed hours: nothing is freed yet, so every entry is zero."""

    layoffs: FloatArray  # workers, [I, O]
    unit_cost_change: FloatArray  # per $ of output, [I]
    investment: FloatArray  # base-year dollars by supplying industry, [I]


@dataclass(frozen=True)
class HouseholdIncome:
    """Dollars this quarter by household, [H]."""

    wages: FloatArray
    dividends: FloatArray
    taxes: FloatArray


def freed_hours(employment: FloatArray) -> FloatArray:
    """AI frees no hours, [I, O]."""
    return np.zeros_like(employment)


def company_response(freed: FloatArray) -> CompanyResponse:
    """No layoffs, cost changes or extra investment."""
    none = np.zeros(freed.shape[0])
    return CompanyResponse(np.zeros_like(freed), none, none)


def household_income(
    persons: PersonState, data: HouseholdArrays, dividends_total: float, base_spending: FloatArray
) -> HouseholdIncome:
    """Wages of people in work, a share of dividends, and tax on whatever isn't spent.

    Setting tax to income minus base-year spending repeats the base year. It is only a
    stand-in: real tax rules replace it. dividends_total: weighted national dollars.
    """
    earned = np.where(persons.status == Status.EMPLOYED, persons.wage, 0.0)
    wages = np.bincount(data.p_household, weights=earned, minlength=data.hh_weight.size)
    owned = data.hh_equity_share / float((data.hh_weight * data.hh_equity_share).sum())
    dividends = dividends_total * owned
    return HouseholdIncome(wages, dividends, wages + dividends - base_spending)


def household_budget(previous: HouseholdState, after_tax: FloatArray) -> HouseholdState:
    """Spend the same as last quarter; savings += income after tax - spending."""
    spent = previous.spending.sum(axis=1)
    return replace(previous, income=after_tax, savings=previous.savings + (after_tax - spent))


def job_market(
    persons: PersonState, layoffs: FloatArray, openings: FloatArray, stream: np.random.Generator
) -> PersonState:
    """Nobody changes job."""
    return persons
