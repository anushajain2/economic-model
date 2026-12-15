"""Temporary stand-ins for modules that don't exist yet.

Each keeps the accounts balanced and repeats the base year. They are replaced one at a time,
and this file disappears when the last one is.
"""

from dataclasses import dataclass, replace

import numpy as np

from ripple_engine.conventions import FloatArray, Status
from ripple_engine.types import HouseholdArrays, HouseholdState, IntArray, PersonState


@dataclass(frozen=True)
class CompanyResponse:
    """What companies do with freed hours. For now they do nothing, so every entry is zero."""

    layoffs: FloatArray  # workers, [I, O]
    unit_cost_change: FloatArray  # per $ of output, [I]
    investment: FloatArray  # base-year dollars by supplying industry, [I]


@dataclass(frozen=True)
class HouseholdIncome:
    """Dollars this quarter by household, [H]."""

    wages: FloatArray
    dividends: FloatArray
    taxes: FloatArray


def company_response(freed: FloatArray) -> CompanyResponse:
    """No layoffs, cost changes or extra investment. freed: hours AI does, [I, O]."""
    none = np.zeros(freed.shape[0])
    return CompanyResponse(np.zeros_like(freed), none, none)


def household_income(
    persons: PersonState, data: HouseholdArrays, dividends_total: float, base_dividends: float
) -> HouseholdIncome:
    """Wages of people in work, a share of dividends, and the same tax as in the base year.

    Base-year tax is whatever base-year income wasn't spent, so the base year repeats itself.
    It is only a stand-in: real tax rules replace it. Dividends are weighted national dollars.
    """
    owned = data.hh_equity_share / float((data.hh_weight * data.hh_equity_share).sum())
    spent = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    taxes = _wages(data, data.p_status, data.p_wage) + base_dividends * owned - spent
    wages = _wages(data, persons.status, persons.wage)
    return HouseholdIncome(wages, dividends_total * owned, taxes)


def _wages(data: HouseholdArrays, status: IntArray, wage: FloatArray) -> FloatArray:
    earned = np.where(status == Status.EMPLOYED, wage, 0.0)
    return np.bincount(data.p_household, weights=earned, minlength=data.hh_weight.size)


def household_budget(previous: HouseholdState, after_tax: FloatArray) -> HouseholdState:
    """Spend the same as last quarter; savings += income after tax - spending."""
    spent = previous.spending.sum(axis=1)
    return replace(previous, income=after_tax, savings=previous.savings + (after_tax - spent))


def job_market(
    persons: PersonState, layoffs: FloatArray, openings: FloatArray, stream: np.random.Generator
) -> PersonState:
    """Nobody changes job."""
    return persons
