"""Numbers worked out from household and adult records.

`MEASURES` are totals. Each can be limited to a group by setting everyone else's weight to
zero, which is how one number is split into parts. `SUMMARIES` are averages, medians and
shares, which don't add up across groups.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ripple_engine.conventions import (
    INCOME_FIFTHS,
    MIDPOINT,
    MONEY_TOLERANCE_DOLLARS,
    DisplacedPath,
    FloatArray,
    HouseholdKind,
    Status,
    weighted_total,
)
from ripple_engine.flows import HouseholdFlows
from ripple_engine.state import State
from ripple_engine.types import IntArray, PersonState, Snapshot


@dataclass(frozen=True)
class Population:
    """One quarter's households and people. Wages are paid to those in work at its start."""

    before: State
    now: State
    flows: HouseholdFlows
    snapshot: Snapshot
    weights: FloatArray  # households, [H]
    person_weight: FloatArray  # adults, [P]
    similar_pay: float  # share of old pay from which a new job counts as similar


def employment(persons: PersonState, weights: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Weighted workers by industry and occupation, [I, O]. weights: adults per record, [P]."""
    working = persons.status == Status.EMPLOYED
    total = np.zeros(shape)
    cells = (persons.industry[working], persons.occupation[working])
    np.add.at(total, cells, weights[working])
    return total


def wage_bill(persons: PersonState, weights: FloatArray, n_industries: int) -> FloatArray:
    """Weighted pay of each industry's workers before raises, dollars a quarter, [I]."""
    working = persons.status == Status.EMPLOYED
    paid = weights[working] * persons.wage[working]
    return np.bincount(persons.industry[working], weights=paid, minlength=n_industries)


# --- totals ---


def _with_status(population: Population, *wanted: Status) -> float:
    people = population.now.persons.status
    by_status = np.bincount(people, weights=population.person_weight, minlength=len(Status))
    return float(sum(by_status[status] for status in wanted))


def _wages(population: Population) -> FloatArray:
    """Wages by industry. Gig work is paid by every industry in proportion to its output."""
    persons, output = population.before.persons, population.before.economy.output
    paid = population.person_weight * population.flows.pay
    working = persons.status == Status.EMPLOYED
    regular = np.bincount(persons.industry[working], weights=paid[working], minlength=output.size)
    gig = float(paid[~working].sum())
    total: FloatArray = regular + gig * output / output.sum()
    return total


def _jobs(population: Population) -> FloatArray:
    shape = population.snapshot.labour.emp.shape
    return employment(population.now.persons, population.person_weight, shape)


def _flow(name: str) -> Callable[[Population], float]:
    return lambda p: weighted_total(p.weights, getattr(p.flows, name))


def displaced_path(population: Population) -> IntArray:
    """Where each adult is now, as a `DisplacedPath`: it only means something for people who
    were laid off, [P]."""
    persons, snapshot = population.now.persons, population.snapshot
    home = snapshot.households.hh_state[snapshot.households.p_household]
    working = persons.status == Status.EMPLOYED
    similar = persons.wage >= population.similar_pay * persons.pay_before
    path: IntArray = np.select(
        [
            persons.status == Status.RETRAINING,
            persons.status == Status.GIG_PART_TIME,
            persons.status == Status.OUT_OF_WORKFORCE,
            persons.status == Status.RETIRED,
            persons.status == Status.UNEMPLOYED,
            working & (persons.state != home),
            working & similar,
        ],
        [
            DisplacedPath.RETRAINING,
            DisplacedPath.GIG,
            DisplacedPath.LEFT_WORKFORCE,
            DisplacedPath.RETIRED,
            DisplacedPath.SEARCHING,
            DisplacedPath.MOVED,
            DisplacedPath.SIMILAR_PAY,
        ],
        DisplacedPath.LOWER_PAY,
    )
    return path


def _displaced(population: Population) -> FloatArray:
    """People laid off since the start, by where they are now, [paths]."""
    out, path = population.now.persons.laid_off, displaced_path(population)
    return np.bincount(
        path[out], weights=population.person_weight[out], minlength=len(DisplacedPath)
    )


MEASURES: Mapping[str, Callable[[Population], FloatArray | float]] = MappingProxyType(
    {
        "employment.industry": lambda p: _jobs(p).sum(axis=1),
        "employment.occupation": lambda p: _jobs(p).sum(axis=0),
        "employment.total": lambda p: _with_status(p, Status.EMPLOYED, Status.GIG_PART_TIME),
        "unemployment.total": lambda p: _with_status(p, Status.UNEMPLOYED),
        "displaced.paths": _displaced,
        "wages.industry": _wages,
        "wages.total": lambda p: float(_wages(p).sum()),
        "benefits.total": lambda p: weighted_total(
            p.weights, p.flows.unemployment + p.flows.other_benefits
        ),
        "benefits.unemployment.total": _flow("unemployment"),
        "payments.total": _flow("payments"),
        "income.private.total": _flow("private"),
        "income.own_rent.total": _flow("own_rent"),
        "income.other_means.total": _flow("other_means"),
        "payments.debt.total": _flow("debt_payments"),
        "payments.plans.total": _flow("plan_savings"),
        "dividends.households.total": _flow("dividends"),
        "taxes.federal.total": _flow("federal_tax"),
        "taxes.state.total": _flow("state_tax"),
        "taxes.payroll.total": _flow("payroll_tax"),
        "taxes.total": lambda p: weighted_total(
            p.weights, p.flows.federal_tax + p.flows.state_tax + p.flows.payroll_tax
        ),
        "income.disposable.total": lambda p: weighted_total(p.weights, p.now.households.income),
        "spending.category": lambda p: p.weights @ p.now.households.spending,
        "balances.households_savings": lambda p: weighted_total(
            p.weights, p.now.households.savings
        ),
        "balances.households_debt": lambda p: weighted_total(
            p.weights, p.now.households.credit_used
        ),
        "balances.households_arrears": lambda p: weighted_total(
            p.weights, p.now.households.arrears
        ),
    }
)


# --- averages, medians and shares ---


def weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """The smallest value with at least half of all weight at or below it; 0 for nobody."""
    if not weights.sum() > 0:
        return 0.0
    order = np.argsort(values, kind="stable")
    below = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(below, MIDPOINT * below[-1])])


def _by_group(
    values: FloatArray, weights: FloatArray, group: IntArray, n_groups: int
) -> FloatArray:
    """Weighted average in each group; 0 where a group is empty."""
    total = np.bincount(group, weights=weights * values, minlength=n_groups)
    people = np.bincount(group, weights=weights, minlength=n_groups)
    return np.divide(total, people, out=np.zeros_like(total), where=people > 0)


def _income_by_fifth(population: Population, real: bool) -> FloatArray:
    """Average income after tax by base-year income fifth. Real income is divided by the
    average price of what the household itself bought in the base year."""
    data = population.snapshot.households
    income = population.now.households.income
    if real:
        income = income / (data.hh_budget_shares @ population.now.economy.consumer_prices)
    return _by_group(income, population.weights, data.hh_income_fifth - 1, INCOME_FIFTHS)


def _savings_by_kind(population: Population) -> FloatArray:
    kind, savings = population.snapshot.households.hh_kind, population.now.households.savings
    return np.array(
        [weighted_median(savings[kind == k], population.weights[kind == k]) for k in HouseholdKind]
    )


def _pay_by_occupation(population: Population) -> FloatArray:
    persons = population.now.persons
    working = persons.status == Status.EMPLOYED
    n_occupations = population.snapshot.labour.hours.size
    return _by_group(
        persons.wage[working],
        population.person_weight[working],
        persons.occupation[working],
        n_occupations,
    )


def _duration(population: Population) -> float:
    persons = population.now.persons
    looking = persons.status == Status.UNEMPLOYED
    return weighted_median(
        persons.quarters_out[looking].astype(np.float64), population.person_weight[looking]
    )


def _in_arrears(population: Population) -> float:
    behind = population.now.households.arrears > MONEY_TOLERANCE_DOLLARS
    return float(population.weights[behind].sum() / population.weights.sum())


SUMMARIES: Mapping[str, Callable[[Population], FloatArray | float]] = MappingProxyType(
    {
        "income.disposable.fifth": lambda p: _income_by_fifth(p, real=False),
        "income.real.fifth": lambda p: _income_by_fifth(p, real=True),
        "savings.median.kind": _savings_by_kind,
        "arrears.households_share": _in_arrears,
        "wages.occupation": _pay_by_occupation,
        "unemployment.duration.median": _duration,
    }
)
