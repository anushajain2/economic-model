"""Totals over households and people.

Each can be limited to a group by setting everyone else's weight to zero, which is how one
number is split into parts.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ripple_engine.conventions import FloatArray, Status, weighted_total
from ripple_engine.state import State
from ripple_engine.types import PersonState


@dataclass(frozen=True)
class Population:
    """One quarter's households and people. Wages are paid to those in work at its start."""

    before: State
    now: State
    weights: FloatArray  # households, [H]
    person_weight: FloatArray  # adults, [P]


def employment(persons: PersonState, weights: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Weighted workers by industry and occupation, [I, O]. weights: adults per record, [P]."""
    working = persons.status == Status.EMPLOYED
    total = np.zeros(shape)
    cells = (persons.industry[working], persons.occupation[working])
    np.add.at(total, cells, weights[working])
    return total


def wage_bill(persons: PersonState, weights: FloatArray, n_industries: int) -> FloatArray:
    """Weighted wages paid by each industry, dollars a quarter, [I]."""
    working = persons.status == Status.EMPLOYED
    paid = weights[working] * persons.wage[working]
    return np.bincount(persons.industry[working], weights=paid, minlength=n_industries)


def _with_status(population: Population, *wanted: Status) -> float:
    people = population.now.persons.status
    by_status = np.bincount(people, weights=population.person_weight, minlength=len(Status))
    return float(sum(by_status[status] for status in wanted))


def _wages(population: Population) -> FloatArray:
    n_industries = population.before.economy.output.size
    return wage_bill(population.before.persons, population.person_weight, n_industries)


def _jobs(population: Population) -> FloatArray:
    shape = population.now.economy.labour_coef.shape
    return employment(population.now.persons, population.person_weight, shape).sum(axis=1)


MEASURES: Mapping[str, Callable[[Population], FloatArray | float]] = MappingProxyType(
    {
        "employment.industry": _jobs,
        "employment.total": lambda p: _with_status(p, Status.EMPLOYED, Status.GIG_PART_TIME),
        "unemployment.total": lambda p: _with_status(p, Status.UNEMPLOYED),
        "wages.industry": _wages,
        "wages.total": lambda p: float(_wages(p).sum()),
        "income.disposable.total": lambda p: weighted_total(p.weights, p.now.households.income),
        "spending.category": lambda p: p.weights @ p.now.households.spending,
        "balances.households_savings": lambda p: weighted_total(
            p.weights, p.now.households.savings
        ),
    }
)
