"""One household's path through a run, quarter by quarter."""

import numpy as np

from ripple_engine.conventions import Situation, Status
from ripple_engine.measures import Population
from ripple_engine.params import Params
from ripple_engine.run import run_baseline, simulate_quarters
from ripple_engine.scenario import Scenario, baseline_of, check_scenario
from ripple_engine.setup import prepare
from ripple_engine.types import Record, Snapshot

_INCOME = ("wages", "unemployment", "other_benefits", "payments", "dividends", "private")
_TAXES = ("federal_tax", "state_tax", "payroll_tax")


class AdultQuarter(Record):
    """One adult at the end of a quarter. Codes are places in the snapshot's own lists."""

    status: Status
    industry: int
    occupation: int
    state: int
    paid: float  # in wages this quarter, before tax
    laid_off: bool  # at any time since the start


class HouseholdQuarter(Record):
    """One household in one quarter, in dollars. Savings and debts are at the end of it.

    Invariant: savings rise by income + new debt - taxes - spending, where new debt is the
    change in credit_used and arrears.
    """

    quarter: int
    adults: tuple[AdultQuarter, ...]
    income: dict[str, float]
    taxes: dict[str, float]
    spending: tuple[float, ...]  # by category
    savings: float
    credit_used: float
    arrears: float
    situations: tuple[Situation, ...]
    policy_row: int


class HouseholdPath(Record):
    """The same household with and without the scenario's changes."""

    household: int
    baseline: tuple[HouseholdQuarter, ...]
    scenario: tuple[HouseholdQuarter, ...]


def household_quarter(population: Population, household: int, policy_row: int) -> HouseholdQuarter:
    now, flows = population.now, population.flows
    people, money = now.persons, now.households
    adults = np.flatnonzero(population.snapshot.households.p_household == household)
    return HouseholdQuarter(
        quarter=now.quarter,
        adults=tuple(
            AdultQuarter(
                status=Status(people.status[adult]),
                industry=int(people.industry[adult]),
                occupation=int(people.occupation[adult]),
                state=int(people.state[adult]),
                paid=float(flows.pay[adult]),
                laid_off=bool(people.laid_off[adult]),
            )
            for adult in adults
        ),
        income={name: float(getattr(flows, name)[household]) for name in _INCOME},
        taxes={name: float(getattr(flows, name)[household]) for name in _TAXES},
        spending=tuple(float(amount) for amount in money.spending[household]),
        savings=float(money.savings[household]),
        credit_used=float(money.credit_used[household]),
        arrears=float(money.arrears[household]),
        situations=tuple(Situation(int(i)) for i in np.flatnonzero(money.situations[household])),
        policy_row=policy_row,
    )


def follow_household(
    snapshot: Snapshot, scenario: Scenario, params: Params, seed: int, household: int
) -> HouseholdPath:
    """Run the baseline and the scenario again and keep one household's records.

    household: its place in the snapshot's household arrays.
    """
    check_scenario(scenario, snapshot.meta)
    count = snapshot.households.hh_weight.size
    if not 0 <= household < count:
        raise ValueError(f"household {household} doesn't exist: there are {count}")
    normal = run_baseline(snapshot, scenario, params, seed).quarters

    def path(one: Scenario, with_normal: bool) -> tuple[HouseholdQuarter, ...]:
        setup = prepare(snapshot, one, params)
        quarters = simulate_quarters(setup, seed, normal if with_normal else None)
        return tuple(
            household_quarter(population, household, int(outputs.household_plan.row[household]))
            for population, outputs in quarters
        )

    return HouseholdPath(
        household=household,
        baseline=path(baseline_of(scenario), False),
        scenario=path(scenario, True),
    )
