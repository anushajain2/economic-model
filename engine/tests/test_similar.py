"""Households like one that someone describes."""

from dataclasses import replace

import numpy as np
import pytest
from ripple_engine.conventions import HouseholdKind, Status
from ripple_engine.follow import follow_household
from ripple_engine.measures import weighted_median
from ripple_engine.run import run
from ripple_engine.similar import (
    Profile,
    details,
    fixed_costs,
    match,
    months_covered,
    similar_households,
)

from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot(copies=10)
DATA = SNAPSHOT.households
SCENARIO = toy_scenario(horizon_quarters=8, companies={"behaviour": "lean"})
PARAMS = toy_params(SCENARIO)
EVERYONE = similar_households(SNAPSHOT, SCENARIO, PARAMS, Profile())
RESULT = run(SNAPSHOT, SCENARIO, PARAMS, SCENARIO.uncertainty.seed)


def test_only_matching_households_are_used() -> None:
    renters = Profile(kind=HouseholdKind.SINGLE, tenure=0)
    fits, ignored = match(SNAPSHOT, renters)
    assert ignored == ()
    np.testing.assert_array_equal(fits, (DATA.hh_kind == 0) & (DATA.hh_tenure == 0))


def test_the_last_details_are_dropped_first_when_too_few_match() -> None:
    known = {name: int(values[0]) for name, values in details(SNAPSHOT).items()}
    fits, ignored = match(SNAPSHOT, Profile(**known), fewest=DATA.hh_weight.size + 1)
    assert fits.all()
    assert ignored == tuple(reversed(Profile.model_fields))
    some, dropped = match(SNAPSHOT, Profile(**known), fewest=1)
    assert some[0]
    assert dropped == ()
    _, partly = match(SNAPSHOT, Profile(kind=int(DATA.hh_kind[0]), state=99), fewest=1)
    assert partly == ("state",)


def test_everyone_together_matches_the_published_totals() -> None:
    assert EVERYONE.households == DATA.hh_weight.size
    assert EVERYONE.stands_for == pytest.approx(DATA.hh_weight.sum())
    for found, family in (
        (EVERYONE.income_change, "income.disposable.total"),
        (EVERYONE.spending_change, "spending.total"),
    ):
        np.testing.assert_allclose(
            found, RESULT.scenario[family] / RESULT.baseline[family] - 1, atol=1e-9
        )


def test_paths_are_shares_of_those_laid_off() -> None:
    people = RESULT.scenario["displaced.paths"][-1].sum()
    assert 0 < EVERYONE.laid_off_share * DATA.hh_weight.sum() <= people
    assert sum(EVERYONE.paths.values()) == pytest.approx(1)
    assert EVERYONE.paths["searching"] > 0
    nobody = toy_scenario(horizon_quarters=1, ai=SCENARIO.ai.model_dump() | {"spread": 0.0})
    quiet = similar_households(SNAPSHOT, nobody, PARAMS, Profile())
    assert quiet.paths == {}
    assert quiet.laid_off_share == 0
    assert quiet.income_change == (0.0,)


def test_laid_off_share_counts_main_earners_only() -> None:
    """Counted household by household from their own records."""
    some = toy_snapshot()
    found = similar_households(some, SCENARIO, PARAMS, Profile())
    total = 0.0
    for household, weight in enumerate(some.households.hh_weight):
        path = follow_household(some, SCENARIO, PARAMS, SCENARIO.uncertainty.seed, household)
        pay = some.households.p_wage[some.households.p_household == household]
        total += weight * path.scenario[-1].adults[int(pay.argmax())].laid_off
    assert total > 0
    assert found.laid_off_share == pytest.approx(total / some.households.hh_weight.sum())


def test_benefits_follow_the_law_of_the_state_and_the_scenario() -> None:
    home = Profile(state=0)
    usual = similar_households(SNAPSHOT, SCENARIO, PARAMS, home)
    policy = {"unemployment_benefits": {"formula_scale": 1.5, "max_weeks_scale": 2.0}}
    more = toy_scenario(horizon_quarters=1, policy=policy)
    generous = similar_households(SNAPSHOT, more, PARAMS, home)
    assert usual.benefit_weeks == SNAPSHOT.rules.ui_weeks[0]
    assert generous.benefit_weeks == 2 * usual.benefit_weeks
    assert generous.weekly_benefit == pytest.approx(1.5 * usual.weekly_benefit)
    assert SNAPSHOT.rules.ui_min[0] <= usual.weekly_benefit <= SNAPSHOT.rules.ui_max[0]


def test_budget_is_a_typical_households() -> None:
    assert EVERYONE.flexible_spending == pytest.approx(
        weighted_median(DATA.hh_flexible_budget, DATA.hh_weight) / 3
    )
    assert EVERYONE.fixed_costs == pytest.approx(
        weighted_median(fixed_costs(SNAPSHOT), DATA.hh_weight) / 3
    )
    assert EVERYONE.months_of_savings == pytest.approx(
        weighted_median(months_covered(SNAPSHOT), DATA.hh_weight)
    )


def test_rent_that_owners_only_pay_themselves_isnt_a_bill() -> None:
    rent = np.full(DATA.hh_weight.size, 30.0)
    owners = replace(SNAPSHOT, households=replace(DATA, hh_own_rent=rent))
    np.testing.assert_allclose(fixed_costs(owners), fixed_costs(SNAPSHOT) - 30)
    assert (months_covered(owners) >= months_covered(SNAPSHOT)).all()


def test_the_example_fits_the_profile() -> None:
    parents = Profile(kind=HouseholdKind.COUPLE_PARENTS)
    found = similar_households(SNAPSHOT, SCENARIO, PARAMS, parents)
    assert DATA.hh_kind[found.example] == HouseholdKind.COUPLE_PARENTS
    assert (DATA.p_status[DATA.p_household == found.example] == Status.EMPLOYED).any()
