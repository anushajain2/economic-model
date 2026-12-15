from itertools import pairwise

import numpy as np
import pytest
from ripple_engine.conventions import NO_INDEX, Status
from ripple_engine.follow import HouseholdQuarter, follow_household
from ripple_engine.run import run

from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()
SCENARIO = toy_scenario(companies={"behaviour": "lean"})


def path(household: int) -> tuple[tuple[HouseholdQuarter, ...], tuple[HouseholdQuarter, ...]]:
    found = follow_household(SNAPSHOT, SCENARIO, toy_params(), 1, household)
    assert found.household == household
    return found.baseline, found.scenario


@pytest.mark.parametrize("household", [0, 57, 199])
def test_every_dollar_in_a_households_path_is_accounted_for(household: int) -> None:
    for quarters in path(household):
        assert [one.quarter for one in quarters] == list(range(20))
        for before, now in pairwise(quarters):
            borrowed = now.credit_used + now.arrears - before.credit_used - before.arrears
            left = sum(now.income.values()) - sum(now.taxes.values()) - sum(now.spending)
            assert now.savings - before.savings == pytest.approx(left + borrowed, abs=1e-6)


def test_paths_add_up_to_the_published_totals() -> None:
    """All 200 households' savings, weighted, are the total the run reports."""
    result = run(SNAPSHOT, toy_scenario(horizon_quarters=2), toy_params(), 1)
    total = np.zeros(2)
    for household, weight in enumerate(SNAPSHOT.households.hh_weight):
        found = follow_household(
            SNAPSHOT, toy_scenario(horizon_quarters=2), toy_params(), 1, household
        )
        total += weight * np.array([one.savings for one in found.scenario])
    np.testing.assert_allclose(total, result.scenario["balances.households_savings"])


def test_a_path_shows_who_works_and_what_the_household_faces() -> None:
    working = int(np.flatnonzero(SNAPSHOT.households.p_status == Status.EMPLOYED)[0])
    household = int(SNAPSHOT.households.p_household[working])
    first = path(household)[0][0]
    assert len(first.adults) == (SNAPSHOT.households.p_household == household).sum()
    assert sum(adult.paid for adult in first.adults) == pytest.approx(first.income["wages"])
    assert all(adult.occupation != NO_INDEX for adult in first.adults if adult.paid > 0)
    assert 0 <= first.policy_row < len(SNAPSHOT.policies.type_keys)


def test_an_unknown_household_is_an_error() -> None:
    with pytest.raises(ValueError, match="there are 200"):
        follow_household(SNAPSHOT, SCENARIO, toy_params(), 1, 200)
