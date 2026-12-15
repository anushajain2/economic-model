"""A smaller population gives nearly the same answers."""

from dataclasses import replace

import numpy as np
import pytest
from ripple_engine.conventions import Status
from ripple_engine.run import run
from ripple_engine.subsample import subsample, systematic

from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot


def test_even_steps_along_the_weights() -> None:
    weights = np.array([1.0, 3.0, 4.0, 0.0])
    assert systematic(weights, np.arange(4), 4).tolist() == [1, 1, 2, 0]
    assert systematic(weights, np.array([2, 1, 0, 3]), 8).tolist() == [1, 3, 4, 0]
    # Halfway along a single step: the one that holds the middle.
    assert systematic(weights, np.arange(4), 1).tolist() == [0, 1, 0, 0]


def test_people_stay_with_their_households() -> None:
    whole = toy_snapshot(copies=40)
    data = whole.households
    # Mark every person and household with its own number, to follow them.
    marks = np.arange(data.p_age.size)
    savings = np.arange(data.hh_weight.size) + 0.5
    whole = replace(whole, households=replace(data, p_age=marks, hh_liquid_savings=savings))
    small = subsample(whole, 60)
    kept = small.households
    assert kept.hh_weight.size <= 60
    assert kept.hh_weight.sum() == pytest.approx(data.hh_weight.sum())
    assert small.meta.n_persons == kept.p_household.size
    assert np.unique(kept.p_household).size == kept.hh_weight.size
    came_from = (kept.hh_liquid_savings - 0.5).astype(int)
    np.testing.assert_array_equal(came_from[kept.p_household], data.p_household[kept.p_age])
    np.testing.assert_array_equal(
        np.bincount(kept.p_household), np.bincount(data.p_household)[came_from]
    )
    np.testing.assert_array_equal(kept.p_wage, data.p_wage[kept.p_age])
    assert subsample(whole, 10**6) is whole


def test_each_kind_of_worker_keeps_its_share() -> None:
    whole = toy_snapshot(copies=40)
    small = subsample(whole, 200)

    def jobs(snapshot: object) -> np.ndarray:
        data = snapshot.households  # type: ignore[attr-defined]
        working = data.p_status == Status.EMPLOYED
        weight = data.hh_weight[data.p_household][working]
        return np.bincount(data.p_industry[working], weights=weight, minlength=3)

    np.testing.assert_allclose(jobs(small), jobs(whole), rtol=0.03)


def test_headline_numbers_stay_close() -> None:
    scenario = toy_scenario(horizon_quarters=8)
    params = toy_params(scenario)
    whole = toy_snapshot(copies=400)
    small = subsample(whole, 1_500)
    assert small.households.hh_weight.size < whole.households.hh_weight.size / 2
    full, part = (run(one, scenario, params, 1).scenario for one in (whole, small))
    for name in ("employment.total", "income.disposable.total", "output.industry", "wages.total"):
        np.testing.assert_allclose(part[name][-1], full[name][-1], rtol=0.03)
