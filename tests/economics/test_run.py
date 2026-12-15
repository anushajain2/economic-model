"""Rules that must hold for any scenario, run end to end on the toy economy.

Money and people are checked inside every run, every quarter: a run that finishes passed.
"""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine.run import run, run_baseline
from ripple_engine.scenario import Scenario
from ripple_engine.state import base_year
from ripple_engine.types import RunResult, Series

from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

pytestmark = pytest.mark.economics

SNAPSHOT = toy_snapshot()
share = st.floats(0.0, 1.0)


def run_toy(scenario: Scenario, seed: int = 1, size: float = 1.0) -> RunResult:
    snapshot = SNAPSHOT if size == 1.0 else toy_snapshot(size)
    return run(snapshot, scenario, toy_params(scenario), seed)


def same(first: Series, second: Series) -> bool:
    return list(first) == list(second) and all(
        first[name].tobytes() == second[name].tobytes() for name in first
    )


@st.composite
def policies(draw: st.DrawFn) -> dict[str, Any]:
    returned = draw(share)
    return {
        "corporate_tax": {"mode": "points", "change": draw(st.floats(0.0, 0.2))},
        "ai_usage_tax": draw(share),
        "revenue_use": {
            "equal_payment_per_adult": returned,
            "deficit_reduction": 1.0 - returned,
        },
        "unemployment_benefits": {"formula_scale": draw(st.floats(0.5, 2.0))},
    }


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    ai = scenario_dict()["ai"] | {
        "evidence": draw(st.sampled_from(["tested_only", "tested_and_reasoned"])),
        "spread": draw(share),
        "years_to_peak": draw(st.floats(1.0, 10.0)),
        "ai_cost_scale": draw(st.floats(0.5, 2.0)),
        "overrides": draw(
            st.sampled_from([[], [{"occupation": "Clerks", "spread": 1.0, "years_to_peak": 2}]])
        ),
    }
    behaviour = draw(st.sampled_from(["lean", "reasoned_default", "grow"]))
    return toy_scenario(ai=ai, companies={"behaviour": behaviour}, policy=draw(policies()))


BASELINE = run_toy(toy_scenario()).baseline


@settings(max_examples=100, deadline=None)
@given(scenarios())
def test_the_baseline_never_depends_on_the_scenario(scenario: Scenario) -> None:
    assert same(run_toy(scenario).baseline, BASELINE)


@settings(max_examples=50, deadline=None)
@given(st.floats(1.0, 10.0), st.floats(0.5, 2.0), st.integers(0, 2**32))
def test_no_change_makes_no_difference(years: float, scale: float, seed: int) -> None:
    ai = scenario_dict()["ai"] | {"spread": 0.0, "years_to_peak": years, "ai_cost_scale": scale}
    result = run_toy(toy_scenario(ai=ai), seed)
    assert all((value == 0).all() for value in result.diff.values())


def test_the_same_seed_gives_identical_results() -> None:
    first, second = run_toy(toy_scenario(), seed=5), run_toy(toy_scenario(), seed=5)
    assert same(first.scenario, second.scenario)


def test_the_baseline_stays_at_the_base_year() -> None:
    """People lose, leave and find jobs, so there are enough of them here for luck to even out."""
    many = toy_snapshot(copies=200)
    baseline = run_baseline(many, toy_scenario(), toy_params(), seed=1).series
    base_values = {
        "employment.total": SNAPSHOT.labour.emp.sum(),
        "output.industry": base_year(SNAPSHOT).output,
        "prices.industry": 1.0,
        "prices.category": 1.0,
    }
    for name, expected in base_values.items():
        values = baseline[name]
        assert values.shape[0] == 20
        np.testing.assert_allclose(values, np.broadcast_to(expected, values.shape), rtol=1e-3)


PER_PERSON = (  # everything else is a national total
    "adoption.industry",
    "arrears.households_share",
    "exposure.occupation",
    "imports.share.industry",
    "income.disposable.fifth",
    "income.real.fifth",
    "price_cut_share.industry",
    "prices.ai",
    "prices.category",
    "prices.industry",
    "prices.target_change.industry",
    "savings.median.kind",
    "unemployment.duration.median",
    "unemployment.rate",
    "wages.occupation",
)


def test_twice_the_people_make_twice_the_economy() -> None:
    one, two = run_toy(toy_scenario()).scenario, run_toy(toy_scenario(), size=2.0).scenario
    for name, value in one.items():
        if name in PER_PERSON:
            np.testing.assert_allclose(two[name], value, rtol=1e-9, atol=1e-12, err_msg=name)
        else:  # some balances are zero, give or take a dollar of rounding
            np.testing.assert_allclose(two[name], 2 * value, rtol=1e-9, atol=1.0, err_msg=name)
