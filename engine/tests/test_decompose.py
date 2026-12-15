"""Contributions add up to the whole, however the effects interact."""

import numpy as np
import pytest
from ripple_engine.decompose import (
    CHANNEL_LABELS,
    CHANNELS,
    DIRECT,
    channel_effects,
    contributions,
    every_order,
)
from ripple_engine.run import run

from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

TABLE = {
    frozenset[str](): 0.0,
    frozenset({"a"}): 2.0,
    frozenset({"b"}): 3.0,
    frozenset({"a", "b"}): 7.0,
}


def together(on: frozenset[str]) -> dict[str, np.ndarray]:
    return {"x": np.array([TABLE[on]])}


def shares(orders: list[tuple[str, ...]]) -> list[float]:
    found = contributions(together, ("a", "b"), orders)
    return [float(found[name]["x"][0]) for name in (DIRECT, "a", "b")]


def test_two_effects_that_strengthen_each_other() -> None:
    assert shares([("a", "b")]) == [0, 2, 5]
    assert shares([("b", "a")]) == [0, 4, 3]
    assert shares(list(every_order(("a", "b")))) == [0, 3, 4]


def test_effects_that_simply_add_up_dont_depend_on_the_order() -> None:
    def add(on: frozenset[str]) -> dict[str, np.ndarray]:
        return {"x": np.array([10 + 2.0 * ("a" in on) + 3.0 * ("b" in on)])}

    for order in (("a", "b"), ("b", "a")):
        found = contributions(add, ("a", "b"), [order])
        assert [float(found[n]["x"][0]) for n in (DIRECT, "a", "b")] == [10, 2, 3]


def test_each_combination_is_worked_out_once() -> None:
    asked: list[frozenset[str]] = []

    def count(on: frozenset[str]) -> dict[str, np.ndarray]:
        asked.append(on)
        return {"x": np.array([float(len(on))])}

    contributions(count, CHANNELS, every_order())
    assert len(asked) == len(set(asked)) == 2 ** len(CHANNELS) == 64
    with pytest.raises(ValueError, match="every channel once"):
        contributions(count, CHANNELS, [CHANNELS[1:]])


def test_channels_explain_the_whole_result_on_the_toy_economy() -> None:
    policy = {
        "ai_usage_tax": 0.1,
        "revenue_use": {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0},
    }
    scenario = toy_scenario(horizon_quarters=6, policy=policy)
    snapshot, params = toy_snapshot(copies=5), toy_params(scenario)
    total = run(snapshot, scenario, params, 1).diff
    keep = ("employment.total", "income.real.fifth", "prices.industry", "payments.total")
    found = channel_effects(snapshot, scenario, params, 1, keep=keep)
    assert set(found) == set(CHANNEL_LABELS) == {DIRECT, *CHANNELS}
    for name in keep:
        parts = sum(one[name] for one in found.values())
        np.testing.assert_allclose(parts, total[name], atol=1e-6)
    assert (found["government"]["payments.total"][1:] > 0).all()
    assert (found["prices"]["prices.industry"][-1] < 0).any()
    assert np.abs(found[DIRECT]["prices.industry"]).max() == 0
