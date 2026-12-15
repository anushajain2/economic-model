"""Engine 2: hand-worked adoption numbers, and which way results must move."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine import adoption as a
from ripple_engine.run import run
from ripple_engine.types import Series

from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

pytestmark = pytest.mark.economics

SNAPSHOT = toy_snapshot()
share = st.floats(0.0, 1.0)


# --- worked by hand ---


def test_ad_1_time_weights() -> None:
    weights = a.task_time_weights(
        np.array([4.0, 2.0]), np.array([250.0, 50.0]), np.array([0, 0]), 1
    )
    np.testing.assert_allclose(weights, [0.9091, 0.0909], atol=5e-5)


@pytest.mark.parametrize(
    ("savings", "limits", "expected"),
    [
        ([0.5, 0.0], [0.0, 0.0], 0.30),
        ([0.5, 0.0], [0.5, 0.0], 0.15),
        ([0.5, -0.1], [0.0, 0.0], 0.30),  # AI that loses time isn't used
    ],
)
def test_ad_2_occupation_saving(savings: list[float], limits: list[float], expected: float) -> None:
    saving = a.occupation_saving(
        weights=np.array([0.6, 0.4]),
        task_activity=np.array([0, 1]),
        task_occ=np.array([0, 0]),
        activity_saving=np.array(savings),
        limit_discount=np.array(limits),
        n_occ=1,
    )
    np.testing.assert_allclose(saving, [expected])


@pytest.mark.parametrize(
    ("cost_share", "scale", "tax", "passes"),
    [(0.15, 1.0, 0.0, True), (0.15, 2.0, 0.10, True), (0.8, 2.0, 0.0, False)],
)
def test_ad_3_cost_test(cost_share: float, scale: float, tax: float, passes: bool) -> None:
    assert a.cost_test(np.array([cost_share]), scale, tax).tolist() == [passes]


def test_ad_3_cost_ratio() -> None:
    assert a.ai_cost_ratio(np.array([0.15]), 2.0, 0.10)[0] == pytest.approx(0.33)
    assert a.ai_cost_ratio(np.array([0.8]), 2.0, 0.0)[0] == pytest.approx(1.6)


def test_ad_4_freed_hours_and_spending() -> None:
    hours = a.freed_hours(
        np.array([0.5]), np.array([[1000.0]]), np.array([520.0]), np.array([0.3]), np.array([True])
    )
    np.testing.assert_allclose(hours, [[78_000.0]])
    paid, tax = a.ai_spending(hours, np.array([[40.0]]), np.array([0.15]), 1.0, 0.10)
    np.testing.assert_allclose(paid, [468_000.0])
    np.testing.assert_allclose(tax, [46_800.0])


# --- the path, for any settings ---


@given(today=share, ceiling=share, spread=share, years=st.floats(1.0, 10.0))
def test_adoption_rises_steadily_from_today_to_its_ceiling(
    today: float, ceiling: float, spread: float, years: float
) -> None:
    peak = 4 * years
    path = a.adoption_path(np.array([today]), np.array([ceiling]), spread, peak, 8 / peak, 40)[:, 0]
    assert path[0] == today
    assert (np.diff(path) >= 0).all()
    assert path[-1] == pytest.approx(max(today, spread * ceiling))
    if spread * ceiling <= today:
        assert (path == today).all()


# --- which way results must move, in full runs ---


def scenario_run(ai: dict[str, Any], tax: float = 0.0) -> Series:
    scenario = toy_scenario(ai=scenario_dict()["ai"] | ai, policy={"ai_usage_tax": tax})
    return run(SNAPSHOT, scenario, toy_params(), seed=1).scenario


def never_more(less: Series, more: Series) -> bool:
    hours, limit = less["freed_hours.industry"], more["freed_hours.industry"]
    return bool((hours <= limit * (1 + 1e-12) + 1e-9).all())


@settings(max_examples=50, deadline=None)
@given(spreads=st.tuples(share, share), years=st.floats(1.0, 10.0))
def test_more_spread_never_frees_fewer_hours(spreads: tuple[float, float], years: float) -> None:
    low, high = (scenario_run({"spread": s, "years_to_peak": years}) for s in sorted(spreads))
    assert never_more(low, high)


@settings(max_examples=50, deadline=None)
@given(taxes=st.tuples(share, share), scale=st.floats(0.5, 2.0))
def test_a_higher_ai_tax_never_frees_more_hours(taxes: tuple[float, float], scale: float) -> None:
    low, high = (scenario_run({"ai_cost_scale": scale}, tax) for tax in sorted(taxes))
    assert never_more(high, low)


@settings(max_examples=50, deadline=None)
@given(scales=st.tuples(st.floats(0.5, 2.0), st.floats(0.5, 2.0)))
def test_dearer_ai_never_frees_more_hours_per_dollar_of_output(
    scales: tuple[float, float],
) -> None:
    """Dearer AI also means more money for its suppliers, who grow and free more hours. That is
    an effect of their extra output, so the rule holds for a given output."""
    low, high = (scenario_run({"ai_cost_scale": scale}) for scale in sorted(scales))
    cheap, dear = (r["freed_hours.industry"] / r["output.industry"] for r in (low, high))
    assert (dear <= cheap * (1 + 1e-12)).all()
