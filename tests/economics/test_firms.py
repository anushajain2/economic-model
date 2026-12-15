"""Engine 3: hand-worked company responses."""

import numpy as np
import pytest
from ripple_engine import firms as f

pytestmark = pytest.mark.economics


def test_fr_1_freezes_stop_at_normal_quits() -> None:
    split = f.split_freed_hours(
        np.array([[1000.0]]), np.array([[0.3, 0.3, 0.4]]), np.array([[200.0]])
    )
    parts = [split.layoff[0, 0], split.freeze[0, 0], split.redeploy[0, 0]]
    np.testing.assert_allclose(parts, [400, 200, 400])
    assert sum(parts) == pytest.approx(1000)


def test_hours_become_jobs() -> None:
    assert f.positions(np.array([[400.0]]), np.array([520.0]))[0, 0] == pytest.approx(
        0.7692, abs=5e-5
    )


def test_fr_2_savings() -> None:
    saved = f.savings(np.array([[78_000.0]]), np.array([[40.0]]), np.array([0.15]), 1.0)
    np.testing.assert_allclose(saved, [2_652_000])


def test_fr_3_what_savings_pay_for() -> None:
    decisions = f.savings_decisions(
        np.array([2_652_000.0]), np.array([[0.5, 0.1, 0.1]]), np.array([1e8])
    )
    np.testing.assert_allclose(decisions.unit_cost_change, [-0.01326])
    np.testing.assert_allclose(decisions.raises, [265_200])
    np.testing.assert_allclose(decisions.investment, [265_200])


def test_profit_is_what_is_left() -> None:
    left = f.profits(
        np.array([100.0]), np.array([30.0]), np.array([40.0]), np.array([5.0]), np.array([3.0])
    )
    assert left[0] == 22.0


def test_layoffs_hit_their_target_on_average() -> None:
    """Over 2,000 seeds the mean is within 0.5% of the target, and only in the right cell."""
    rng = np.random.default_rng(3)
    cell = np.repeat([0, 1, -1], 40)
    weights = rng.uniform(5, 15, 120)
    target = np.array([100.0, 0.0])
    total = 0.0
    for seed in range(2000):
        draws = np.random.default_rng(seed).random((2, 120))
        chosen = f.choose_people(cell, target, weights, *draws)
        assert not chosen[40:].any()
        total += weights[chosen].sum()
    assert total / 2000 == pytest.approx(100, rel=0.005)
