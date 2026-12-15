"""The inputs that matter most come first, with the right sign."""

import numpy as np
import pytest
from ripple_engine.sensitivity import partial_rank_correlation, rank_drivers

RNG = np.random.default_rng(4)
DRAWS = RNG.random((400, 3))
NAMES = ("x", "y", "z")


def test_a_straight_line() -> None:
    outcome = 3 * DRAWS[:, 0] - 1 * DRAWS[:, 1] + RNG.normal(0, 0.05, 400)
    found = rank_drivers(NAMES, DRAWS, outcome)
    assert found.method == "line"
    assert found.fit > 0.95
    assert [one.driver for one in found.top] == ["x", "y", "z"]
    # Slope x spread of the input / spread of the result.
    spread = outcome.std()
    assert found.top[0].effect == pytest.approx(3 * DRAWS[:, 0].std() / spread, abs=0.01)
    assert found.top[1].effect == pytest.approx(-DRAWS[:, 1].std() / spread, abs=0.01)
    assert len(rank_drivers(NAMES, DRAWS, outcome, top=1).top) == 1


def test_units_dont_matter() -> None:
    outcome = DRAWS @ [1.0, 0.5, 0.2]
    one = rank_drivers(NAMES, DRAWS, outcome)
    two = rank_drivers(NAMES, DRAWS * [1000, 1, 0.001] + 5, outcome * 1e9)
    assert [a.driver for a in one.top] == [a.driver for a in two.top]
    np.testing.assert_allclose([a.effect for a in one.top], [a.effect for a in two.top])


def test_curved_results_fall_back_to_ranks() -> None:
    outcome = np.exp(25 * DRAWS[:, 1]) * (1 + 0.01 * DRAWS[:, 0])
    found = rank_drivers(NAMES, DRAWS, outcome)
    assert found.method == "rank"
    assert found.fit < 0.5
    assert found.top[0].driver == "y"
    assert found.top[0].effect > 0.95


def test_ranks_take_out_what_other_inputs_explain() -> None:
    x = RNG.normal(size=3_000)
    y = x + RNG.normal(0, 0.5, 3_000)  # only looks as if it matters
    found = partial_rank_correlation(np.column_stack([x, y]), x + RNG.normal(0, 0.2, 3_000))
    assert found[0] > 0.8
    assert abs(found[1]) < 0.1


def test_equal_values_share_a_rank() -> None:
    """Ranks 1.5, 1.5, 3, 4 against 1, 2, 3, 4: correlation 4.5 / sqrt(4.5 x 5)."""
    draws, outcome = np.array([[7.0], [7.0], [8.0], [9.0]]), np.array([1.0, 2.0, 3.0, 4.0])
    assert partial_rank_correlation(draws, outcome)[0] == pytest.approx(np.sqrt(0.9))


def test_fit_allows_for_the_number_of_inputs() -> None:
    """With 12 runs and 8 inputs, pure chance explains most of any result."""
    draws = RNG.random((12, 8))
    fits = [rank_drivers(tuple("abcdefgh"), draws, RNG.random(12)).fit for _ in range(60)]
    assert np.mean(fits) < 0.2


def test_inputs_that_never_move_are_left_out() -> None:
    draws = DRAWS.copy()
    draws[:, 0] = 0.5
    found = rank_drivers(NAMES, draws, draws[:, 2])
    assert found.top[0].driver == "z"
    assert "x" not in {one.driver for one in found.top}
    assert rank_drivers(NAMES, DRAWS, np.zeros(400)).top == ()
    with pytest.raises(ValueError, match="too few"):
        rank_drivers(NAMES, DRAWS[:4], DRAWS[:4, 0])
