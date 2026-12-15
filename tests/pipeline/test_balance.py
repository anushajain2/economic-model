import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.balance import BalanceError, large_changes, ras
from pipeline.reconcile_report import CrossCheck, CrossCheckError, report, require

START = np.array([[10.0, 20.0], [30.0, 40.0]])


def test_worked_example() -> None:
    result = ras(START, np.array([40.0, 60.0]), np.array([45.0, 55.0]))
    np.testing.assert_allclose(result.matrix, [[15.6107, 24.3893], [29.3893, 30.6107]], atol=5e-5)
    np.testing.assert_allclose(
        result.matrix, result.row_factors[:, None] * START * result.col_factors
    )
    assert result.max_abs_gap <= 1e-8


@given(st.integers(0, 2**32))
def test_totals_match_and_zeros_stay_zero(seed: int) -> None:
    rng = np.random.default_rng(seed)
    start = rng.random((4, 5)) * (rng.random((4, 5)) > 0.3) + 0.0
    target = start * np.exp(rng.normal(size=(4, 1))) * np.exp(rng.normal(size=5))
    result = ras(start, target.sum(axis=1), target.sum(axis=0), max_iter=100_000)
    np.testing.assert_allclose(result.matrix.sum(axis=1), target.sum(axis=1), atol=1e-8)
    np.testing.assert_allclose(result.matrix.sum(axis=0), target.sum(axis=0), atol=1e-8)
    assert (result.matrix[start == 0] == 0).all()


@pytest.mark.parametrize(
    ("start", "rows", "cols", "complaint"),
    [
        (START, [40.0, 60.0], [45.0, 56.0], "row totals add to 100.0"),
        (np.array([[-1.0, 2.0], [3.0, 4.0]]), [1.0, 1.0], [1.0, 1.0], "zero or more"),
        (np.array([[1.0, 0.0], [0.0, 1.0]]), [1.0, 3.0], [2.0, 2.0], "away from the totals"),
    ],
)
def test_impossible_tables_are_errors(
    start: np.ndarray, rows: list[float], cols: list[float], complaint: str
) -> None:
    with pytest.raises(BalanceError, match=complaint):
        ras(start, np.array(rows), np.array(cols))


def test_only_large_changes_are_reported() -> None:
    after = np.array([[10.5, 25.0], [30.0, 40.0]])
    changes = large_changes(START, after, ["a", "b"], ["x", "y"], "pay")
    assert changes[["row", "column", "change"]].to_numpy().tolist() == [["a", "y", 0.25]]


def test_report_and_cross_checks() -> None:
    good, bad = CrossCheck("GDP", 1004, 1000, 0.005), CrossCheck("Jobs", 1002, 1000, 0.001)
    require([good])
    with pytest.raises(CrossCheckError, match=r"Jobs: 1,002 against 1,000 \(0\.20%\)"):
        require([good, bad])
    changes = large_changes(START, START * 2, ["a", "b"], ["x", "y"], "pay")
    filled = pd.DataFrame({"industry": ["a"], "occupation": ["x"], "wage": [5.0]})
    text = report([good, bad], changes, filled)
    assert text == report([good, bad], changes.sample(frac=1, random_state=1), filled)
    assert "0.20% (failed)" in text
    assert "| pay | a | x | 10 | 20 | +100% |" in text
    assert "filled in (1)" in text
