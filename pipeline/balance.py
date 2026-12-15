"""Make tables agree with known totals by scaling rows and columns in turn (RAS)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.conventions import FloatArray

LARGE_CHANGE = 0.1  # goes into the report


class BalanceError(ValueError):
    """A table can't be made to match its totals."""


@dataclass(frozen=True)
class RasResult:
    """matrix[i, j] = row_factors[i] x start[i, j] x col_factors[j]."""

    matrix: FloatArray
    row_factors: FloatArray
    col_factors: FloatArray
    iterations: int
    max_abs_gap: float


def ras(
    start: FloatArray,
    row_targets: FloatArray,
    col_targets: FloatArray,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> RasResult:
    """Fit a table to known row and column totals. Cells that start at zero stay there.

    tol: largest gap allowed, as a share of the overall total, or in units if that is below 1.
    """
    if (start < 0).any() or (row_targets < 0).any() or (col_targets < 0).any():
        raise BalanceError("every value and total must be zero or more")
    scale = max(float(row_targets.sum()), 1.0)
    if not abs(float(row_targets.sum() - col_targets.sum())) <= tol * scale:
        raise BalanceError(
            f"row totals add to {row_targets.sum()} and column totals to {col_targets.sum()}"
        )
    rows, cols = np.ones(start.shape[0]), np.ones(start.shape[1])
    gap = np.inf
    for step in range(1, max_iter + 1):
        rows = rows * _factor(row_targets, (start * cols).sum(axis=1) * rows)
        cols = cols * _factor(col_targets, (start * rows[:, None]).sum(axis=0) * cols)
        matrix = start * rows[:, None] * cols
        gap = max(
            float(np.abs(matrix.sum(axis=1) - row_targets).max()),
            float(np.abs(matrix.sum(axis=0) - col_targets).max()),
        )
        if gap <= tol * scale:
            return RasResult(matrix, rows, cols, step, gap)
    raise BalanceError(f"still {gap} away from the totals after {max_iter} rounds")


def _factor(wanted: FloatArray, now: FloatArray) -> FloatArray:
    return np.divide(wanted, now, out=np.zeros_like(wanted), where=now > 0)


def large_changes(
    before: FloatArray, after: FloatArray, rows: list[str], cols: list[str], table: str
) -> pd.DataFrame:
    """Cells that changed by more than 10%, for the reconciliation report."""
    change = np.divide(after, before, out=np.ones_like(after), where=before > 0) - 1
    i, j = np.nonzero(np.abs(change) > LARGE_CHANGE)
    return pd.DataFrame(
        {
            "table": table,
            "row": [rows[k] for k in i],
            "column": [cols[k] for k in j],
            "before": before[i, j],
            "after": after[i, j],
            "change": change[i, j],
        }
    )
