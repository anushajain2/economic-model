"""Adjust household weights until they add up to official totals."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ripple_engine.conventions import FloatArray
from ripple_engine.types import IntArray


class RakeError(ValueError):
    """No weights within the bounds reach a total."""


@dataclass(frozen=True, eq=False)
class Margin:
    """Totals to reach, one per cell. Entry e adds `count[e]` of household `home[e]` to `cell[e]`.

    For workers by industry, for example, each worker is an entry that counts 1.
    """

    name: str
    home: IntArray
    cell: IntArray
    count: FloatArray
    target: FloatArray


@dataclass(frozen=True, eq=False)
class RakeResult:
    weights: FloatArray
    iterations: int
    max_gap: float  # largest miss, as a share of its total


def rake(
    weights: FloatArray,
    margins: Sequence[Margin],
    bounds: tuple[float, float] = (0.25, 4.0),
    tol: float = 1e-8,
    max_iter: int = 500,
) -> RakeResult:
    """Weights that meet every total and stay within bounds, as a multiple of where they start.

    New weight = old weight x F(x . multipliers), where x is what the household adds to each
    cell and F rises smoothly from the lower to the upper bound, with F(0) = 1. The multipliers
    come from Newton's method. All totals are met at once, because a household with two workers
    counts in several cells.
    """
    target = np.concatenate([margin.target for margin in margins])
    counts = _counts(weights.size, margins)
    reachable = counts.max(axis=0) > 0
    unit = np.where(target > 0, target, 1.0)
    if ((target > 0) & ~reachable).any():
        raise RakeError(f"{_owner(margins, int(np.argmax((target > 0) & ~reachable)))}: no records")
    empty = target == 0
    keep = ~(counts[:, empty] > 0).any(axis=1)  # nobody may be in a cell that should be empty
    start, counts = weights * keep, counts / unit
    wanted = target / unit

    low, high = bounds
    steepness = (high - low) / ((1 - low) * (high - 1))

    def factor(score: FloatArray) -> tuple[FloatArray, FloatArray]:
        grown = np.exp(np.clip(steepness * score, -500, 500))
        below = (high - 1) + (1 - low) * grown
        value = (low * (high - 1) + high * (1 - low) * grown) / below
        slope = steepness * grown * (high - low) * (1 - low) * (high - 1) / below**2
        return value, slope

    multipliers = np.zeros(target.size)
    value, slope = factor(np.zeros_like(start))
    gap = wanted - counts.T @ (start * value)
    for step in range(max_iter + 1):
        if np.abs(gap).max() <= tol:
            return RakeResult(start * value, step, float(np.abs(gap).max()))
        curve = (counts * (start * slope)[:, None]).T @ counts
        move = np.linalg.lstsq(curve, gap, rcond=1e-12)[0]
        size = 1.0
        while True:
            value, slope = factor(counts @ (multipliers + size * move))
            now = wanted - counts.T @ (start * value)
            if np.abs(now).sum() < np.abs(gap).sum():
                break
            size /= 2
            if size < 1e-6:
                worst = int(np.abs(gap).argmax())
                raise RakeError(
                    f"{_owner(margins, worst)}: {abs(gap[worst]):.2%} away from its total, and "
                    f"weights can't go further within {low} to {high} times their start"
                )
        multipliers, gap = multipliers + size * move, now
    raise RakeError(f"{_owner(margins, int(np.abs(gap).argmax()))}: not met after {max_iter} steps")


def _counts(homes: int, margins: Sequence[Margin]) -> FloatArray:
    """What one of each household adds to every cell, [households, all cells]."""
    tables = []
    for margin in margins:
        table = np.zeros((homes, margin.target.size))
        np.add.at(table, (margin.home, margin.cell), margin.count)
        tables.append(table)
    return np.concatenate(tables, axis=1)


def _owner(margins: Sequence[Margin], column: int) -> str:
    for margin in margins:
        if column < margin.target.size:
            return f"{margin.name} (cell {column})"
        column -= margin.target.size
    raise IndexError(column)
