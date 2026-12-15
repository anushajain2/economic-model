"""Which assumptions move a result most."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ripple_engine.conventions import MIDPOINT, POOR_FIT, TOP_DRIVERS, FloatArray
from ripple_engine.types import BoolArray


@dataclass(frozen=True)
class Influence:
    """effect: from -1 to 1 or so. Positive when a higher input means a higher result."""

    driver: str
    effect: float


@dataclass(frozen=True)
class Ranking:
    """method: `line` for standardised regression coefficients, `rank` for partial rank
    correlations, which only assume that results rise or fall steadily. fit: share of the
    variation that the straight line explains, after allowing for the number of inputs."""

    top: tuple[Influence, ...]
    method: Literal["line", "rank"]
    fit: float


def rank_drivers(
    drivers: tuple[str, ...], draws: FloatArray, outcome: FloatArray, top: int = TOP_DRIVERS
) -> Ranking:
    """The inputs that move a result most. draws: [runs, drivers]. outcome: [runs]."""
    moving = np.flatnonzero(_moves(draws))
    runs = len(outcome)
    if runs <= moving.size + 1:
        raise ValueError(f"{runs} runs are too few to compare {moving.size} inputs")
    if not _moves(outcome[:, None])[0]:
        return Ranking((), "line", 1.0)
    inputs, result = _standard(draws[:, moving]), _standard(outcome[:, None])[:, 0]
    effects, *_ = np.linalg.lstsq(inputs, result, rcond=None)
    missed = float(np.square(result - inputs @ effects).sum() / np.square(result).sum())
    fit = 1 - missed * (runs - 1) / (runs - moving.size - 1)
    method: Literal["line", "rank"] = "line"
    if fit < POOR_FIT:
        method, effects = "rank", partial_rank_correlation(draws[:, moving], outcome)
    order = np.argsort(-np.abs(effects), kind="stable")[:top]
    found = tuple(Influence(drivers[moving[i]], float(effects[i])) for i in order)
    return Ranking(found, method, fit)


def partial_rank_correlation(draws: FloatArray, outcome: FloatArray) -> FloatArray:
    """Correlation of each input's ranks with the outcome's, once what every other input
    explains has been taken out of both, [drivers]."""
    inputs = _standard(np.column_stack([_ranks(column) for column in draws.T]))
    result = _standard(_ranks(outcome)[:, None])[:, 0]
    found = np.zeros(inputs.shape[1])
    for one in range(inputs.shape[1]):
        others = np.delete(inputs, one, axis=1)

        def rest(values: FloatArray, others: FloatArray = others) -> FloatArray:
            explained, *_ = np.linalg.lstsq(others, values, rcond=None)
            left: FloatArray = values - others @ explained
            return left

        own, left = rest(inputs[:, one]), rest(result)
        size = float(np.sqrt(np.square(own).sum() * np.square(left).sum()))
        found[one] = float((own * left).sum()) / size if size > 0 else 0.0
    return found


def _moves(values: FloatArray) -> BoolArray:
    low, high = values.min(axis=0), values.max(axis=0)
    size = np.maximum(np.abs(low), np.abs(high))
    found: BoolArray = high - low > np.finfo(np.float64).eps * size
    return found


def _standard(values: FloatArray) -> FloatArray:
    found: FloatArray = (values - values.mean(axis=0)) / values.std(axis=0)
    return found


def _ranks(values: FloatArray) -> FloatArray:
    """Places from lowest to highest; equal values share the average place."""
    _, place, count = np.unique(values, return_inverse=True, return_counts=True)
    last = np.cumsum(count)
    found: FloatArray = (last - MIDPOINT * (count - 1))[place]
    return found
