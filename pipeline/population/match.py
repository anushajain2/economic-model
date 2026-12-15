"""Copy what one survey lacks from similar households in another."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.conventions import FloatArray
from ripple_engine.types import IntArray

NEAREST = 10
_AT_ONCE = 2_000  # households compared at a time, to limit memory


@dataclass(frozen=True)
class MatchKeys:
    """exact: must be the same. near: compared by distance, each in units of its own spread."""

    exact: tuple[str, ...]
    near: tuple[str, ...]


def match_donors(
    recipients: pd.DataFrame,
    donors: pd.DataFrame,
    keys: MatchKeys,
    k: int,
    rng: np.random.Generator,
) -> IntArray:
    """A donor row for each recipient: one of the k nearest, drawn by the donors' weights."""
    scale = donors[list(keys.near)].std(ddof=0).replace(0.0, 1.0)
    wanted = (recipients[list(keys.near)] / scale).to_numpy(dtype=np.float64)
    offered = (donors[list(keys.near)] / scale).to_numpy(dtype=np.float64)
    weight = donors["weight"].to_numpy(dtype=np.float64)
    draws, result = rng.random(len(recipients)), np.zeros(len(recipients), dtype=np.int64)
    groups = _rows_by_key(donors, keys.exact)
    for key, rows in _rows_by_key(recipients, keys.exact).items():
        if key not in groups:
            raise ValueError(f"no donor has {dict(zip(keys.exact, key, strict=True))}")
        group = groups[key]
        for start in range(0, len(rows), _AT_ONCE):
            some = rows[start : start + _AT_ONCE]
            near = _nearest(wanted[some], offered[group], k)
            result[some] = group[_draw(near, weight[group], draws[some])]
    return result


def _rows_by_key(table: pd.DataFrame, names: tuple[str, ...]) -> dict[tuple[int, ...], IntArray]:
    """Row numbers for each combination of codes."""
    codes = table[list(names)].to_numpy(dtype=np.int64)
    found, group = np.unique(codes, axis=0, return_inverse=True)
    return {tuple(key.tolist()): np.flatnonzero(group == i) for i, key in enumerate(found)}


def _nearest(wanted: FloatArray, offered: FloatArray, k: int) -> IntArray:
    """Rows of the k closest donors, [recipients, k]. Ties go to the earlier donor."""
    squares = (wanted**2).sum(axis=1)[:, None] + (offered**2).sum(axis=1)
    distance = squares - 2 * wanted @ offered.T
    order: IntArray = np.argsort(np.round(distance, 9), axis=1, kind="stable")[:, :k]
    return order


def _draw(near: IntArray, weight: FloatArray, draws: FloatArray) -> IntArray:
    reach = np.cumsum(weight[near], axis=1)
    if (reach[:, -1] <= 0).any():
        raise ValueError("the nearest donors all have a weight of zero")
    place = (reach <= (draws * reach[:, -1])[:, None]).sum(axis=1)
    chosen: IntArray = near[np.arange(len(near)), np.minimum(place, near.shape[1] - 1)]
    return chosen
