"""A smaller set of households that stands for all of them, so a browser can run the model."""

from dataclasses import fields, replace

import numpy as np

from ripple_engine.conventions import BROWSER_HOUSEHOLDS, MIDPOINT
from ripple_engine.households import earner_rank
from ripple_engine.types import HouseholdArrays, IntArray, Snapshot


def systematic(weights: np.ndarray, order: IntArray, size: int) -> IntArray:
    """How often each household is picked when `size` evenly spaced points are laid along their
    weights, in the given order, [H]. Neighbours in the order stand in for each other."""
    reached = np.cumsum(weights[order])
    points = (np.arange(size) + MIDPOINT) / size * reached[-1]
    picked = np.minimum(np.searchsorted(reached, points), weights.size - 1)
    times = np.zeros(weights.size, dtype=np.int64)
    np.add.at(times, order[picked], 1)
    return times


def subsample(snapshot: Snapshot, size: int = BROWSER_HOUSEHOLDS) -> Snapshot:
    """The same economy with about `size` households, whose weights still add up to everyone.

    Households are sorted by the main earner's status, industry and occupation, then income,
    savings and state, so every kind is represented in proportion.
    """
    data = snapshot.households
    if data.hh_weight.size <= size:
        return snapshot
    main = np.flatnonzero(earner_rank(data) == 0)
    main = main[np.argsort(data.p_household[main])]
    keys = (
        data.hh_state,
        data.hh_liquid_savings,
        data.hh_income_fifth,
        data.p_occupation[main],
        data.p_industry[main],
        data.p_status[main],
    )
    order = np.lexsort(keys)
    times = systematic(data.hh_weight, order, size)
    kept = times > 0
    people = kept[data.p_household]
    place = np.cumsum(kept) - 1
    smaller = {
        item.name: getattr(data, item.name)[kept if item.name.startswith("hh_") else people]
        for item in fields(HouseholdArrays)
    }
    smaller["hh_weight"] = times[kept] * data.hh_weight.sum() / size
    smaller["p_household"] = place[data.p_household[people]]
    meta = snapshot.meta.model_copy(
        update={"n_households": int(kept.sum()), "n_persons": int(people.sum())}
    )
    return replace(snapshot, meta=meta, households=HouseholdArrays(**smaller))
