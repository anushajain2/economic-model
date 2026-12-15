"""Draw a smaller set of households that still stands for the whole country."""

import numpy as np
import pandas as pd
from ripple_engine.conventions import INCOME_FIFTHS, FloatArray
from ripple_engine.types import IntArray

FEWEST = 20  # records in every state, kind and income fifth, where the survey has that many
STRATA = ["state", "kind", "fifth"]


def percentile(values: pd.Series, weights: pd.Series) -> FloatArray:
    """Share of households at or below each one, counting half of those with the same value."""
    table = pd.DataFrame({"value": values.to_numpy(), "weight": weights.to_numpy()})
    totals = table.groupby("value")["weight"].sum()
    middle = (totals.cumsum() - totals / 2) / totals.sum()
    result: FloatArray = table["value"].map(middle).to_numpy(dtype=np.float64)
    return result


def income_fifths(income: pd.Series, weights: pd.Series) -> IntArray:
    """1 for the fifth of households with the lowest incomes, up to 5."""
    share = percentile(income, weights)
    return np.minimum((share * INCOME_FIFTHS).astype(np.int64) + 1, INCOME_FIFTHS)


def draw_sample(homes: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.DataFrame:
    """About `size` households, with weights that add up to the same total in every stratum.

    Each stratum gets records in proportion to the households it stands for, but at least 20,
    or all it has. Within a stratum, records are drawn at even steps through the total weight.
    """
    homes = homes.assign(fifth=income_fifths(homes["income"], homes["weight"]))
    total = float(homes["weight"].sum())
    chosen = []
    for _, group in homes.groupby(STRATA, sort=True):
        weight = group["weight"].to_numpy()
        count = max(FEWEST, round(size * weight.sum() / total))
        if count >= len(group):
            chosen.append(group)
            continue
        step = weight.sum() / count
        points = (np.arange(count) + rng.random()) * step
        picked = np.searchsorted(np.cumsum(weight), points, side="right")
        chosen.append(group.iloc[np.minimum(picked, len(group) - 1)].assign(weight=step))
    return pd.concat(chosen, ignore_index=True)


def adults_of(sample: pd.DataFrame, adults: pd.DataFrame) -> pd.DataFrame:
    """The adults of every drawn household, with its row number instead of the survey's."""
    numbered = pd.DataFrame({"home": sample["home"], "household": np.arange(len(sample))})
    found = numbered.merge(adults, on="home", how="left", validate="m:m")
    return found.sort_values("household", kind="stable").drop(columns="home").reset_index(drop=True)
