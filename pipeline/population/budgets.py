"""What each household spends by category, adding up to the national accounts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.conventions import CategoryGroup, FloatArray, Tenure
from ripple_engine.types import IntArray

from pipeline.crosswalks.spending import accounts_names, categories, spending_to_pce

HOUSING, MEDICAL = "housing", "medical_care"


@dataclass(frozen=True, eq=False)
class Budgets:
    """Dollars a quarter. spending: [H, K]."""

    spending: FloatArray
    own_rent: FloatArray  # [H]
    home_debt: FloatArray  # what owners pay beyond what renting their home would cost, [H]

    def parts(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Housing, other committed and flexible spending, [H] each."""
        group = np.array(list(categories().values()))
        housing = group == CategoryGroup.HOUSING
        committed = group == CategoryGroup.OTHER_COMMITTED
        return (
            self.spending[:, housing].sum(axis=1),
            self.spending[:, committed].sum(axis=1),
            self.spending[:, ~housing & ~committed].sum(axis=1),
        )


def donor_table(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per surveyed household, with its spending by category. Refunds and trade-ins
    larger than the spending they offset count as no spending."""
    about = [name for name in lines.columns if name not in ("line", "amount")]
    tidy = lines.assign(category=spending_to_pce(lines["line"]))
    wide = tidy.pivot_table(index=about, columns="category", values="amount", aggfunc="sum")
    wide = wide.reindex(columns=list(categories()), fill_value=0.0).clip(lower=0.0)
    return wide.reset_index()


def national_spending(bridge: pd.DataFrame, reported: FloatArray) -> FloatArray:
    """Consumer spending by category, [K], at the prices consumers pay.

    Where two categories share one line of the national accounts, such as phone contracts and
    haircuts in "Other services", the line is split by what households reported spending on
    each. reported: survey totals by category, [K].
    """
    parts = ["producers", "transport", "wholesale", "retail"]
    by_name = bridge.groupby("category")[parts].sum().sum(axis=1)
    users = accounts_names().values()
    total = np.zeros(len(users))
    for name, amount in by_name.items():
        uses = np.array([name in names for names in users])
        mix = np.where(uses, reported, 0.0)
        if not uses.any() or mix.sum() <= 0:
            raise ValueError(f"no household spending belongs to {name}")
        total += float(amount) * mix / mix.sum()
    return total


def build_budgets(
    donors: pd.DataFrame,
    donor: IntArray,
    homes: pd.DataFrame,
    weights: FloatArray,
    price_level: FloatArray,
    medical_benefits: FloatArray,
    bridge: pd.DataFrame,
) -> Budgets:
    """Each household's own housing, and its donor's other spending at local prices.

    Surveys miss some spending and the national accounts include items nobody pays in cash, so
    every category is scaled to its national total. homes: housing cost, home value and tenure.
    price_level: local prices, national average 1, [H]. medical_benefits: care that government
    pays for, [H], which is part of national medical spending.
    """
    names = list(categories())
    spending = donors[names].to_numpy(dtype=np.float64)[donor] * price_level[:, None]
    medical = names.index(MEDICAL)
    reported = weights @ spending
    national = national_spending(bridge, reported)
    paid = national.copy()
    paid[medical] -= weights @ medical_benefits
    if (paid <= 0).any():
        raise ValueError(f"nothing is left of national spending on {names[int(paid.argmin())]}")
    housing = names.index(HOUSING)
    reported[housing] = 1.0  # replaced below
    if (reported <= 0).any():
        raise ValueError(f"no donor spends anything on {names[int(reported.argmin())]}")
    spending *= paid / reported
    spending[:, medical] += medical_benefits
    rent, own_rent, home_debt = housing_costs(homes, weights, float(national[housing]))
    spending[:, housing] = rent
    return Budgets(spending, own_rent, home_debt)


def housing_costs(
    homes: pd.DataFrame, weights: FloatArray, national: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Housing spending, the rent owners save, and payments beyond it, dollars a quarter.

    Renters spend their rent and utilities. The national accounts count an owned home as if its
    owner rented it. Here that rent is one share of the home's value for everyone, set so the
    national total is right. An owner whose home costs less than that saves the difference; one
    who pays more, because of a mortgage, is paying off a debt.
    """
    cost = homes["housing_cost"].to_numpy(dtype=np.float64)
    owner = (homes["tenure"] != Tenure.RENT).to_numpy()
    value = homes["home_value"].to_numpy(dtype=np.float64) * owner
    left = national - float(weights @ np.where(owner, 0.0, cost))
    worth = float(weights @ value)
    if left <= 0 or worth <= 0:
        raise ValueError("rents alone exceed national spending on housing")
    spending = np.where(owner, value * left / worth, cost)
    gap = np.where(owner, spending - cost, 0.0)
    return spending, np.maximum(gap, 0), np.maximum(-gap, 0)
