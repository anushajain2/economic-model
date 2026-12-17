"""What each household spends by category, adding up to the national accounts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ripple_engine.conventions import CategoryGroup, FloatArray, Tenure
from ripple_engine.types import IntArray

from pipeline.crosswalks.spending import bridge_names, categories, spending_to_pce

HOUSING, MEDICAL, GROCERIES, OTHER = "housing", "medical_care", "groceries", "other_goods"
FINANCE = "insurance"
MEDICINES = "medicines"  # part of other goods
_MEDICINE_LINES = ("PREDRG", "MEDSUP")


@dataclass(frozen=True, eq=False)
class HealthCare:
    """Dollars a quarter. Care includes medicines and medical supplies."""

    covered: FloatArray  # paid by government or an employer's insurance, [H]
    medicines: float  # national spending on medicines and supplies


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
    """One row per surveyed household, with its spending by category, and on medicines and
    medical supplies, which are also in other goods. Refunds and trade-ins larger than the
    spending they offset count as no spending."""
    about = [name for name in lines.columns if name not in ("line", "amount")]
    tidy = lines.assign(category=spending_to_pce(lines["line"]))
    wide = tidy.pivot_table(index=about, columns="category", values="amount", aggfunc="sum")
    wide = wide.reindex(columns=list(categories()), fill_value=0.0).clip(lower=0.0)
    bought = lines["amount"].where(lines["line"].isin(_MEDICINE_LINES), 0.0)
    medicines = lines.assign(bought=bought).groupby(about)["bought"].sum().clip(lower=0.0)
    return wide.assign(**{MEDICINES: medicines}).reset_index()


def national_spending(bridge: pd.DataFrame, reported: FloatArray) -> FloatArray:
    """Consumer spending by category, [K], at the prices consumers pay.

    Where two categories share one line of the national accounts, such as phone contracts and
    haircuts in "Other services", the line is split by what households reported spending on
    each. reported: survey totals by category, [K].
    """
    parts = ["producers", "transport", "wholesale", "retail"]
    by_name = bridge.groupby("category")[parts].sum().sum(axis=1)
    users = bridge_names().values()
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
    care: HealthCare,
    free_banking: FloatArray,
    bridge: pd.DataFrame,
) -> Budgets:
    """Each household's own housing, and its donor's other spending at local prices.

    Surveys miss some spending and the national accounts include items nobody pays in cash, so
    every category is scaled to its national total. homes: housing cost, home value and tenure.
    price_level: local prices, national average 1, [H]. free_banking: services that banks give
    each home instead of interest, which are part of spending on insurance and finance, [H].

    Two others need more than that, because the survey only sees what people pay themselves:
    - Health care: what insurance covers, plus a share of the rest by what each household paid.
      Everyone has the same mix of care and medicines.
    - Other goods that aren't medicines, mainly household supplies and personal care: in
      proportion to groceries. The survey's diaries show both rising with income alike.
    """
    names = list(categories())
    spending = donors[names].to_numpy(dtype=np.float64)[donor] * price_level[:, None]
    medical, other = names.index(MEDICAL), names.index(OTHER)
    reported = weights @ spending
    national = national_spending(bridge, reported)
    housing = names.index(HOUSING)
    reported[housing] = 1.0  # replaced below
    if (reported <= 0).any():
        raise ValueError(f"no donor spends anything on {names[int(reported.argmin())]}")
    own = spending[:, medical] + donors[MEDICINES].to_numpy(dtype=np.float64)[donor] * price_level
    spending *= national / reported
    health = float(national[medical]) + care.medicines
    left = health - float(weights @ care.covered)
    supplies = float(national[other]) - care.medicines
    if left <= 0 or supplies <= 0 or float(weights @ own) <= 0:
        raise ValueError(f"nothing is left of national spending on {MEDICAL} or {OTHER}")
    each = care.covered + left * own / float(weights @ own)
    groceries = spending[:, names.index(GROCERIES)]
    spending[:, medical] = each * float(national[medical]) / health
    spending[:, other] = each * care.medicines / health + supplies * groceries / float(
        weights @ groceries
    )
    rent, own_rent, home_debt = housing_costs(homes, weights, float(national[housing]))
    spending[:, housing] = rent
    finance = names.index(FINANCE)
    given = float(weights @ free_banking)
    if given >= national[finance]:
        raise ValueError(f"free bank services are more than all spending on {FINANCE}")
    spending[:, finance] *= 1 - given / national[finance]
    spending[:, finance] += free_banking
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
