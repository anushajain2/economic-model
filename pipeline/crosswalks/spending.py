"""Map household survey spending and the national accounts onto Ripple's spending categories."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ripple_engine.conventions import CategoryGroup, FloatArray

from pipeline.crosswalks.checks import CrosswalkError

FOLDER = Path(__file__).parent
# Where the margins on goods go: the industries that carry and sell them.
TRANSPORT = ("481", "482", "483", "484", "486", "487OS", "493")
WHOLESALE = ("42",)
RETAIL = ("441", "445", "452", "4A0")
BALANCING_ROUNDS = 10_000
BALANCED = 1e-10  # largest relative error left in a balanced table


@cache
def categories() -> dict[str, CategoryGroup]:
    """Every spending category and what kind it is, in fixed order."""
    table = yaml.safe_load((FOLDER / "committed_costs.yaml").read_text())
    if missing := [name for name, entry in table.items() if not entry.get("why")]:
        raise CrosswalkError(f"no reason is given for {', '.join(missing)}")
    return {name: CategoryGroup[entry["group"].upper()] for name, entry in table.items()}


def accounts_names() -> dict[str, tuple[str, ...]]:
    table = yaml.safe_load((FOLDER / "committed_costs.yaml").read_text())
    return {name: tuple(entry["accounts"]) for name, entry in table.items()}


SHARED_LINE = "Other services"  # the account that two categories share


def bridge_names() -> dict[str, tuple[str, ...]]:
    """Everything the spending bridge may call each category: its accounts, and its own lines of
    an account it shares."""
    table = yaml.safe_load((FOLDER / "committed_costs.yaml").read_text())
    return {name: (*entry["accounts"], *entry.get("lines", ())) for name, entry in table.items()}


@cache
def spending_lines() -> dict[str, str]:
    """The account that each narrow line of consumer spending is part of. Lines of the account
    that two categories share stand for themselves."""
    table = pd.read_csv(FOLDER / "spending_lines.csv")
    account = table["account"].where(table["account"] != SHARED_LINE, table["line"])
    return dict(zip(table["line"], account, strict=True))


def broad_lines(lines: pd.Series) -> pd.Series:
    """The account of each line of the spending bridge. Accounts stay as they are."""
    known = {name: name for group in bridge_names().values() for name in group}
    known |= spending_lines()
    if unknown := sorted(set(lines) - set(known)):
        raise CrosswalkError(f"no account for the spending lines {', '.join(unknown)}")
    return lines.map(known)


def spending_to_pce(lines: pd.Series) -> pd.Series:
    """The category of each survey spending line."""
    table = pd.read_csv(FOLDER / "ce_to_pce.csv").set_index("line")["category"]
    if unknown := sorted(set(lines) - set(table.index)):
        raise CrosswalkError(f"no category for the spending lines {', '.join(unknown)}")
    if strange := sorted(set(table) - set(categories())):
        raise CrosswalkError(f"{', '.join(strange)} isn't a category")
    return lines.map(table)


def pce_to_industry(
    bridge: pd.DataFrame, commodity_shares: pd.DataFrame, output: pd.Series
) -> FloatArray:
    """What a dollar in each category buys from each industry, [K, I]. Rows sum to 1.

    bridge: spending before margins by commodity, and the margins. commodity_shares: which
    industries make each commodity, industry x commodity. Margins go to the industries that
    carry, wholesale and sell goods, in proportion to their output.
    """
    industries = commodity_shares.index
    rows = []
    for names in bridge_names().values():
        part = bridge[bridge["category"].isin(names)]
        if part.empty:
            raise CrosswalkError(f"the spending bridge has nothing called {' or '.join(names)}")
        goods = part.groupby("commodity")["producers"].sum()
        if unknown := sorted(set(goods[goods != 0].index) - set(commodity_shares.columns)):
            raise CrosswalkError(f"no industry makes {', '.join(unknown)}")
        row = commodity_shares.reindex(columns=goods.index, fill_value=0.0) @ goods
        for margin, carriers in (
            ("transport", TRANSPORT),
            ("wholesale", WHOLESALE),
            ("retail", RETAIL),
        ):
            mix = output.reindex(industries).where(industries.isin(carriers), 0.0)
            amount = float(part[margin].sum())
            if amount and mix.sum() <= 0:
                raise CrosswalkError(f"no industry takes the {margin} margin")
            if amount:
                row = row + amount * mix / mix.sum()
        rows.append(row.to_numpy())
    table = np.maximum(np.array(rows), 0.0)
    shares: FloatArray = table / table.sum(axis=1, keepdims=True)
    return shares


def balance_to_industries(
    shares: FloatArray, by_category: FloatArray, by_industry: FloatArray
) -> FloatArray:
    """The bridge adjusted so the base year's spending buys what the input-output table says
    households bought from each industry, [K, I]. Rows sum to 1.

    shares: the bridge. by_category: base-year spending, [K]. by_industry: household purchases in
    the input-output table, [I], scaled to the same total, as the two sources differ slightly.
    Each category's dollars and each industry's sales are scaled in turn until both match
    (biproportional balancing); a category never buys from an industry it didn't before.
    """
    target = by_industry * by_category.sum() / by_industry.sum()
    table = by_category[:, None] * shares
    if unreached := np.flatnonzero((target > 0) & (table.sum(axis=0) <= 0)).tolist():
        raise CrosswalkError(f"no spending category buys from industries {unreached}")
    for _ in range(BALANCING_ROUNDS):
        sold = table.sum(axis=0)
        table *= np.divide(target, sold, out=np.zeros_like(sold), where=sold > 0)
        spent = table.sum(axis=1)
        table *= np.divide(by_category, spent, out=np.zeros_like(spent), where=spent > 0)[:, None]
        off = np.abs(table.sum(axis=0) - target) > BALANCED * target.max()
        if not off.any():
            balanced: FloatArray = table / table.sum(axis=1, keepdims=True)
            return balanced
    raise CrosswalkError("spending can't be shared among industries as the national accounts are")
