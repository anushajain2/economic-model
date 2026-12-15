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
    for names in accounts_names().values():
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
