"""Bank branches by year. Used only to check the model against past events."""

import json
from pathlib import Path

import pandas as pd

from pipeline.parse.reading import LayoutError, one_member

EVERYWHERE = "All States and Territories"


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """The reply lists branches by state and kind of bank: commercial banks and savings banks."""
    reply = json.load(one_member(folder, "summary"))
    rows = [row["data"] for row in reply["data"]]
    if len(rows) < reply["meta"]["total"]:
        raise LayoutError("the list of bank branches was cut short")
    table = pd.DataFrame(rows)
    if missing := {"YEAR", "BRANCHES"} - set(table.columns):
        raise LayoutError(f"bank branches have no {', '.join(sorted(missing))}")
    if "STNAME" in table and (table["STNAME"] == EVERYWHERE).any():
        table = table[table["STNAME"] == EVERYWHERE]  # the list has states and totals together
    table = table.assign(year=table["YEAR"].astype(int), branches=table["BRANCHES"].astype(float))
    return {"bank_branches": table.groupby("year")[["branches"]].sum().reset_index()}
