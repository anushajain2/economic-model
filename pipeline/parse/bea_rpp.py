"""Price levels in the metropolitan and other parts of each state, national average 1."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import numbers, one_member, read_csv
from pipeline.sources import BASE_YEAR
from pipeline.states import STATES

PERCENT = 100


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """States without one of the two parts are simply missing it."""
    table = read_csv(
        one_member(folder, "PARPP_PORT_*.csv"),
        {
            "place": "GeoFIPS",
            "name": "GeoName",
            "measure": "Description",
            "index": str(BASE_YEAR),
        },
        "price levels",
        text=("place", "index"),
    )
    table = table[table["measure"].astype(str).str.strip().str.lower() == "rpps: all items"]
    name = table["name"].str.lower()
    table = table[name.str.contains("metropolitan")]
    found = pd.DataFrame(
        {
            "state": table["place"].str.extract(r"(\d{2})", expand=False),
            "metropolitan": ~table["name"].str.lower().str.contains("nonmetropolitan"),
            "index": numbers(table["index"]) / PERCENT,
        }
    ).dropna()
    known = {state.code for state in STATES}
    return {"price_parities": found[found["state"].isin(known)]}
