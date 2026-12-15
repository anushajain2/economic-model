"""National totals by series code, in dollars a quarter."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR

from pipeline.parse.reading import numbers, one_member, read_csv
from pipeline.sources import BASE_YEAR


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """Amounts are published in millions of dollars a year."""
    table = read_csv(
        one_member(folder, "NipaDataA.txt"),
        {"series": ("%SeriesCode", "SeriesCode"), "year": "Period", "value": "Value"},
        "national accounts",
        text=("series", "value"),
    )
    register = read_csv(
        one_member(folder, "SeriesRegister.txt"),
        {
            "series": ("%SeriesCode", "SeriesCode"),
            "label": "SeriesLabel",
            "metric": "MetricName",
            "scale": "DefaultScale",
        },
        "national accounts register",
        text=("series",),
    )
    dollars = register[register["metric"] == "Current Dollars"].set_index("series")
    table = table[(table["year"] <= BASE_YEAR) & table["series"].isin(dollars.index)]
    scale = 10.0 ** -table["series"].map(dollars["scale"]).astype(float)
    value = numbers(table["value"]) * scale / QUARTERS_PER_YEAR
    found = pd.DataFrame(
        {
            "series": table["series"],
            "label": table["series"].map(dollars["label"]).astype(str),
            "year": table["year"],
            "value": value,
        }
    )
    return {"national_accounts": found.dropna()}
