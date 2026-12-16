"""Real spending by kind and month. Used only to check the model against past events."""

from pathlib import Path

import pandas as pd

from pipeline.crosswalks.spending import accounts_names
from pipeline.parse.reading import LayoutError, numbers, one_member, read_csv

# The monthly table of real spending by kind. Other tables reuse some of its names.
SPENDING_TABLE = "T20806:"


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """Spending in the prices of one year, for the kinds that Ripple's categories are made of."""
    table = read_csv(
        one_member(folder, "NipaDataM.txt"),
        {"series": ("%SeriesCode", "SeriesCode"), "period": "Period", "value": "Value"},
        "monthly national accounts",
        text=("series", "period", "value"),
    )
    register = read_csv(
        one_member(folder, "SeriesRegister.txt"),
        {
            "series": ("%SeriesCode", "SeriesCode"),
            "label": "SeriesLabel",
            "metric": "MetricName",
            "tables": "TableId:LineNo",
        },
        "national accounts register",
        text=("series", "tables"),
    )
    real = register[
        register["metric"].str.startswith("Chained Dollars")
        & register["series"].isin(table["series"])
        & register["tables"].str.contains(SPENDING_TABLE, regex=False, na=False)
    ]
    short = real["label"].str.split(":").str[-1].str.strip()
    wanted = sorted({name for names in accounts_names().values() for name in names})
    found = []
    for name in wanted:
        codes = real["series"][short.str.lower() == name.lower()].unique()
        if len(codes) != 1:
            raise LayoutError(f"{len(codes)} monthly series are called {name}, not one")
        mine = table[table["series"] == codes[0]]
        found.append(
            pd.DataFrame(
                {
                    "account": name,
                    "year": mine["period"].str.slice(0, 4).astype("int64"),
                    "month": mine["period"].str.slice(5).astype("int64"),
                    "value": numbers(mine["value"]),
                }
            )
        )
    return {"monthly_spending": pd.concat(found, ignore_index=True).dropna()}
