"""How much of each industry's sales its four largest companies make."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import numbers, one_member, read_csv

PERCENT = 100
FOUR_LARGEST = "804"


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """The table lists sales of the 4, 8, 20 and 50 largest as separate rows."""
    table = read_csv(
        one_member(folder, "EC*SIZECONCEN.dat"),
        {
            "industry": ("NAICS2022", "NAICS2017"),
            "group": ("CONCENFI", "CONCENFI_LABEL"),
            "share": "RCPCONCEN",
        },
        "sales concentration",
        separator="|",
        text=("industry", "group", "share"),
    )
    table = table[table["group"].str.strip() == FOUR_LARGEST]
    found = pd.DataFrame(
        {
            "industry": table["industry"].str.strip(),
            "top_four_share": numbers(table["share"]) / PERCENT,
        }
    )
    return {"concentration": found.dropna().drop_duplicates("industry")}
