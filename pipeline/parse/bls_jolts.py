"""Usual monthly quits, openings, hires and layoffs per job, by industry."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member, read_series
from pipeline.sources import BASE_YEAR

PERCENT = 100
MEASURES = {"QU": "quits", "JO": "openings", "HI": "hires", "LD": "layoffs"}
YEARLY = 13  # the month number used for yearly averages


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """Series ids: JT, S or U, 6-digit industry, 2-digit state, 5-digit area, 2-digit size, two
    letters for the measure, then R for rates."""
    raw = read_series(one_member(folder, "jt.data.1.AllItems"), "job turnover")
    table = raw[(raw["year"] == BASE_YEAR) & (raw["month"] < YEARLY)]
    ids = table["series"]
    wanted = (
        ids.str.startswith("JTU")
        & (ids.str.slice(9, 18) == "000000000")
        & ids.str.endswith("R")
        & ids.str.slice(18, 20).isin(list(MEASURES))
    )
    table = table[wanted]
    found = pd.DataFrame(
        {
            "industry": table["series"].str.slice(3, 9),
            "measure": table["series"].str.slice(18, 20).map(MEASURES),
            "rate": table["value"] / PERCENT,
        }
    )
    usual = found.groupby(["industry", "measure"])["rate"].mean().reset_index()
    return {"turnover": usual}
