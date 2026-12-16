"""Who owns US company shares, at home and abroad, at the end of each year."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import open_members

MILLION = 1e6
# Corporate shares held by the rest of the world, and all corporate shares issued at home.
HELD_ABROAD, ALL_SHARES = "FL263064105", "FL893064105"
# Shares of foreign companies. The published total of all shares includes those held here.
FOREIGN = "FL263164100"
TABLES = "l22[34].csv"  # the number of the table of corporate shares depends on the release


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    for file in open_members(folder, TABLES).values():
        raw = pd.read_csv(file, dtype=str)
        # A series starts with LM or FL, for a level at market value or not, then its number.
        raw.columns = ["date", *("FL" + str(name)[2:].split(".")[0] for name in raw.columns[1:])]
        if {HELD_ABROAD, ALL_SHARES} <= set(raw.columns):
            return {"share_ownership": shares_by_year(raw.loc[:, ~raw.columns.duplicated()])}
    raise ValueError("the tables of share ownership don't have both series")


def shares_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """The table lists quarters or years in its first column and one series per column."""
    period = raw["date"].astype(str)
    last = raw[period.str.endswith(("Q4", ":Q4", "-12-31")) | period.str.fullmatch(r"\d{4}")]

    def amounts(name: str) -> pd.Series:
        return pd.to_numeric(last[name], errors="coerce") * MILLION

    issued = amounts(ALL_SHARES)
    if FOREIGN in raw:
        issued = issued - amounts(FOREIGN).fillna(0.0)
    years = last["date"].str.slice(0, 4).astype("int64")
    return pd.concat(
        [
            pd.DataFrame({"series": name, "year": years, "value": values})
            for name, values in ((ALL_SHARES, issued), (HELD_ABROAD, amounts(HELD_ABROAD)))
        ]
    ).dropna()
