"""Who owns US company shares, at home and abroad, at the end of each year."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member

MILLION = 1e6
# Corporate shares held by the rest of the world, and all corporate shares issued at home.
HELD_ABROAD, ALL_SHARES = "FL263064105", "FL893064105"


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(one_member(folder, "l223.csv"), dtype=str)
    return {"share_ownership": shares_by_year(raw)}


def shares_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """The table lists quarters or years in its first column and one series per column."""
    period = raw.iloc[:, 0].astype(str)
    last = period.str.endswith(("Q4", ":Q4", "-12-31")) | period.str.fullmatch(r"\d{4}")
    rows = []
    for name in raw.columns[1:]:
        code = str(name).split(".")[0]
        if code in (HELD_ABROAD, ALL_SHARES):
            values = pd.to_numeric(raw.loc[last, name], errors="coerce") * MILLION
            years = period[last].str.slice(0, 4).astype("int64")
            rows.append(pd.DataFrame({"series": code, "year": years, "value": values}))
    if not rows:
        raise ValueError("the table of share ownership has neither series")
    return pd.concat(rows).dropna()
