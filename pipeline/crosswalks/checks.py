"""Rules every crosswalk must keep: totals don't change, and what didn't match is reported."""

from pathlib import Path

import pandas as pd

MOST_UNMATCHED = 0.005  # share of the total


class CrosswalkError(ValueError):
    """Codes couldn't be matched well enough."""


def matched(
    table: pd.DataFrame, code: str, value: str, name: str, reports: Path | None = None
) -> pd.DataFrame:
    """Rows with a code, scaled up so the total stays the same.

    Writes what didn't match to `unmatched_<name>.csv`, and raises if it is over 0.5%.
    """
    known = (table[code] != "") & table[code].notna()
    total, lost = float(table[value].sum()), float(table.loc[~known, value].sum())
    if reports is not None:
        reports.mkdir(parents=True, exist_ok=True)
        table[~known].to_csv(reports / f"unmatched_{name}.csv", index=False)
    if total <= 0 or lost > MOST_UNMATCHED * total:
        raise CrosswalkError(f"{name}: {lost:,.0f} of {total:,.0f} has no matching code")
    kept = table[known].copy()
    kept[value] = kept[value] * (total / (total - lost))
    return kept
