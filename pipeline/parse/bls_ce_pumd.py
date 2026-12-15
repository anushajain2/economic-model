"""What households spend in a quarter, line by line, from the interview survey."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR

from pipeline import surveys
from pipeline.parse.reading import Columns, open_members, read_csv

# Spending lines that don't overlap. Each is published in two parts, for the months that fall in
# the last and in the current calendar quarter.
LINES = (
    "FDHOME", "FDAWAY", "ALCBEV", "TOBACC", "SHELT", "UTIL", "TELEPH", "HOUSOP", "BBYDAY",
    "HOUSEQ", "APPAR", "CARTKN", "CARTKU", "OTHVEH", "GASMO", "MAINRP", "VEHINS", "VRNTLO",
    "PUBTRA", "HLTHIN", "MEDSRV", "PREDRG", "MEDSUP", "FEEADM", "TVRDIO", "OTHENT", "PERSCA",
    "READ", "EDUCA", "MISC", "LIFINS",
)  # fmt: skip
# Lines published inside a larger one, which is reduced by them.
INSIDE = {"TELEPH": "UTIL", "BBYDAY": "HOUSOP"}
MARRIED = 1
OWNERS_WITH_MORTGAGE, OWNERS = (1,), (1, 2, 3)
_ABOUT: Columns = {
    "record": "NEWID",
    "weight": "FINLWT21",
    "region": "REGION",
    "married": "MARITAL1",
    "children": "PERSLT18",
    "size": "FAM_SIZE",
    "tenure": "CUTENURE",
    "income": ("FINCBTXM", "FINCBTAX"),
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    """One row per household and spending line."""
    columns: dict[str, str | tuple[str, ...]] = dict(_ABOUT)
    for line in LINES:
        columns[f"{line}_last"], columns[f"{line}_now"] = f"{line}PQ", f"{line}CQ"
    parts = [
        read_csv(file, columns, name, text=("record",))
        for name, file in open_members(folder, "fmli*.csv").items()
    ]
    return {"spending_homes": tidy(pd.concat(parts, ignore_index=True))}


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    amounts = {
        line: raw[f"{line}_last"].fillna(0.0) + raw[f"{line}_now"].fillna(0.0) for line in LINES
    }
    for part, whole in INSIDE.items():
        amounts[whole] = amounts[whole] - amounts[part]
    partner = raw["married"] == MARRIED
    children = raw["children"].fillna(0).astype("int64")
    adults = raw["size"].astype("int64") - children
    tenure = raw["tenure"].astype(int)
    about = pd.DataFrame(
        {
            "weight": raw["weight"].astype(float),
            "kind": surveys.kind_of(partner, children, adults - 1 - partner.astype(int)),
            "tenure": surveys.tenure_of(tenure.isin(OWNERS), tenure.isin(OWNERS_WITH_MORTGAGE)),
            "region": raw["region"].fillna(0).astype("int64"),
            "children": children,
            "income": raw["income"].fillna(0.0) / QUARTERS_PER_YEAR,
            "record": raw["record"].astype(str),
        }
    )
    wide = pd.concat([about, pd.DataFrame(amounts)], axis=1)
    return wide.melt(list(about.columns), list(LINES), var_name="line", value_name="amount")
