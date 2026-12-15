"""National totals of government payments to people, to check the households against."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR

from pipeline.parse.reading import one_member, read_csv

WEIGHT_UNIT = 100  # weights carry two implied decimals
KINDS = {
    "social_security": "SS_VAL",
    "unemployment": "UC_VAL",
    "supplement": "SSI_VAL",
    "assistance": "PAW_VAL",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    table = read_csv(
        one_member(folder, "pppub*.csv"), KINDS | {"weight": "MARSUPWT"}, "the yearly supplement"
    )
    weight = table["weight"] / WEIGHT_UNIT
    totals = [float((weight * table[kind]).sum()) / QUARTERS_PER_YEAR for kind in KINDS]
    return {"transfers": pd.DataFrame({"kind": list(KINDS), "value": totals})}
