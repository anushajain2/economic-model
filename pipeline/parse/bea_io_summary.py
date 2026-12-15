"""Who makes, buys and imports what, by summary industry. Amounts become dollars a quarter."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR

from pipeline.parse.reading import coded_sheet, one_member
from pipeline.sources import BASE_YEAR

MILLION = 1e6
FIRST_INDUSTRY = "111CA"  # heads a column in every table
VALUE_ADDED = {
    "V001": "compensation",
    "V002": "production_taxes",
    "V003": "operating_surplus",
}
_TOTALS = ("T00", "T01", "T019")


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    sheet = str(BASE_YEAR)
    make = _sheet(folder, "IOMake_Before_Redefinitions_*_Summary.xlsx", sheet)
    use = _sheet(folder, "IOUse_Before_Redefinitions_PRO_*_Summary.xlsx", sheet)
    imports = _sheet(folder, "ImportMatrices_Before_Redefinitions_SUM_*.xlsx", sheet)
    added = use.loc[[code for code in use.index if code in VALUE_ADDED]]
    bought = use.loc[[code for code in use.index if code not in VALUE_ADDED]]
    industries = [code for code in use.columns if code in make.index]
    return {
        "io_make": _long(make, "industry", "commodity"),
        "io_use": _long(bought, "commodity", "buyer"),
        "io_imports": _long(imports, "commodity", "buyer"),
        "io_value_added": _long(added[industries].rename(index=VALUE_ADDED).T, "industry", "kind"),
    }


def _sheet(folder: Path, pattern: str, sheet: str) -> pd.DataFrame:
    """One year's table without its totals. Blank cells are zero: the tables say so."""
    table = coded_sheet(one_member(folder, pattern), sheet, FIRST_INDUSTRY)
    rows = [code for code in table.index if not code.startswith(_TOTALS)]
    columns = [code for code in table.columns if not code.startswith(_TOTALS)]
    return table.loc[rows, columns].fillna(0.0) * MILLION / QUARTERS_PER_YEAR


def _long(table: pd.DataFrame, rows: str, columns: str) -> pd.DataFrame:
    named = table.rename_axis(index=rows, columns=columns)
    long = named.reset_index().melt(rows, var_name=columns, value_name="value")
    return long[[rows, columns, "value"]]
