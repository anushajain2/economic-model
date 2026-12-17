"""Jobs by industry and occupation in the base year. Forecast columns are dropped on the way in."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import LayoutError, drop_columns, numbers, one_member, pick
from pipeline.sources import BASE_YEAR, get_source

THOUSAND = 1e3
EMPLOYEES = "TE1200"
ALL_JOBS = "00-0000"
ROUNDING = 0.001  # most the rows below may miss of the published total

# Rows that cover every employee once. Many detailed industries aren't published, so adding up
# only those would lose one job in nine. Codes the publisher made up stand for the usual ones.
ROWS: dict[str, str] = {
    code: code
    for code in (
        "111000 112000 113000 114000 115000 211000 212000 213000 220000 230000 311000 312000 "
        "321000 322000 323000 324000 325000 326000 327000 331000 332000 333000 334000 335000 "
        "336100 336200 336300 336400 336500 336600 336900 337000 339000 420000 441000 445000 "
        "455000 481000 482000 483000 484000 485000 486000 492000 493000 512000 513200 517000 "
        "518000 523000 524000 525000 531000 532000 533000 541100 541200 541300 541400 541500 "
        "541600 541700 541800 541900 550000 561000 562000 621000 623000 624000 711000 712000 "
        "713000 721000 722000 811000 812000 813000 814000 491000 999100"
    ).split()
}
ROWS |= {
    "313-40": "313000",
    "315-60": "315000",
    "4445R0": "444000",
    "487-80": "487000",
    "521-20": "521000",
    "6110P0": "611000",  # private schools
    "6220P0": "622000",  # private hospitals
    "6110Y0": "999200",  # public schools and hospitals are part of government
    "6220Y0": "999200",
    "9992-3": "999200",
}
# One subtotal spans three industries. Its published parts go where they belong, and the rest,
# which is publishers of books, magazines and directories, to publishing.
MIXED, REST = "5136A9", "513100"
PARTS = ("513110", "516110", "516120", "516210", "519000")


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    return {"matrix_jobs": base_year_jobs(pd.read_excel(one_member(folder, "matrix.xlsx")))}


def base_year_jobs(raw: pd.DataFrame) -> pd.DataFrame:
    """Every employee's job once, by industry and detailed occupation.

    The self-employed are left out, since the table doesn't say where they work and industry pay
    doesn't cover them. They count when jobs are scaled to everyone in work.

    Occupations too small to be published are added to the others of their industry in
    proportion, so each industry has its published total.
    """
    table = drop_columns(raw, get_source("bls_nem").drop_columns, BASE_YEAR)
    found = pick(
        table,
        {
            "industry": ("Industry code", "NAICS code"),
            "occupation": ("Occupation code", "SOC code"),
            "level": "Occupation type",
            "jobs": (f"{BASE_YEAR} Employment", f"Employment, {BASE_YEAR}"),
        },
        "the employment matrix",
    )
    for column in ("industry", "occupation", "level"):
        found[column] = found[column].astype(str).str.strip()
    found["jobs"] = numbers(found["jobs"]) * THOUSAND
    found = found.dropna()
    total = found[found["occupation"] == ALL_JOBS].set_index("industry")["jobs"]
    detail = found[found["level"].str.lower() == "line item"]
    cells = detail.set_index(["industry", "occupation"])["jobs"].unstack().fillna(0.0)
    published = total.reindex(cells.index).fillna(cells.sum(axis=1))
    cells = cells.mul(published / cells.sum(axis=1), axis=0)

    rows = {code: cells.loc[code] for code in (*ROWS, *PARTS) if code in cells.index}
    if MIXED in cells.index:
        parts = cells.reindex(list(PARTS)).fillna(0.0)
        rest = (cells.loc[MIXED] - parts.sum()).clip(lower=0.0)
        left = published[MIXED] - float(parts.to_numpy().sum())
        rows[MIXED] = rest * left / rest.sum()
    names = {**ROWS, **{code: code for code in PARTS}, MIXED: REST}
    chosen = pd.DataFrame(rows).T
    added = float(chosen.to_numpy().sum())
    if EMPLOYEES in total.index and abs(added / total[EMPLOYEES] - 1) > ROUNDING:
        raise LayoutError(
            f"the industries add up to {added:,.0f} jobs, not the published {total[EMPLOYEES]:,.0f}"
        )
    chosen.index = pd.Index([names[code] for code in chosen.index])
    long = chosen.groupby(level=0).sum().rename_axis("industry").reset_index()
    tidy = long.melt(id_vars="industry", var_name="occupation", value_name="jobs")
    return tidy[tidy["jobs"] > 0].reset_index(drop=True)
