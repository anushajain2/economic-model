"""Monthly jobs by industry. Used only to check the model against past events."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import one_member, read_csv, read_series

# A series id is the survey, adjusted for seasons or not, the industry and what is counted.
_PLAIN, _ALL_EMPLOYEES = "CEU", "01"
THOUSAND = 1000


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    series = read_series(one_member(folder, "ce.data.0.AllCESSeries"), "jobs by month")
    codes = read_csv(
        one_member(folder, "ce.industry"),
        {"code": "industry_code", "industry": "naics_code"},
        "the list of industries",
        separator="\t",
        text=("code", "industry"),
    )
    names = codes.set_index(codes["code"].str.strip())["industry"].str.strip()
    ids = series["series"]
    wanted = series[ids.str.startswith(_PLAIN) & ids.str.slice(11).eq(_ALL_EMPLOYEES)]
    found = pd.DataFrame(
        {
            "industry": wanted["series"].str.slice(3, 11).map(names),
            "year": wanted["year"],
            "month": wanted["month"],
            "jobs": wanted["value"] * THOUSAND,
        }
    ).dropna()
    # Totals cover several codes, and some industries are listed again as part of a larger one.
    plain = found[found["industry"].str.fullmatch(r"\d{2,6}")]
    return {"monthly_jobs": plain.drop_duplicates(["industry", "year", "month"])}
