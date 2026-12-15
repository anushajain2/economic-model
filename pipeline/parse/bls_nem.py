"""Jobs by industry and occupation in the base year. Forecast columns are dropped on the way in."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import drop_columns, numbers, one_member, pick
from pipeline.sources import BASE_YEAR, get_source

THOUSAND = 1e3


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    return {"matrix_jobs": base_year_jobs(pd.read_excel(one_member(folder, "matrix.xlsx")))}


def base_year_jobs(raw: pd.DataFrame) -> pd.DataFrame:
    """Detailed industries and occupations only, so no job is counted twice."""
    table = drop_columns(raw, get_source("bls_nem").drop_columns, BASE_YEAR)
    found = pick(
        table,
        {
            "industry": ("Industry code", "NAICS code"),
            "industry_type": "Industry type",
            "occupation": ("Occupation code", "SOC code"),
            "occupation_type": "Occupation type",
            "jobs": (f"{BASE_YEAR} Employment", f"Employment, {BASE_YEAR}"),
        },
        "the employment matrix",
    )
    detailed = (found["industry_type"].astype(str).str.lower() == "line item") & (
        found["occupation_type"].astype(str).str.lower() == "line item"
    )
    found = found[detailed]
    return pd.DataFrame(
        {
            "industry": found["industry"].astype(str).str.strip(),
            "occupation": found["occupation"].astype(str).str.strip(),
            "jobs": numbers(found["jobs"]) * THOUSAND,
        }
    ).dropna()
