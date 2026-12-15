"""Average pay by occupation, within each industry and within each state, dollars a quarter."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import QUARTERS_PER_YEAR, WEEKS_PER_QUARTER

from pipeline.parse.reading import numbers, one_member, pick, why_missing

HOURS_A_WEEK = 40  # the survey's yearly pay is hourly pay for a full-time year
_NATIONAL, _STATE = 1, 2


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    return pay_tables(pd.read_excel(one_member(folder, "all_data_M_*.xlsx"), dtype=object))


def pay_tables(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    table = pick(
        raw,
        {
            "area": "AREA",
            "area_type": "AREA_TYPE",
            "industry": "NAICS",
            "industry_level": "I_GROUP",
            "owner": "OWN_CODE",
            "occupation": "OCC_CODE",
            "title": "OCC_TITLE",
            "level": "O_GROUP",
            "jobs": "TOT_EMP",
            "yearly": "A_MEAN",
            "hourly": "H_MEAN",
        },
        "the pay survey",
    )
    table = table[table["level"].astype(str).str.lower() == "detailed"]
    yearly = numbers(table["yearly"]) / QUARTERS_PER_YEAR
    hourly = numbers(table["hourly"]) * HOURS_A_WEEK * WEEKS_PER_QUARTER
    tidy = pd.DataFrame(
        {
            "industry": table["industry"].astype(str).str.strip(),
            "state": table["area"].astype(str).str.zfill(2),
            "occupation": table["occupation"].astype(str).str.strip(),
            "jobs": numbers(table["jobs"]),
            "wage": yearly.fillna(hourly),
            "missing": why_missing(table["yearly"]),
        }
    )
    tidy["missing"] = tidy["missing"].where(tidy["wage"].isna(), "")
    kind = table["area_type"].astype(int)
    level = table["industry_level"].astype(str).str.lower()
    across = level == "cross-industry"
    national = tidy[(kind == _NATIONAL) & (across | (level == "4-digit") | (level == "sector"))]
    by_state = tidy[(kind == _STATE) & across]
    titles = table[["occupation", "title"]].astype(str).drop_duplicates("occupation")
    return {
        "wages_by_industry": _one_row_each(national.drop(columns="state"), "industry"),
        "wages_by_state": _one_row_each(by_state.drop(columns="industry"), "state"),
        "occupations": titles.sort_values("occupation"),
    }


def _one_row_each(table: pd.DataFrame, place: str) -> pd.DataFrame:
    """Where several kinds of owner are listed, keep the row with the most jobs."""
    ordered = table.sort_values([place, "occupation", "jobs"], ascending=[True, True, False])
    return ordered.drop_duplicates([place, "occupation"])[
        [place, "occupation", "jobs", "wage", "missing"]
    ]
