"""Which occupations people move between when they change jobs, from month to month."""

from pathlib import Path

import pandas as pd

from pipeline.parse.reading import Columns, open_members, read_csv

_COLUMNS: Columns = {
    "home": "HRHHID",
    "home_2": "HRHHID2",
    "line": "PULINENO",
    "year": "HRYEAR4",
    "month": "HRMONTH",
    "age": "PRTAGE",
    "sex": "PESEX",
    "work": "PEMLR",
    "occupation": ("PTIO1OCD", "PEIO1OCD"),
    "same_employer": "PUIODP1",
    "weight": "PWSSWGT",
}
AT_WORK, LOOKING = (1, 2), (3, 4)
NEW_EMPLOYER = 2
MONTHS = 12
WEIGHT_UNITS = 10_000  # the files write weights without their four decimals


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    parts = []
    for name, file in open_members(folder, "*pub.csv").items():
        table = read_csv(file, _COLUMNS, name, text=("home", "home_2"))
        table["weight"] = table["weight"] / WEIGHT_UNITS
        parts.append(table[(table["occupation"] > 0) & (table["weight"] > 0)])
    return {"occupation_moves": moves_between(pd.concat(parts, ignore_index=True))}


def moves_between(people: pd.DataFrame) -> pd.DataFrame:
    """Weighted moves by old and new occupation code, staying in one's occupation included.

    A move is someone who was looking for work one month and had a job the next, or who had a
    new employer. Only people seen in two months in a row count, and sex and age must agree,
    because a home's line number can pass to someone else.
    """
    person = ["home", "home_2", "line"]
    people = people.assign(when=people["year"] * MONTHS + people["month"])
    later = people.assign(when=people["when"] - 1)
    pairs = people.merge(later, on=[*person, "when"], suffixes=("", "_next"))
    aged = pairs["age_next"] - pairs["age"]
    same = (pairs["sex"] == pairs["sex_next"]) & aged.between(0, 1)
    found_work = pairs["work"].isin(LOOKING) & pairs["work_next"].isin(AT_WORK)
    changed = (
        pairs["work"].isin(AT_WORK)
        & pairs["work_next"].isin(AT_WORK)
        & (pairs["same_employer_next"] == NEW_EMPLOYER)
    )
    moves = pairs[same & (found_work | changed)]
    found = pd.DataFrame(
        {
            "before": moves["occupation"].astype(int).astype(str).str.zfill(4),
            "after": moves["occupation_next"].astype(int).astype(str).str.zfill(4),
            "people": moves["weight"].astype(float),
        }
    )
    return found.groupby(["before", "after"], as_index=False).sum()
