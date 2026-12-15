"""Households and their adults: family, home, work and income. Amounts in dollars a quarter.

Serial numbers are used to join the two files and are replaced by plain counts before the
tables are saved.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import (
    MONTHS_PER_QUARTER,
    QUARTERS_PER_YEAR,
    WEEKS_PER_QUARTER,
    AreaType,
    Status,
)

from pipeline import surveys
from pipeline.parse.reading import Columns, open_members, read_csv

ADJUSTMENT_UNIT = 1e6
HOUSING_UNIT = 1
MORTGAGE, OUTRIGHT = 1, 2
ACRE_OR_MORE = (2, 3)
LARGE_BUILDINGS = (6, 7, 8, 9)  # five apartments or more
MOSTLY = 1 / 3  # the share of homes of one type that marks a whole area
REFERENCE = 20
PARTNERS = (21, 22, 23, 24)
AT_WORK = (1, 2, 4, 5)
UNEMPLOYED = 3
YES = 1
LOCAL, STATE, FEDERAL = 3, 4, 5  # class of worker
RETIREMENT_AGE, EARLY_RETIREMENT_AGE = 65, 62

_HOMES: Columns = {
    "serial": "SERIALNO",
    "state": ("STATE", "ST"),
    "puma": ("PUMA", "PUMA20"),
    "region": "REGION",
    "weight": "WGTP",
    "type": ("TYPEHUGQ", "TYPE"),
    "people": "NP",
    "tenure": "TEN",
    "rent": "GRNTP",
    "owner_cost": "SMOCP",
    "home_value": "VALP",
    "income": "HINCP",
    "building": "BLD",
    "acres": "ACR",
    "adjust_income": "ADJINC",
    "adjust_housing": "ADJHSG",
}
_PEOPLE: Columns = {
    "serial": "SERIALNO",
    "person_weight": "PWGTP",
    "age": "AGEP",
    "relation": ("RELSHIPP", "RELP"),
    "marital": "MAR",
    "school": "SCHL",
    "work": "ESR",
    "occupation": "SOCP",
    "census_occupation": "OCCP",
    "employer": "COW",
    "industry": "NAICSP",
    "wages": "WAGP",
    "own_business": "SEMP",
    "hours": "WKHP",
    "weeks": ("WKWN", "WKW"),
    "insurance": "HINS1",
    "medicare": "HINS3",
    "medicaid": "HINS4",
    "social_security": "SSP",
    "supplement": "SSIP",
    "assistance": "PAP",
    "pension": "RETP",
    "interest": "INTP",
    "other": "OIP",
    "adjust_income": "ADJINC",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    text = ("serial", "occupation", "census_occupation", "industry")
    homes = _read(folder, "psam_hus*.csv", _HOMES, ("serial", "state", "puma"))
    return tidy(homes, _read(folder, "psam_pus*.csv", _PEOPLE, text))


def _read(folder: Path, pattern: str, columns: Columns, text: tuple[str, ...]) -> pd.DataFrame:
    parts = [
        read_csv(file, columns, name, text=text)
        for name, file in open_members(folder, pattern).items()
    ]
    return pd.concat(parts, ignore_index=True)


def tidy(homes: pd.DataFrame, people: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Occupied homes with at least one adult. Group quarters are left out."""
    homes = homes[(homes["type"] == HOUSING_UNIT) & (homes["people"] > 0) & (homes["weight"] > 0)]
    adults = people[(people["age"] >= surveys.ADULT) & people["serial"].isin(homes["serial"])]
    homes = homes[homes["serial"].isin(adults["serial"])].sort_values("serial")
    homes = homes.reset_index(drop=True)
    numbers = pd.Series(homes.index.astype(str), index=homes["serial"])

    children = people[people["age"] < surveys.ADULT]
    bands = {
        "children_0_4": children["age"] <= 4,
        "children_5_12": children["age"].between(5, 12),
        "children_13_17": children["age"] >= 13,
    }
    counts = {
        name: _count(children.loc[inside, "serial"], homes["serial"])
        for name, inside in bands.items()
    }
    partner = homes["serial"].isin(people.loc[people["relation"].isin(PARTNERS), "serial"])
    n_adults = _count(adults["serial"], homes["serial"])
    cost = homes["rent"].fillna(homes["owner_cost"]).fillna(0.0)
    area = area_types(homes["state"] + homes["puma"], homes["building"], homes["acres"])
    n_children = sum(counts.values(), pd.Series(0, index=homes.index))
    table = pd.DataFrame(
        {
            "home": homes.index.astype(str),
            "weight": homes["weight"].astype(float),
            "state": homes["state"].str.zfill(2),
            "region": homes["region"].astype("int64"),
            "area": area,
            "kind": surveys.kind_of(partner, n_children, n_adults - 1 - partner.astype(int)),
            "tenure": surveys.tenure_of(
                homes["tenure"].isin([MORTGAGE, OUTRIGHT]), homes["tenure"] == MORTGAGE
            ),
            "partner": partner,
            **counts,
            "housing_cost": cost * _share(homes["adjust_housing"]) * MONTHS_PER_QUARTER,
            "home_value": homes["home_value"].fillna(0.0) * _share(homes["adjust_housing"]),
            "income": homes["income"].fillna(0.0)
            * _share(homes["adjust_income"])
            / QUARTERS_PER_YEAR,
        }
    )
    return {
        "survey_homes": table,
        "survey_adults": _adults(adults, numbers),
        "occupation_codes": occupation_codes(people),
    }


def _count(serials: pd.Series, homes: pd.Series) -> pd.Series:
    return homes.map(serials.value_counts()).fillna(0).astype("int64")


def _share(adjustment: pd.Series) -> pd.Series:
    return adjustment.astype(float) / ADJUSTMENT_UNIT


def area_types(place: pd.Series, building: pd.Series, acres: pd.Series) -> pd.Series:
    """City, suburb or rural for a whole survey area, from the homes in it.

    Rural: more than a third of homes sit on an acre or more. City: more than a third are in
    buildings with five or more apartments. Suburb: the rest.
    """
    land = acres.isin(ACRE_OR_MORE).groupby(place).transform("mean")
    flats = building.isin(LARGE_BUILDINGS).groupby(place).transform("mean")
    area = np.select([land > MOSTLY, flats > MOSTLY], [AreaType.RURAL, AreaType.CITY], 1)
    return pd.Series(area.astype("int64"), index=place.index)


def _adults(adults: pd.DataFrame, numbers: pd.Series) -> pd.DataFrame:
    money = _share(adults["adjust_income"]) / QUARTERS_PER_YEAR
    amount = adults.fillna(0.0)
    public = amount["social_security"] + amount["supplement"] + amount["assistance"]
    private = amount["pension"] + amount["interest"] + amount["other"]
    retired = (adults["age"] >= RETIREMENT_AGE) | (
        (adults["age"] >= EARLY_RETIREMENT_AGE)
        & ((amount["social_security"] > 0) | (amount["pension"] > 0))
    )
    table = pd.DataFrame(
        {
            "home": adults["serial"].map(numbers),
            "person_weight": adults["person_weight"].astype(float),
            "age": adults["age"].astype("int64"),
            "head": adults["relation"] == REFERENCE,
            "marital": adults["marital"].astype("int64") - 1,
            "education": schooling(adults["school"]),
            "status": np.select(
                [adults["work"].isin(AT_WORK), adults["work"] == UNEMPLOYED, retired],
                [Status.EMPLOYED, Status.UNEMPLOYED, Status.RETIRED],
                Status.OUT_OF_WORKFORCE,
            ).astype("int64"),
            "occupation": adults["occupation"].fillna("").str.strip(),
            "industry": adults["industry"].fillna("").str.strip(),
            "employer": np.select(
                [adults["employer"].isin([LOCAL, STATE]), adults["employer"] == FEDERAL],
                [surveys.STATE_OR_LOCAL, surveys.FEDERAL],
                surveys.PRIVATE,
            ).astype("int64"),
            "earnings": (amount["wages"] + amount["own_business"].clip(lower=0)) * money,
            "hours": amount["hours"].astype(float) * WEEKS_PER_QUARTER,
            "weeks": amount["weeks"].astype(float).clip(upper=52),
            "employer_insurance": adults["insurance"] == YES,
            "medicare": adults["medicare"] == YES,
            "medicaid": adults["medicaid"] == YES,
            "public_income": public * money,
            "private_income": private * money,
        }
    )
    order = table["home"].astype(int)
    return table.assign(order=order).sort_values("order", kind="stable").drop(columns="order")


def schooling(code: pd.Series) -> pd.Series:
    """Four levels from the survey's 24 grades."""
    grade = code.fillna(0)
    levels = np.select(
        [grade < 16, grade <= 17, grade <= 20],
        [surveys.NO_DIPLOMA, surveys.HIGH_SCHOOL, surveys.SOME_COLLEGE],
        surveys.DEGREE,
    )
    return pd.Series(levels.astype("int64"), index=code.index)


def occupation_codes(people: pd.DataFrame) -> pd.DataFrame:
    """The job code this survey uses next to the standard one, from people who have both."""
    pairs = people[["census_occupation", "occupation"]].dropna().astype(str)
    pairs.columns = pd.Index(["census", "standard"])
    for name in pairs:
        pairs[name] = pairs[name].str.strip()
    known = (pairs["census"] != "") & (pairs["standard"] != "")
    return pairs[known].drop_duplicates("census").sort_values("census")
