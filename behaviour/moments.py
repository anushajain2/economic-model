"""What surveys show people did, measured by Ripple from the raw records."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import (
    AGE_BANDS,
    CUSHION_BANDS,
    MONTHS_PER_QUARTER,
    WEEKS_PER_QUARTER,
    FloatArray,
    HouseholdKind,
)
from ripple_engine.types import IntArray

from pipeline import surveys
from pipeline.parse.reading import Columns, open_members, read_csv

# 2021 is left out because emergency benefits were still being paid for most of it.
CALIBRATION_YEARS = (2023,)
HELD_OUT = 2022  # kept aside to check the result, and never used to set it
SPELLS = (1, 2, 4)  # quarters out of work at which each band after the first starts
MARGIN = 1.96  # sampling errors on either side of a survey average
FEWEST = 30  # people behind a share worth using


class HeldOutYearError(ValueError):
    """Calibration asked for the year that is kept aside to check it."""


@dataclass(frozen=True, eq=False)
class Moments:
    """Shares by cell, NaN where too few people were seen. Margins are zero for simulations.

    finding: unemployed people with a job three months later, [kinds, ages, spells].
    leaving: unemployed people who had stopped looking three months later, [ages, spells].
    spending_cut: fall in flexible spending when someone at home loses a job, [cushions].
    """

    finding: FloatArray
    leaving: FloatArray
    spending_cut: FloatArray
    finding_margin: FloatArray
    leaving_margin: FloatArray
    spending_margin: FloatArray


def check_years(years: Sequence[int]) -> None:
    if HELD_OUT in years:
        raise HeldOutYearError(f"{HELD_OUT} is kept aside to check the result")


def spell_band(quarters: IntArray) -> IntArray:
    found: IntArray = np.searchsorted(SPELLS, quarters, side="right")
    return found


def age_band(age: IntArray) -> IntArray:
    found: IntArray = np.searchsorted(AGE_BANDS, age, side="right")
    return found


def shares(
    cells: tuple[IntArray, ...], happened: FloatArray, weight: FloatArray, shape: tuple[int, ...]
) -> tuple[FloatArray, FloatArray]:
    """Weighted share for which something happened, and its margin, by cell.

    margin = 1.96 x sqrt(p (1 - p) / n), where n is the number of people the weights are worth:
    (sum of weights)^2 / sum of squared weights. Cells worth fewer than 30 people are NaN.
    """
    place = np.ravel_multi_index(cells, shape)
    size = int(np.prod(shape))
    total = np.bincount(place, weights=weight, minlength=size)
    hits = np.bincount(place, weights=weight * happened, minlength=size)
    squares = np.bincount(place, weights=weight**2, minlength=size)
    worth = np.divide(total**2, squares, out=np.zeros(size), where=squares > 0)
    enough = worth >= FEWEST
    share = np.divide(hits, total, out=np.full(size, np.nan), where=enough)
    # A share of exactly 0 or 1 still has a margin: half a person more or less.
    inside = np.clip(share, 0.5 / np.maximum(worth, 1), 1 - 0.5 / np.maximum(worth, 1))
    margin = MARGIN * np.sqrt(inside * (1 - inside) / np.where(enough, worth, np.nan))
    return share.reshape(shape), margin.reshape(shape)


# --- finding work and giving up: the monthly job survey ---

_PEOPLE = {
    "home": "HRHHID",
    "home_2": "HRHHID2",
    "line": "PULINENO",
    "year": "HRYEAR4",
    "month": "HRMONTH",
    "age": "PRTAGE",
    "sex": "PESEX",
    "work": "PEMLR",
    "weeks": "PRUNEDUR",
    "spouse": "PESPOUSE",
    "cohabits": "PECOHAB",
    "weight": "PWSSWGT",
}
_AT_WORK, _LOOKING, _NEITHER = (1, 2), (3, 4), (5, 6, 7)
_MONTHS = 12


def read_people(folder: Path, years: Sequence[int]) -> pd.DataFrame:
    """Everyone in the survey in these years, children included."""
    parts = []
    for name, file in open_members(folder, "*pub.csv").items():
        table = read_csv(file, _PEOPLE, name, text=("home", "home_2"))
        parts.append(table[table["year"].isin(years) & (table["age"] >= 0)])
    return pd.concat(parts, ignore_index=True)


def after_three_months(people: pd.DataFrame) -> pd.DataFrame:
    """Unemployed adults seen again three months later: their cell, weight and what happened.

    Sex and age must agree, because a home's line number can pass to someone else.
    """
    home = ["home", "home_2", "year", "month"]
    people = people.assign(
        child=people["age"] < surveys.ADULT,
        coupled=(people["spouse"] > 0) | (people["cohabits"] > 0),
    )
    everyone = people.groupby(home).agg(
        size=("age", "size"), children=("child", "sum"), partner=("coupled", "any")
    )
    adults = everyone["size"] - everyone["children"]
    others = adults - 1 - everyone["partner"].astype(int)
    everyone["kind"] = surveys.kind_of(everyone["partner"], everyone["children"], others)
    people = people.join(everyone["kind"], on=home)
    people["when"] = people["year"] * _MONTHS + people["month"]

    person = ["home", "home_2", "line", "when"]
    start = people[people["work"].isin(_LOOKING) & ~people["child"] & (people["weight"] > 0)]
    later = people.assign(when=people["when"] - MONTHS_PER_QUARTER)
    seen = start.merge(later[[*person, "age", "sex", "work"]], on=person, suffixes=("", "_later"))
    same = (seen["sex"] == seen["sex_later"]) & (seen["age_later"] - seen["age"]).between(0, 1)
    seen = seen[same]
    quarters = (seen["weeks"].clip(lower=0) // WEEKS_PER_QUARTER).to_numpy(dtype=np.int64)
    return pd.DataFrame(
        {
            "kind": seen["kind"].to_numpy(dtype=np.int64),
            "age": age_band(seen["age"].to_numpy(dtype=np.int64)),
            "spell": spell_band(quarters),
            "weight": seen["weight"].to_numpy(dtype=np.float64),
            "found": seen["work_later"].isin(_AT_WORK).to_numpy(dtype=np.float64),
            "left": seen["work_later"].isin(_NEITHER).to_numpy(dtype=np.float64),
        }
    )


# --- spending after losing a job: the interview survey ---

# Kinds of spending that can be cut within a year.
_FLEXIBLE = ("FDHOME", "FDAWAY", "ALCBEV", "TOBACC", "HOUSEQ", "APPAR", "GASMO", "PUBTRA",
             "VRNTLO", "FEEADM", "TVRDIO", "OTHENT", "PERSCA", "READ", "MISC")  # fmt: skip
_FIXED = ("SHELT", "UTIL", "VEHINS", "HLTHIN", "EDUCA", "LIFINS")
NO_WORK_FOUND = 5  # why someone didn't work in the past year
_HOMES: Columns = {
    "record": "NEWID",
    "weight": "FINLWT21",
    "why_1": "INCNONW1",
    "why_2": "INCNONW2",
    "savings": ("LIQUDYRX", "LIQUIDYR"),
}


def read_homes(folder: Path) -> pd.DataFrame:
    """One row per household and interview, in dollars a quarter."""
    columns: dict[str, str | tuple[str, ...]] = dict(_HOMES)
    for line in (*_FLEXIBLE, *_FIXED):
        columns[f"{line}_last"], columns[f"{line}_now"] = f"{line}PQ", f"{line}CQ"
    raw = pd.concat(
        [
            read_csv(file, columns, name, text=("record",))
            for name, file in open_members(folder, "fmli*.csv").items()
        ],
        ignore_index=True,
    )

    def total(lines: Sequence[str]) -> pd.Series:
        return raw[[f"{one}_{part}" for one in lines for part in ("last", "now")]].sum(axis=1)

    record = raw["record"].str.strip()
    return pd.DataFrame(
        {
            "home": record.str[:-1],
            "interview": record.str[-1].astype(int),
            "weight": raw["weight"].astype(float),
            "no_work": (raw["why_1"] == NO_WORK_FOUND) | (raw["why_2"] == NO_WORK_FOUND),
            "savings": raw["savings"],
            "flexible": total(_FLEXIBLE),
            "fixed": total(_FIXED),
        }
    ).drop_duplicates(["home", "interview"])


def spending_after_job_loss(homes: pd.DataFrame, seed: int, draws: int = 500) -> FloatArray:
    """Fall in flexible spending and its margin, by months of fixed costs covered, [2, cushions].

    Compares each household's first and last interview. fall = 1 - (change among those where
    someone could no longer find work) / (change among everyone else), so price rises and seasons
    cancel out. The margin comes from redrawing households.
    """
    ordered = homes.sort_values(["home", "interview"])
    first = ordered.drop_duplicates("home").set_index("home")
    last = ordered.drop_duplicates("home", keep="last").set_index("home")
    both = (first["interview"] < last["interview"]) & ~first["no_work"]
    savings = first["savings"].fillna(last["savings"])
    both &= savings.notna() & (first["fixed"] > 0)
    months = savings[both] / (first.loc[both, "fixed"] / MONTHS_PER_QUARTER)
    band = np.searchsorted(CUSHION_BANDS, months, side="right")
    weight = first.loc[both, "weight"].to_numpy()
    before, after = (one.loc[both, "flexible"].to_numpy() * weight for one in (first, last))
    lost = last.loc[both, "no_work"].to_numpy()
    rng = np.random.default_rng(seed)
    result = np.full((2, len(CUSHION_BANDS) + 1), np.nan)
    for one in range(result.shape[1]):
        hit, rest = np.flatnonzero((band == one) & lost), np.flatnonzero((band == one) & ~lost)
        if min(hit.size, rest.size) < FEWEST:
            continue

        def fall(a: IntArray, b: IntArray) -> float:
            return float(1 - after[a].sum() / before[a].sum() * before[b].sum() / after[b].sum())

        drawn = [fall(rng.choice(hit, hit.size), rng.choice(rest, rest.size)) for _ in range(draws)]
        result[:, one] = fall(hit, rest), MARGIN * float(np.std(drawn))
    return result


def measure(people: pd.DataFrame, homes: pd.DataFrame | None, seed: int) -> Moments:
    """All moments from survey records. homes: None where that survey isn't at hand."""
    seen = after_three_months(people)
    kind, age, spell = (seen[name].to_numpy() for name in ("kind", "age", "spell"))
    weight = seen["weight"].to_numpy()
    ages, spells = len(AGE_BANDS) + 1, len(SPELLS) + 1
    finding = shares(
        (kind, age, spell), seen["found"].to_numpy(), weight, (len(HouseholdKind), ages, spells)
    )
    leaving = shares((age, spell), seen["left"].to_numpy(), weight, (ages, spells))
    cut = (
        np.full((2, len(CUSHION_BANDS) + 1), np.nan)
        if homes is None
        else spending_after_job_loss(homes, seed)
    )
    return Moments(finding[0], leaving[0], cut[0], finding[1], leaving[1], cut[1])


def for_calibration(
    jobs: Path, spending: Path | None, seed: int, years: Sequence[int] = CALIBRATION_YEARS
) -> Moments:
    """Raises if asked for the held-out year."""
    check_years(years)
    homes = None if spending is None else read_homes(spending)
    return measure(read_people(jobs, years), homes, seed)


def for_checking(jobs: Path, seed: int) -> Moments:
    """The held-out year, for `held_out_check` and nothing else."""
    return measure(read_people(jobs, (HELD_OUT,)), None, seed)
