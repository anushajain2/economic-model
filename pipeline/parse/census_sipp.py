"""Savings by kind of household, and how pay changes after time out of work."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import MONTHS_PER_QUARTER

from pipeline import surveys
from pipeline.parse.reading import Columns, one_member, read_csv

DECEMBER = 12
REFERENCE = (1, 2)
PARTNERS = (3, 4)
WITH_JOB_ALL_MONTH = 1
NO_JOB = (6, 7, 8)
FEWEST_PEOPLE = 30  # for an average worth using
_COLUMNS: Columns = {
    "home": "SSUID",
    "address": "SHHADID",
    "person": "PNUM",
    "month": "MONTHCODE",
    "weight": "WPFINWGT",
    "age": "TAGE",
    "relation": "ERELRPE",
    "region": ("TEHC_REGION", "GEREG"),
    "work": "RMESR",
    "earnings": "TPEARN",
    "income": "THTOTINC",
    "savings": "THVAL_BANK",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    people = read_csv(
        one_member(folder, "pu*.csv"), _COLUMNS, "the income survey", separator="|", text=("home",)
    )
    return {"savings_check": savings(people), "pay_after_spells": pay_after_spells(people)}


def savings(people: pd.DataFrame) -> pd.DataFrame:
    """One row per household, as it was in December."""
    now = people[people["month"] == DECEMBER].copy()
    now["key"] = now["home"] + "-" + now["address"].astype(str)
    adult = now["age"] >= surveys.ADULT
    adults = now[adult].groupby("key").size()
    children = now[~adult].groupby("key").size()
    couples = now.loc[now["relation"].isin(PARTNERS), "key"].unique()
    heads = now[now["relation"].isin(REFERENCE)].drop_duplicates("key").set_index("key")
    partner = pd.Series(heads.index.isin(couples), index=heads.index)
    n_children = children.reindex(heads.index, fill_value=0)
    others = adults.reindex(heads.index, fill_value=1) - 1 - partner.astype(int)
    return pd.DataFrame(
        {
            "weight": heads["weight"].astype(float),
            "kind": surveys.kind_of(partner, n_children, others),
            "region": heads["region"].fillna(0).astype("int64"),
            "income": heads["income"].fillna(0.0).astype(float) * MONTHS_PER_QUARTER,
            "savings": heads["savings"].fillna(0.0).astype(float),
        }
    ).dropna()


def pay_after_spells(people: pd.DataFrame) -> pd.DataFrame:
    """Change in monthly pay between the last month before and the first full month after time
    without a job, by quarters out of work. Groups too small to trust are left out."""
    rows = []
    ordered = people.sort_values(["home", "person", "month"])
    for _, months in ordered.groupby(["home", "person"], sort=False):
        work, pay = months["work"].to_numpy(), months["earnings"].fillna(0).to_numpy()
        before, out = 0.0, 0
        for status, earned in zip(work, pay, strict=True):
            if status in NO_JOB:
                out += 1
            elif status == WITH_JOB_ALL_MONTH and earned > 0:
                if out and before:
                    rows.append((out // MONTHS_PER_QUARTER, earned / before - 1))
                before, out = float(earned), 0
    found = pd.DataFrame(rows, columns=["quarters_out", "change"])
    summary = found.groupby("quarters_out")["change"].agg(["median", "size"]).reset_index()
    summary.columns = pd.Index(["quarters_out", "change", "people"])
    return summary[summary["people"] >= FEWEST_PEOPLE]
