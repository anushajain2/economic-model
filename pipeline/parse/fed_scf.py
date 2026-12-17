"""What families own and owe. Amounts in dollars of the survey year; payments by quarter."""

from pathlib import Path

import pandas as pd
from ripple_engine.conventions import MONTHS_PER_QUARTER, QUARTERS_PER_YEAR

from pipeline import surveys
from pipeline.parse.reading import Columns, one_member, pick, read_csv

YES = 1
OWNER = 1
_SUMMARY: Columns = {
    "family": "Y1",
    "weight": "WGT",
    "age": "AGE",
    "married": "MARRIED",
    "children": "KIDS",
    "school": "EDCL",
    "home": "HOUSECL",
    "mortgage": ("NH_MORT", "MRTHEL"),
    "income": "INCOME",
    "liquid": "LIQ",
    "cards": "CCBAL",
    "payments": "TPAY",
    "mortgage_payments": "MORTPAY",
    "retirement": "RETQLIQ",
}

_ANSWERS: Columns = {
    "family": "Y1",
    "limit": "X414",
    "cards": "X413",
    # Yearly amounts on the tax return for the year before, in dollars of that year.
    "own_business": "X5704",
    "other_business": "X5714",  # partnerships, private companies, rent and trusts
    "interest": "X5708",
    "dividends": "X5710",
}


def parse(folder: Path) -> dict[str, pd.DataFrame]:
    summary = read_csv(one_member(folder, "SCFP*.csv"), _SUMMARY, "the wealth survey summary")
    full = pd.read_stata(one_member(folder, "p*i6.dta"), convert_categoricals=False)
    answers = pick(full, _ANSWERS, "the wealth survey")
    return {"wealth_homes": tidy(summary, answers)}


def tidy(summary: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Join the card limits, and undo the summary's conversion to later dollars."""
    joined = summary.merge(answers, on="family", suffixes=("", "_answered"), validate="1:1")
    owes = (joined["cards"] > 0) & (joined["cards_answered"] > 0)
    inflation = float((joined.loc[owes, "cards"] / joined.loc[owes, "cards_answered"]).median())
    partner = joined["married"] == YES
    children = joined["children"].astype("int64")
    none = pd.Series(0, index=joined.index)
    return pd.DataFrame(
        {
            "weight": joined["weight"].astype(float),
            "kind": surveys.kind_of(partner, children, none),
            "tenure": surveys.tenure_of(joined["home"] == OWNER, joined["mortgage"] > 0),
            "age": joined["age"].astype("int64"),
            "children": children,
            "education": joined["school"].astype("int64") - 1,
            "income": joined["income"] / inflation / QUARTERS_PER_YEAR,
            "liquid_savings": joined["liquid"] / inflation,
            "card_balance": joined["cards"] / inflation,
            "card_limit": joined["limit"].clip(lower=0).astype(float),
            "debt_payment": (joined["payments"] - joined["mortgage_payments"]).clip(lower=0)
            / inflation
            * MONTHS_PER_QUARTER,
            "retirement_savings": joined["retirement"] / inflation,
            "business_income": (joined["own_business"] + joined["other_business"]).clip(lower=0)
            / QUARTERS_PER_YEAR,
            "own_business": joined["own_business"].clip(lower=0) / QUARTERS_PER_YEAR,
            "dividends": joined["dividends"].clip(lower=0) / QUARTERS_PER_YEAR,
            "interest": joined["interest"].clip(lower=0) / QUARTERS_PER_YEAR,
        }
    )
