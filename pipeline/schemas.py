"""What every tidy table must look like: columns, types, ranges and unique keys.

Money is in dollars a quarter and shares are fractions, as everywhere in Ripple.
"""

from enum import IntEnum

import pandas as pd
import pandera.pandas as pa
from ripple_engine.conventions import AreaType, HouseholdKind, Status, Tenure

TEXT, WHOLE, NUMBER = str, "int64", "float64"
STATE = pa.Check.str_matches(r"^\d{2}$")
SOC = pa.Check.str_matches(r"^\d{2}-\d{4}$")
POSITIVE, ANY, SHARE = pa.Check.ge(0), None, pa.Check.in_range(0, 1)


def _one_of(codes: type[IntEnum]) -> pa.Check:
    return pa.Check.isin([int(code) for code in codes])


def _table(
    key: list[str], columns: dict[str, tuple[object, pa.Check | None]], gaps: tuple[str, ...] = ()
) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            name: pa.Column(kind, check, nullable=name in gaps)
            for name, (kind, check) in columns.items()
        },
        unique=key or None,
        strict=True,
    )


_SURVEY = {"weight": (NUMBER, POSITIVE), "kind": (WHOLE, _one_of(HouseholdKind))}

SCHEMAS: dict[str, pa.DataFrameSchema] = {
    "io_make": _table(
        ["industry", "commodity"],
        {"industry": (TEXT, ANY), "commodity": (TEXT, ANY), "value": (NUMBER, ANY)},
    ),
    "io_use": _table(
        ["commodity", "buyer"],
        {"commodity": (TEXT, ANY), "buyer": (TEXT, ANY), "value": (NUMBER, ANY)},
    ),
    "io_imports": _table(
        ["commodity", "buyer"],
        {"commodity": (TEXT, ANY), "buyer": (TEXT, ANY), "value": (NUMBER, ANY)},
    ),
    "io_value_added": _table(
        ["industry", "kind"],
        {"industry": (TEXT, ANY), "kind": (TEXT, ANY), "value": (NUMBER, ANY)},
    ),
    "national_accounts": _table(
        ["series", "year"],
        {
            "series": (TEXT, ANY),
            "label": (TEXT, ANY),
            "year": (WHOLE, ANY),
            "value": (NUMBER, ANY),
        },
    ),
    "spending_bridge": _table(
        ["category", "commodity"],
        {
            "category": (TEXT, ANY),
            "commodity": (TEXT, ANY),
            "producers": (NUMBER, ANY),
            "transport": (NUMBER, ANY),
            "wholesale": (NUMBER, ANY),
            "retail": (NUMBER, ANY),
        },
    ),
    "price_parities": _table(
        ["state", "metropolitan"],
        {"state": (TEXT, STATE), "metropolitan": ("bool", ANY), "index": (NUMBER, pa.Check.gt(0))},
    ),
    "matrix_jobs": _table(
        ["industry", "occupation"],
        {"industry": (TEXT, ANY), "occupation": (TEXT, SOC), "jobs": (NUMBER, POSITIVE)},
    ),
    "wages_by_industry": _table(
        ["industry", "occupation"],
        {
            "industry": (TEXT, ANY),
            "occupation": (TEXT, SOC),
            "jobs": (NUMBER, POSITIVE),
            "wage": (NUMBER, POSITIVE),
            "missing": (TEXT, ANY),
        },
        gaps=("jobs", "wage"),
    ),
    "wages_by_state": _table(
        ["state", "occupation"],
        {
            "state": (TEXT, STATE),
            "occupation": (TEXT, SOC),
            "jobs": (NUMBER, POSITIVE),
            "wage": (NUMBER, POSITIVE),
            "missing": (TEXT, ANY),
        },
        gaps=("jobs", "wage"),
    ),
    "occupations": _table(["occupation"], {"occupation": (TEXT, SOC), "title": (TEXT, ANY)}),
    "tasks": _table(
        ["task"],
        {"task": (TEXT, ANY), "onet_occupation": (TEXT, ANY), "statement": (TEXT, ANY)},
    ),
    "task_ratings": _table(
        ["task"],
        {
            "task": (TEXT, ANY),
            "onet_occupation": (TEXT, ANY),
            "importance": (NUMBER, pa.Check.in_range(1, 5)),
            "times_a_year": (NUMBER, POSITIVE),
            "relevance": (NUMBER, SHARE),
        },
    ),
    "task_activities": _table(
        ["task", "activity"],
        {"task": (TEXT, ANY), "activity": (TEXT, ANY), "title": (TEXT, ANY)},
    ),
    "work_context": _table(
        ["onet_occupation", "element"],
        {
            "onet_occupation": (TEXT, ANY),
            "element": (TEXT, ANY),
            "value": (NUMBER, pa.Check.in_range(1, 5)),
        },
    ),
    "job_titles": _table(
        ["onet_occupation", "title"], {"onet_occupation": (TEXT, ANY), "title": (TEXT, ANY)}
    ),
    "related_occupations": _table(
        ["before", "after"], {"before": (TEXT, ANY), "after": (TEXT, ANY)}
    ),
    "occupation_moves": _table(
        ["before", "after"],
        {"before": (TEXT, ANY), "after": (TEXT, ANY), "people": (NUMBER, POSITIVE)},
    ),
    "licences": _table(
        ["census"],
        {"census": (TEXT, ANY), "workers": (NUMBER, POSITIVE), "licensed": (NUMBER, POSITIVE)},
    ),
    "leaving_work": _table(
        ["year", "industry", "public"],
        {
            "year": (WHOLE, ANY),
            "industry": (WHOLE, POSITIVE),
            "public": ("bool", ANY),
            "workers": (NUMBER, POSITIVE),
            "to_search": (NUMBER, POSITIVE),
            "lost_job": (NUMBER, POSITIVE),
        },
    ),
    "job_loss_spells": _table(
        ["year", "weeks"],
        {"year": (WHOLE, ANY), "weeks": (WHOLE, POSITIVE), "people": (NUMBER, POSITIVE)},
    ),
    "job_losers": _table(
        ["year", "industry", "public"],
        {
            "year": (WHOLE, ANY),
            "industry": (WHOLE, ANY),
            "public": ("bool", ANY),
            "looking": (NUMBER, POSITIVE),
            "lost_job": (NUMBER, POSITIVE),
        },
    ),
    "turnover": _table(
        ["industry", "measure"],
        {
            "industry": (TEXT, ANY),
            "measure": (TEXT, pa.Check.isin(["quits", "openings", "hires", "layoffs"])),
            "rate": (NUMBER, SHARE),
        },
    ),
    "company_sizes": _table(
        ["industry", "size"],
        {"industry": (TEXT, ANY), "size": (TEXT, ANY), "jobs": (NUMBER, POSITIVE)},
    ),
    "concentration": _table(
        ["industry"], {"industry": (TEXT, ANY), "top_four_share": (NUMBER, SHARE)}
    ),
    "ai_use": _table(["sector"], {"sector": (TEXT, ANY), "share": (NUMBER, SHARE)}),
    "share_ownership": _table(
        ["series", "year"], {"series": (TEXT, ANY), "year": (WHOLE, ANY), "value": (NUMBER, ANY)}
    ),
    "survey_homes": _table(
        ["home"],
        {
            "home": (TEXT, ANY),
            "weight": (NUMBER, POSITIVE),
            "state": (TEXT, STATE),
            "region": (WHOLE, pa.Check.in_range(1, 4)),
            "area": (WHOLE, _one_of(AreaType)),
            "kind": (WHOLE, _one_of(HouseholdKind)),
            "tenure": (WHOLE, _one_of(Tenure)),
            "partner": ("bool", ANY),
            "children_0_4": (WHOLE, POSITIVE),
            "children_5_12": (WHOLE, POSITIVE),
            "children_13_17": (WHOLE, POSITIVE),
            "housing_cost": (NUMBER, POSITIVE),
            "home_value": (NUMBER, POSITIVE),
            "income": (NUMBER, ANY),
        },
    ),
    "survey_adults": _table(
        [],
        {
            "home": (TEXT, ANY),
            "person_weight": (NUMBER, POSITIVE),
            "age": (WHOLE, pa.Check.ge(18)),
            "head": ("bool", ANY),
            "marital": (WHOLE, POSITIVE),
            "education": (WHOLE, POSITIVE),
            "status": (WHOLE, _one_of(Status)),
            "occupation": (TEXT, ANY),
            "industry": (TEXT, ANY),
            "employer": (WHOLE, pa.Check.in_range(0, 2)),
            "earnings": (NUMBER, ANY),
            "hours": (NUMBER, POSITIVE),
            "weeks": (NUMBER, pa.Check.in_range(0, 52)),
            "employer_insurance": ("bool", ANY),
            "medicare": ("bool", ANY),
            "medicaid": ("bool", ANY),
            "social_security": (NUMBER, POSITIVE),
            "pension": (NUMBER, POSITIVE),
            "interest": (NUMBER, ANY),
            "other_income": (NUMBER, ANY),
        },
    ),
    "occupation_codes": _table(["census"], {"census": (TEXT, ANY), "standard": (TEXT, ANY)}),
    "wealth_homes": _table(
        [],
        {
            **_SURVEY,
            "tenure": (WHOLE, _one_of(Tenure)),
            "age": (WHOLE, POSITIVE),
            "children": (WHOLE, POSITIVE),
            "education": (WHOLE, POSITIVE),
            "income": (NUMBER, ANY),
            "liquid_savings": (NUMBER, POSITIVE),
            "card_balance": (NUMBER, POSITIVE),
            "card_limit": (NUMBER, POSITIVE),
            "debt_payment": (NUMBER, POSITIVE),
            "retirement_savings": (NUMBER, POSITIVE),
            "business_income": (NUMBER, POSITIVE),
            "own_business": (NUMBER, POSITIVE),
            "dividends": (NUMBER, POSITIVE),
            "interest": (NUMBER, POSITIVE),
        },
    ),
    "savings_check": _table(
        [],
        {**_SURVEY, "region": (WHOLE, ANY), "income": (NUMBER, ANY), "savings": (NUMBER, ANY)},
    ),
    "spending_homes": _table(
        [],
        {
            **_SURVEY,
            "tenure": (WHOLE, _one_of(Tenure)),
            "region": (WHOLE, POSITIVE),
            "children": (WHOLE, POSITIVE),
            "income": (NUMBER, ANY),
            "line": (TEXT, ANY),
            "amount": (NUMBER, ANY),
            "record": (TEXT, ANY),
        },
    ),
    "consumer_prices": _table(
        ["series", "year", "month"],
        {
            "series": (TEXT, ANY),
            "year": (WHOLE, ANY),
            "month": (WHOLE, pa.Check.in_range(1, 13)),
            "value": (NUMBER, ANY),
        },
    ),
    "producer_prices": _table(
        ["series", "year", "month"],
        {
            "series": (TEXT, ANY),
            "year": (WHOLE, ANY),
            "month": (WHOLE, pa.Check.in_range(1, 13)),
            "value": (NUMBER, ANY),
        },
    ),
    "monthly_jobs": _table(
        ["industry", "year", "month"],
        {
            "industry": (TEXT, ANY),
            "year": (WHOLE, ANY),
            "month": (WHOLE, pa.Check.in_range(1, 13)),
            "jobs": (NUMBER, POSITIVE),
        },
    ),
    "monthly_spending": _table(
        ["account", "year", "month"],
        {
            "account": (TEXT, ANY),
            "year": (WHOLE, ANY),
            "month": (WHOLE, pa.Check.in_range(1, 13)),
            "value": (NUMBER, POSITIVE),
        },
    ),
    "bank_branches": _table(["year"], {"year": (WHOLE, ANY), "branches": (NUMBER, POSITIVE)}),
    "bank_tellers": _table(["year"], {"year": (WHOLE, ANY), "tellers": (NUMBER, POSITIVE)}),
    "pay_after_spells": _table(
        ["quarters_out"],
        {
            "quarters_out": (WHOLE, POSITIVE),
            "change": (NUMBER, ANY),  # in pay, as a share of the pay before
            "people": (WHOLE, pa.Check.gt(0)),
        },
    ),
    "transfers": _table(["kind"], {"kind": (TEXT, ANY), "value": (NUMBER, POSITIVE)}),
}


def check_table(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """The table, if it matches its schema and isn't empty."""
    if table.empty:
        raise ValueError(f"{name} is empty")
    return SCHEMAS[name].validate(table.reset_index(drop=True))
