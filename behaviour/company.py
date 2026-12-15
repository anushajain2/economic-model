"""What companies do with the hours and money that AI saves, industry by industry."""

from collections.abc import Mapping, Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
from pydantic import model_validator
from ripple_engine.conventions import (
    CompanyChoice,
    FloatArray,
    Level,
    ValueAdded,
)
from ripple_engine.types import ExposureArrays

from behaviour.actions import Choice, Share
from behaviour.reason import Reasoned, explained, run, spread
from behaviour.situations import rounded
from pipeline.build import BaseYearData, matched_sizes
from pipeline.crosswalks.industries import naics_to_bea
from pipeline.labels import INDUSTRY_NAMES, OCCUPATION_GROUP_NAMES
from trials.limits import ratings
from trials.llm import prompt
from trials.models import Usage
from trials.runner.adapters.base import Adapter

CUSTOMERS = "Deal With External Customers or the Public in General"
ROUNDING = 0.01  # answers are in round numbers; freed hours are scaled to exactly 1 later
LARGEST_NUDGE = 0.2  # most that measured prices may move the share passed on
FEWEST_PAIRS = 3  # industries or years needed to see a pattern
MAIN_GROUPS = 3  # occupation groups named in the facts
_FREED = (CompanyChoice.LAYOFFS, CompanyChoice.FREEZES, CompanyChoice.REDEPLOYMENT)
_SAVED = (CompanyChoice.PRICES, CompanyChoice.RAISES, CompanyChoice.INVESTMENT)


class CompanyAnswer(Choice):
    layoffs: Share
    freezes: Share
    redeployment: Share
    prices: Share
    raises: Share
    investment: Share
    tax_response: Share

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        if abs(self.layoffs + self.freezes + self.redeployment - 1) > ROUNDING:
            raise ValueError("layoffs, freezes and redeployment must add up to 1")
        if self.prices + self.raises + self.investment > 1 + ROUNDING:
            raise ValueError("prices, raises and investment can't add up to more than 1")
        return self


def concentration(table: pd.DataFrame, industries: Sequence[str]) -> FloatArray:
    """Share of sales by the four largest companies, [I]; NaN where nobody measures it.

    Averages the most detailed codes that fit each industry.
    """
    found = naics_to_bea(table)
    found = found[found["bea"] != ""]
    length = found["industry"].str.len()
    found = found[length == length.groupby(found["bea"]).transform("max")]
    means = found.groupby("bea")["top_four_share"].mean()
    return means.reindex(list(industries)).to_numpy(dtype=np.float64)


def industry_facts(base: BaseYearData, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per industry, with gaps where nothing is measured."""
    economy, labour = base.economy, base.labour
    added = economy.va.sum(axis=1)
    output = added / (1 - economy.A.sum(axis=0))
    pay = economy.va[:, ValueAdded.COMPENSATION]
    jobs = labour.emp.sum(axis=1)
    public = ratings(tables["work_context"], [CUSTOMERS], base.occupations)[:, 0]
    small = matched_sizes(tables["company_sizes"])["small"].reindex(list(base.industries))
    openings = labour.vacancy_rate
    return pd.DataFrame(
        {
            "share of sales by the four largest companies": concentration(
                tables["concentration"], base.industries
            ),
            "profit for each dollar of sales": economy.va[:, ValueAdded.OPERATING_SURPLUS] / output,
            "pay as a share of value added": pay / added,
            "share of workers who quit in a quarter": labour.quit_rate,
            "unfilled openings for each job": openings,
            "share of jobs in companies with under 20 people": small.to_numpy(),
            "how much staff deal with customers, from 0 to 1": np.divide(
                labour.emp @ public, jobs, out=np.zeros_like(jobs), where=jobs > 0
            ),
        },
        index=pd.Index(base.industries),
    )


def told(
    base: BaseYearData, exposure: ExposureArrays, row: pd.Series, place: int
) -> dict[str, Any]:
    """The facts for one prompt. Gaps are left out."""
    saved = base.labour.emp[place] * base.labour.hours * exposure.H[:, Level.CENTRAL]
    by_group = np.bincount(
        base.labour.occupation_group, weights=saved, minlength=len(base.occupation_groups)
    )
    facts: dict[str, Any] = {"industry": INDUSTRY_NAMES[base.industries[place]]}
    facts |= {str(name): rounded(float(value)) for name, value in row.dropna().items()}
    if by_group.sum() > 0:
        share = by_group / by_group.sum()
        facts["where AI could save hours"] = {
            OCCUPATION_GROUP_NAMES[base.occupation_groups[group]]: rounded(float(share[group]))
            for group in np.argsort(-share, kind="stable")[:MAIN_GROUPS]
            if share[group] > 0
        }
    return facts


def reason_company(
    adapter: Adapter, industry: str, facts: Mapping[str, Any]
) -> tuple[Reasoned[CompanyAnswer], tuple[Usage, ...]]:
    request = prompt("company", facts="\n".join(f"- {k}: {v}" for k, v in facts.items()))
    return run(adapter, industry, request, CompanyAnswer, lambda one: explained(one, facts))


def company_table(answers: Sequence[Reasoned[CompanyAnswer]]) -> FloatArray:
    """[I, choices, range]. Middle shares are scaled so that freed hours still add up to 1."""
    rows = []
    for one in answers:
        if one.needs_review:
            raise ValueError(f"a person has to review industry {one.name} first")
        rows.append([spread(one.runs, choice.name.lower()) for choice in CompanyChoice])
    table = np.array(rows)
    table[:, _FREED] /= table[:, _FREED].sum(axis=1, keepdims=True)
    table[:, _SAVED] /= np.maximum(table[:, _SAVED][..., Level.CENTRAL].sum(axis=1), 1)[
        :, None, None
    ]
    found: FloatArray = np.clip(table, 0, 1)
    return found


def odd_signs(table: FloatArray, facts: pd.DataFrame) -> list[str]:
    """Patterns across industries that go against plain sense. A person looks; nothing changes."""
    expected = (
        (CompanyChoice.PRICES, "share of sales by the four largest companies", -1,
         "industries with a few large companies pass on more of their savings"),
        (CompanyChoice.FREEZES, "share of workers who quit in a quarter", 1,
         "industries where more people quit rely less on hiring freezes"),
        (CompanyChoice.REDEPLOYMENT, "unfilled openings for each job", 1,
         "industries where staff are hard to find keep fewer of them"),
    )  # fmt: skip
    found = []
    for choice, fact, sign, problem in expected:
        pair = pd.DataFrame({"a": table[:, choice, Level.CENTRAL], "b": facts[fact].to_numpy()})
        ranks = pair.dropna().rank()
        if len(ranks) >= FEWEST_PAIRS and sign * float(ranks["a"].cov(ranks["b"])) < 0:
            found.append(problem)
    return found


def pass_through(prices: pd.Series, costs: pd.Series) -> float:
    """Share of a change in unit costs that showed up in prices: the slope of yearly growth in
    prices on yearly growth in costs. Both by year; growth in logs."""
    both = pd.DataFrame({"price": np.log(prices), "cost": np.log(costs)}).dropna().diff().dropna()
    if len(both) < FEWEST_PAIRS or both["cost"].std() == 0:
        raise ValueError("there are too few years to compare prices with costs")
    return float(both["price"].cov(both["cost"]) / both["cost"].var())


def nudge_prices(table: FloatArray, measured: FloatArray) -> FloatArray:
    """Move the share passed on toward what was measured, by at most 0.2. measured: [I], or NaN.

    Raises and investment shrink where the three would exceed 1. The whole range moves together.
    """
    found = table.copy()
    own = table[:, CompanyChoice.PRICES, Level.CENTRAL]
    wanted = np.where(np.isnan(measured), own, np.clip(measured, 0, 1))
    step = np.clip(wanted - own, -LARGEST_NUDGE, LARGEST_NUDGE)
    found[:, CompanyChoice.PRICES] = np.clip(table[:, CompanyChoice.PRICES] + step[:, None], 0, 1)
    rest = list(_SAVED[1:])
    others = found[:, rest][..., Level.CENTRAL].sum(axis=1)
    room = 1 - found[:, CompanyChoice.PRICES, Level.CENTRAL]
    scale = np.where(others > room, np.divide(room, others, out=np.ones_like(room),
                                              where=others > 0), 1.0)  # fmt: skip
    found[:, rest] *= scale[:, None, None]
    return found
