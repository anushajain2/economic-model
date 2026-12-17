"""The real numbers behind each type of household, which are all the language model sees."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from ripple_engine import government, households
from ripple_engine.conventions import (
    CUSHION_BANDS,
    FLEXIBLE_GROUPS,
    MONTHS_PER_QUARTER,
    WEEKS_PER_QUARTER,
    CategoryGroup,
    FloatArray,
    Situation,
    Status,
    TypeKey,
)
from ripple_engine.measures import weighted_median
from ripple_engine.types import BoolArray, IntArray

from behaviour.types import describe, members
from pipeline.build import BaseYearData
from pipeline.labels import OCCUPATION_GROUP_NAMES

FIGURES = 3  # digits kept of every number
_STATUS = {
    Status.EMPLOYED: "working",
    Status.UNEMPLOYED: "looking for work",
    Status.RETRAINING: "in training",
    Status.GIG_PART_TIME: "doing gig work",
    Status.OUT_OF_WORKFORCE: "not working and not looking",
    Status.RETIRED: "retired",
}


@dataclass(frozen=True, eq=False)
class Homes:
    """Monthly money by household, [H] each, and what their types are made of, [H, keys]."""

    keys: IntArray
    weight: FloatArray
    money: Mapping[str, FloatArray]
    benefit: FloatArray  # unemployment benefit as a share of the main earner's lost pay
    second_benefit: FloatArray
    weeks: FloatArray  # of benefit
    second_status: IntArray  # -1 without a second adult
    second_hours: FloatArray  # a week
    nearby: FloatArray  # openings for each job-seeker in occupations like the main earner's
    groups: tuple[str, ...]  # names of occupation groups


def describe_homes(base: BaseYearData) -> Homes:
    """Work out every household's budget under today's laws."""
    data, labour, rules = base.households, base.labour, base.rules
    n, home = data.hh_weight.size, data.p_household
    rank = households.earner_rank(data)
    group = base.bridge.category_group

    working = data.p_status == Status.EMPLOYED
    in_industry = data.p_industry >= 0
    cash = data.p_wage * np.where(in_industry, labour.cash_share[data.p_industry], 1.0)
    paid = np.where(working, cash, 0.0)
    state = data.hh_state[home]
    weekly = government.weekly_benefit(cash / WEEKS_PER_QUARTER, state, rules, 1.0)
    looking = data.p_status == Status.UNEMPLOYED
    unemployment = np.where(looking, data.p_ui_weekly * WEEKS_PER_QUARTER, 0.0)

    def total(values: FloatArray) -> FloatArray:
        return np.bincount(home, weights=values, minlength=n)

    def of(place: int, values: FloatArray, default: float = 0.0) -> FloatArray:
        found = np.full(n, default)
        people = np.flatnonzero(rank == place)
        found[home[people]] = values[people]
        return found

    units = government.tax_units(data, rank)
    incomes = government.split_incomes(paid, unemployment, np.zeros(n), units, data, rules)
    tax = government.household_taxes(incomes, units, data, data.hh_state, rules).total
    spending = _spending(base)
    fixed = households.committed_total(spending, group) - data.hh_own_rent
    quarterly = {
        "main earner's pay": of(0, paid),
        "second earner's pay": of(1, paid),
        "public benefits": data.hh_public_income + total(unemployment),
        "pensions, interest and rent": data.hh_private_income,
        "help from others and other money": np.maximum(data.hh_other_means, 0),
        "taxes": tax,
        "housing": spending[:, group == CategoryGroup.HOUSING].sum(axis=1) - data.hh_own_rent,
        "other fixed costs": spending[:, group == CategoryGroup.OTHER_COMMITTED].sum(axis=1),
        "payments on debts": data.hh_min_debt_payment,
        "money given to others or put aside": np.maximum(-data.hh_other_means, 0),
    }
    for one in list(CategoryGroup)[:FLEXIBLE_GROUPS]:
        quarterly[one.name.lower()] = spending[:, group == one].sum(axis=1)
    money = {name: values / MONTHS_PER_QUARTER for name, values in quarterly.items()}
    money["savings"] = data.hh_liquid_savings
    money["credit they could still use"] = data.hh_credit_available

    cushion = households.cushion_months(data.hh_liquid_savings, fixed, data.hh_min_debt_payment)
    money["months of fixed costs that savings cover"] = np.minimum(cushion, 1_000.0)
    keys = households.fixed_keys(data, rank, labour.occupation_group)
    keys[:, TypeKey.CUSHION] = np.searchsorted(CUSHION_BANDS, cushion, side="right")

    replaced = np.divide(weekly * WEEKS_PER_QUARTER, cash, out=np.zeros_like(cash), where=cash > 0)
    near = _openings_nearby(base)
    by_person = np.where(data.p_occupation >= 0, near[data.p_occupation], near.mean())
    return Homes(
        keys=keys,
        weight=data.hh_weight,
        money=money,
        benefit=of(0, replaced),
        second_benefit=of(1, replaced),
        weeks=rules.ui_weeks[data.hh_state].astype(np.float64),
        second_status=of(1, data.p_status.astype(np.float64), -1.0).astype(np.int64),
        second_hours=of(1, data.p_hours / WEEKS_PER_QUARTER),
        nearby=of(0, by_person),
        groups=tuple(OCCUPATION_GROUP_NAMES[one] for one in base.occupation_groups),
    )


def _spending(base: BaseYearData) -> FloatArray:
    """Dollars a quarter by household and category, [H, K]."""
    data = base.households
    budget = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    found: FloatArray = budget[:, None] * data.hh_budget_shares
    return found


def _openings_nearby(base: BaseYearData) -> FloatArray:
    """Openings for each job-seeker in the occupations people usually move to, [O]."""
    data, labour, moves = base.households, base.labour, base.transitions.transitions
    n = labour.emp.shape[1]
    openings = labour.emp.T @ labour.vacancy_rate
    looking = (data.p_status == Status.UNEMPLOYED) & (data.p_occupation >= 0)
    weight = data.hh_weight[data.p_household]
    seekers = np.bincount(data.p_occupation[looking], weights=weight[looking], minlength=n)

    def reachable(values: FloatArray) -> FloatArray:
        return np.bincount(moves.rows, weights=moves.values * values[moves.cols], minlength=n)

    wide = float(openings.sum()) / max(float(seekers.sum()), 1.0)
    open_to, rivals = reachable(openings), reachable(seekers)
    found: FloatArray = np.divide(open_to, rivals, out=np.full(n, wide), where=rivals > 0)
    return found


# --- what one type is told ---


def weighted_percentile(values: FloatArray, weight: FloatArray, share: float) -> float:
    """The smallest value that at least `share` of the weight doesn't exceed."""
    order = np.argsort(values, kind="stable")
    reached = np.cumsum(weight[order])
    return float(values[order][np.searchsorted(reached, share * reached[-1])])


def rounded(value: float) -> float:
    """Three figures are enough to reason with, and easy to repeat correctly."""
    return float(f"{value:.{FIGURES}g}")


def situation_facts(key: IntArray, situation: Situation, homes: Homes) -> dict[str, Any]:
    """Typical numbers of a type's households: medians, dollars a month unless it says otherwise."""
    here = members(key, homes.keys)
    weight = homes.weight[here]

    def typical(values: FloatArray) -> float:
        return rounded(weighted_median(values[here], weight))

    facts: dict[str, Any] = {"household": describe(key, homes.groups)}
    facts["typical dollars a month"] = {
        name: typical(values) for name, values in homes.money.items() if name not in _NOT_MONTHLY
    }
    facts |= {name: typical(homes.money[name]) for name in _NOT_MONTHLY}
    facts["second adult"] = _second_adult(homes, here, situation)
    if situation in _OUT_OF_WORK:
        second = situation is Situation.SECOND_EARNER_LAID_OFF
        share = homes.second_benefit if second else homes.benefit
        covered = here & (share > 0)
        if covered.any():
            levels = {"low": 0.1, "typical": 0.5, "high": 0.9}
            facts["unemployment benefit as a share of lost pay, by state"] = {
                name: rounded(weighted_percentile(share[covered], homes.weight[covered], level))
                for name, level in levels.items()
            }
        facts["weeks that unemployment benefit lasts"] = typical(homes.weeks)
        facts["openings for each job-seeker in similar work"] = typical(homes.nearby)
    return facts


_NOT_MONTHLY = (
    "savings",
    "credit they could still use",
    "months of fixed costs that savings cover",
)
_OUT_OF_WORK = (
    Situation.MAIN_EARNER_LAID_OFF,
    Situation.SECOND_EARNER_LAID_OFF,
    Situation.BENEFITS_ENDING,
)


def can_happen(key: IntArray, situation: Situation, homes: Homes) -> bool:
    """Whether any of a type's households could be in a situation: some have no second adult."""
    if situation is not Situation.SECOND_EARNER_LAID_OFF:
        return True
    return bool((homes.second_status[members(key, homes.keys)] >= 0).any())


def _second_adult(homes: Homes, here: BoolArray, situation: Situation) -> dict[str, Any] | str:
    present = here & (homes.second_status >= 0)
    if situation is not Situation.SECOND_EARNER_LAID_OFF and (
        homes.weight[present].sum() * 2 < homes.weight[here].sum()
    ):
        return "none"
    counts = np.bincount(
        homes.second_status[present], weights=homes.weight[present], minlength=len(Status)
    )
    usual = Status(int(counts.argmax()))
    found: dict[str, Any] = {"usually": _STATUS[usual]}
    if usual is Status.EMPLOYED:
        working = present & (homes.second_status == usual)
        hours = weighted_median(homes.second_hours[working], homes.weight[working])
        found["hours a week"] = rounded(hours)
    return found


def situation_words(situation: Situation, params: Mapping[str, float]) -> str:
    """What has just happened, in plain words."""
    cut, extra = params["behaviour.example_pay_cut"], params["behaviour.example_payment"]
    fall = params["prices.fall_noticed"]
    return {
        Situation.MAIN_EARNER_LAID_OFF: "The main earner has just been laid off and is looking "
        "for work. Quarter 1 is the first three months without that pay.",
        Situation.SECOND_EARNER_LAID_OFF: "The second earner has just been laid off and is "
        "looking for work. The main earner still works. Quarter 1 is the first three months "
        "without the second earner's pay.",
        Situation.HOURS_OR_PAY_CUT: f"The main earner still works, but for {cut:.0%} less pay "
        "than before, and it looks lasting.",
        Situation.BENEFITS_ENDING: "The main earner has been out of work for months, and the "
        "unemployment benefit runs out this quarter.",
        Situation.PRICES_FALL: f"Prices in the shops are falling: things cost {fall:.1%} less "
        "than three months ago and look set to fall further. Nobody at home has lost any income.",
        Situation.ONE_OFF_PAYMENT: f"The government sends one payment worth {extra:.0%} of a "
        "month's income. There won't be another.",
        Situation.REGULAR_PAYMENT: f"Income after tax goes up by {extra:.0%}, and the extra "
        "money is expected to keep coming every month.",
    }[situation]
