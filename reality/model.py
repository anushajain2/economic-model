"""What the model says about each event, from the same functions that every run uses."""

import numpy as np
from ripple_engine import io_model as io
from ripple_engine.conventions import (
    CUSHION_BANDS,
    FloatArray,
    Level,
    Situation,
)
from ripple_engine.firms import company_policy
from ripple_engine.households import committed_total, cushion_months, earner_rank, type_table
from ripple_engine.scenario import Companies
from ripple_engine.state import base_year, initial_spending
from ripple_engine.types import Snapshot


def prices_after(
    snapshot: Snapshot,
    industry: int,
    abroad: float,
    home: float | None,
    speed: float,
    quarters: int,
) -> tuple[FloatArray, FloatArray]:
    """Prices at home and abroad, [I] each, some quarters after one industry's prices change.

    abroad, home: rises as shares of the price before. home None: the industry's own price only
    follows its costs. Other industries pass on what they pay for its products, at home and from
    abroad, at the model's usual speed.
    """
    economy = snapshot.economy
    foreign = np.ones(economy.import_share.size)
    foreign[industry] += abroad
    cost = (economy.A - economy.A_dom)[industry] * abroad
    if home is not None:
        cost[industry] = 0.0
        own = np.zeros_like(cost)
        own[industry] = 1.0
        passed_on = io.price_change(economy.A_dom, own)
        rest = io.price_change(economy.A_dom, cost)
        cost[industry] = (home - rest[industry]) / passed_on[industry]
    target = 1 + io.price_change(economy.A_dom, cost)
    p = np.ones_like(target)
    for _ in range(quarters):
        p = io.adjust_prices(p, target, speed)
        if home is not None:
            p[industry] = 1 + home
    return p, foreign


def category_rises(snapshot: Snapshot, p: FloatArray, foreign: FloatArray) -> FloatArray:
    """Rise in what households pay, by spending category, [K]."""
    return (
        io.consumer_prices(
            p, snapshot.bridge.pce_to_industry, snapshot.economy.import_share, foreign
        )
        - 1
    )


def spending(snapshot: Snapshot) -> FloatArray:
    """What all households spend in a normal quarter, by category, [K]."""
    total: FloatArray = snapshot.households.hh_weight @ initial_spending(snapshot)
    return total


def content(snapshot: Snapshot, industry: int) -> FloatArray:
    """What an industry's products make up of a dollar spent on each category, [K].

    Counts what other industries use to make what households buy, at home and from abroad.
    """
    one = np.zeros(snapshot.economy.import_share.size)
    one[industry] = 1.0
    used: FloatArray = io.price_change(snapshot.economy.A, one)
    share: FloatArray = snapshot.bridge.pce_to_industry @ used
    return share


def jobs_after_spending_falls(snapshot: Snapshot, change: FloatArray) -> FloatArray:
    """Change in each industry's jobs, as a share, when real spending by category changes, [I].

    Jobs follow output, and output follows what households and the industries they buy from need.
    """
    base = base_year(snapshot)
    less = io.household_demand(
        spending(snapshot) * change, np.ones_like(change), snapshot.bridge.pce_to_industry
    )
    inverse = io.leontief_inverse(base.inputs.domestic)
    moved = io.solve_output(inverse, (1 - base.import_share) * less)
    share: FloatArray = np.divide(
        moved, base.output, out=np.zeros_like(moved), where=base.output > 0
    )
    return share


# What a cash machine does, in the words of the occupational database's tasks.
CASH_WORDS = ("cash", "check", "deposit", "withdraw", "money")


def cash_share(snapshot: Snapshot, occupation: int) -> float:
    """Share of an occupation's time that goes on tasks a cash machine does."""
    work = snapshot.exposure.task_weight
    named = np.array(
        [any(word in task.label.lower() for word in CASH_WORDS) for task in snapshot.meta.tasks]
    )
    return float(work.values[(work.cols == occupation) & named[work.rows]].sum())


def jobs_after_machines(snapshot: Snapshot, industry: int, occupation: int, growth: float) -> float:
    """Change in an occupation's jobs when machines take its cash work and its industry grows.

    growth: change in the industry's size, as a share. Companies do with the freed time what the
    model expects of that industry.
    """
    usual = Companies(behaviour="reasoned_default")
    cut = company_policy(snapshot.policies.company, usual).share_cut[industry]
    per_unit = io.labour_coefficients(
        np.ones((1, 1)),
        np.array([cash_share(snapshot, occupation)]),
        np.ones(1),
        np.array([cut]),
        np.array([True]),
    )
    return float(io.labour_needed(per_unit, np.array([1 + growth]))[0, 0]) - 1


def spent_of_payment(snapshot: Snapshot) -> tuple[FloatArray, FloatArray]:
    """Share of a one-off payment spent within a quarter, and how many households that covers.

    Both are by months of fixed costs that savings cover, [cushions].
    """
    data, bridge = snapshot.households, snapshot.bridge
    spending = initial_spending(snapshot)
    months = cushion_months(
        data.hh_liquid_savings,
        committed_total(spending, bridge.category_group) - data.hh_own_rent,
        data.hh_min_debt_payment,
    )
    types = type_table(snapshot.policies, data, earner_rank(data), snapshot.labour.occupation_group)
    share = snapshot.policies.spend_share[
        types.lookup(months), Situation.ONE_OFF_PAYMENT, 0, Level.CENTRAL
    ]
    band = np.searchsorted(CUSHION_BANDS, months, side="right")
    size = len(CUSHION_BANDS) + 1
    total = np.bincount(band, weights=data.hh_weight, minlength=size)
    spent = np.bincount(band, weights=data.hh_weight * share, minlength=size)
    return np.divide(spent, total, out=np.full(size, np.nan), where=total > 0), total
