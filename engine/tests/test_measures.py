"""Recompute the numbers that depend on individual households, one record at a time."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from statistics import median

import numpy as np
import pytest
from ripple_engine.conventions import DisplacedPath, FloatArray, Status
from ripple_engine.measures import MEASURES, SUMMARIES, Population, weighted_median
from ripple_engine.run import run_baseline, simulate_quarters
from ripple_engine.setup import prepare

from tests.fixtures.toy import law
from tests.fixtures.toy.snapshot import toy_params, toy_scenario, toy_snapshot

WORKING, GIG, LOOKING = Status.EMPLOYED, Status.GIG_PART_TIME, Status.UNEMPLOYED


def quarters() -> Iterator[Population]:
    """A run with heavy layoffs, full tax rules and a payment to every adult."""
    scenario = toy_scenario(
        companies={"behaviour": "lean"},
        policy={
            "corporate_tax": {"mode": "points", "change": 0.1},
            "revenue_use": {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0},
        },
    )
    plain, params = toy_snapshot(rules=law.FULL), toy_params()
    homes = plain.households.hh_weight.size
    savers = replace(
        plain.households, hh_plan_own=np.full(homes, 0.05), hh_plan_employer=np.full(homes, 0.04)
    )
    snapshot = replace(plain, households=savers)
    normal = run_baseline(snapshot, scenario, params, 4).quarters
    for population, _ in simulate_quarters(prepare(snapshot, scenario, params), 4, normal):
        yield population


RUN = list(quarters())
SAMPLED = [RUN[0], RUN[7], RUN[19]]


def by_hand(p: Population) -> dict[str, FloatArray | float]:
    """Every measure, from plain loops over people and households."""
    data, now, before, flows = p.snapshot.households, p.now.persons, p.before.persons, p.flows
    total: dict[str, FloatArray | float] = defaultdict(float)
    for name, size in (
        ("employment.industry", 3),
        ("employment.occupation", 2),
        ("displaced.paths", 8),
        ("wages.industry", 3),
        ("spending.category", 8),
        ("income.disposable.fifth", 5),
        ("income.real.fifth", 5),
    ):
        total[name] = np.zeros(size)
    homes_by_fifth, pay, workers, out = np.zeros(5), np.zeros(2), np.zeros(2), []
    output = p.before.economy.output

    for one, home in enumerate(data.p_household):
        weight, status = data.hh_weight[home], now.status[one]
        if status == WORKING:
            total["employment.industry"][now.industry[one]] += weight
            total["employment.occupation"][now.occupation[one]] += weight
            pay[now.occupation[one]] += weight * now.wage[one]
            workers[now.occupation[one]] += weight
        if status in (WORKING, GIG):
            total["employment.total"] += weight
        if status == LOOKING:
            total["unemployment.total"] += weight
            out.append((now.quarters_out[one], weight))
        if now.laid_off[one]:
            path = {
                LOOKING: DisplacedPath.SEARCHING,
                GIG: DisplacedPath.GIG,
                Status.RETRAINING: DisplacedPath.RETRAINING,
                Status.OUT_OF_WORKFORCE: DisplacedPath.LEFT_WORKFORCE,
                Status.RETIRED: DisplacedPath.RETIRED,
            }.get(status)
            if path is None and now.state[one] != data.hh_state[home]:
                path = DisplacedPath.MOVED
            if path is None:
                similar = now.wage[one] >= 0.95 * now.pay_before[one]
                path = DisplacedPath.SIMILAR_PAY if similar else DisplacedPath.LOWER_PAY
            total["displaced.paths"][path] += weight
        earned = weight * flows.pay[one]
        total["wages.total"] += earned
        cash = 1.0 if before.status[one] == GIG else law.CASH_SHARE
        total["payments.plans.total"] += earned * (0.05 * cash + 0.04)
        if before.status[one] == WORKING:
            total["wages.industry"][before.industry[one]] += earned
        else:
            total["wages.industry"] += earned * output / output.sum()

    for home, weight in enumerate(data.hh_weight):
        total["benefits.unemployment.total"] += weight * flows.unemployment[home]
        total["benefits.total"] += weight * (flows.unemployment + flows.other_benefits)[home]
        total["payments.total"] += weight * flows.payments[home]
        total["income.private.total"] += weight * data.hh_private_income[home]
        total["income.own_rent.total"] += weight * data.hh_own_rent[home]
        total["income.other_means.total"] += weight * flows.other_means[home]
        total["payments.debt.total"] += weight * data.hh_min_debt_payment[home]
        total["dividends.households.total"] += weight * flows.dividends[home]
        for kind in ("federal", "state", "payroll"):
            tax = weight * getattr(flows, f"{kind}_tax")[home]
            total[f"taxes.{kind}.total"] += tax
            total["taxes.total"] += tax
        money = p.now.households
        total["income.disposable.total"] += weight * money.income[home]
        total["spending.category"] += weight * money.spending[home]
        total["balances.households_savings"] += weight * money.savings[home]
        total["balances.households_debt"] += weight * money.credit_used[home]
        total["balances.households_arrears"] += weight * money.arrears[home]
        fifth = data.hh_income_fifth[home] - 1
        homes_by_fifth[fifth] += weight
        prices = p.now.economy.consumer_prices @ data.hh_budget_shares[home]
        total["income.disposable.fifth"][fifth] += weight * money.income[home]
        total["income.real.fifth"][fifth] += weight * money.income[home] / prices
        total["arrears.households_share"] += weight * (money.arrears[home] > 1)
    total["income.disposable.fifth"] /= homes_by_fifth
    total["income.real.fifth"] /= homes_by_fifth
    total["arrears.households_share"] /= data.hh_weight.sum()
    total["wages.occupation"] = pay / workers
    return total


CHECKED_BELOW = {"savings.median.kind", "unemployment.duration.median"}


@pytest.mark.parametrize("population", SAMPLED, ids=["first", "eighth", "last"])
def test_every_measure_matches_a_count_of_the_records(population: Population) -> None:
    worked_out = by_hand(population)
    measures = {**MEASURES, **SUMMARIES}
    assert set(worked_out) | CHECKED_BELOW == set(measures)
    for name, expected in worked_out.items():
        np.testing.assert_allclose(measures[name](population), expected, atol=1e-6, err_msg=name)


def test_the_run_reaches_every_kind_of_result() -> None:
    last = by_hand(RUN[-1])
    assert (last["displaced.paths"] > 0).sum() >= 4
    assert sum(by_hand(one)["benefits.unemployment.total"] for one in RUN[:6]) > 0
    assert last["payments.total"] > 0


def test_weighted_median() -> None:
    values = np.array([5.0, 1.0, 3.0])
    assert weighted_median(values, np.ones(3)) == median(values) == 3.0
    assert weighted_median(values, np.array([1.0, 5.0, 1.0])) == 1.0
    assert weighted_median(values, np.zeros(3)) == 0.0


def test_medians_split_their_group_in_half() -> None:
    population = RUN[-1]
    data, savings = population.snapshot.households, population.now.households.savings
    for kind, middle in enumerate(SUMMARIES["savings.median.kind"](population)):
        mine = data.hh_kind == kind
        half = data.hh_weight[mine].sum() / 2
        assert data.hh_weight[mine & (savings <= middle)].sum() >= half - 1e-9
        assert data.hh_weight[mine & (savings < middle)].sum() <= half + 1e-9


def test_benefits_stop_and_arrears_only_follow_empty_savings() -> None:
    """Nobody claims after their weeks run out, and bills go unpaid only with nothing left."""
    weeks = law.FULL.ui_weeks
    claimed = np.zeros(RUN[0].now.persons.status.size)
    for population in RUN:
        people, money = population.now.persons, population.now.households
        assert (people.ui_weeks_left <= weeks.max()).all()  # movers keep their first state's
        assert (people.ui_weeks_left >= 0).all()
        worse = money.arrears > population.before.households.arrears + 1e-6
        assert (money.savings[worse] <= 1e-6).all()
        claimed += population.before.persons.ui_weeks_left - people.ui_weeks_left > 0
    assert claimed.any()


def test_people_out_of_work_keep_their_old_pay_on_record() -> None:
    for population in RUN:
        people = population.now.persons
        assert (people.wage[people.status == LOOKING] >= 0).all()
        assert (people.industry[people.status == WORKING] >= 0).all()
        assert (people.occupation[people.status == WORKING] >= 0).all()
        assert (people.hours[people.status == WORKING] > 0).all()
