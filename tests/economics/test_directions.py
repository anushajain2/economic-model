"""Which way results must move when one setting changes, run end to end on the toy economy."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ripple_engine import io_model as io
from ripple_engine.government import corporate_tax
from ripple_engine.run import run, run_baseline, simulate
from ripple_engine.setup import Channels, prepare
from ripple_engine.state import base_year
from ripple_engine.types import RunResult, Snapshot

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

pytestmark = pytest.mark.economics

SMALL = toy_snapshot()
MANY = toy_snapshot(copies=20)  # enough people for luck to even out
NO_AI = scenario_dict()["ai"] | {"spread": 0.0}
TO_ADULTS = {"equal_payment_per_adult": 1.0, "deficit_reduction": 0.0}
LESS_THAN_A_DOLLAR = 1.0
share = st.floats(0.0, 1.0)


def result(snapshot: Snapshot = SMALL, **changes: object) -> RunResult:
    return run(snapshot, toy_scenario(**changes), toy_params(), seed=1)


def test_lean_companies_cut_jobs_and_growing_ones_cut_prices() -> None:
    lean, grow = (
        result(MANY, companies={"behaviour": name}).diff for name in ("lean", "grow")
    )  # fmt: skip
    assert lean["layoffs.ai.industry"].sum() > grow["layoffs.ai.industry"].sum()
    assert (lean["prices.category"][-1] > grow["prices.category"][-1]).all()
    assert (grow["prices.category"][-1] < 0).all()
    assert lean["savings.kept.total"][-1] > grow["savings.kept.total"][-1]
    # Counted over the whole run, because profit also depends on what people can still buy.
    assert lean["profits.total"].sum() > grow["profits.total"].sum()
    assert grow["income.real.fifth"][-4:].mean() > lean["income.real.fifth"][-4:].mean()


def test_automation_in_one_industry_costs_jobs_in_the_others() -> None:
    """Only Services can use AI here. Farm and Factory sell to it and to the people it lays off.

    Both sell less, but stop hiring before they lay anyone off, and those laid off elsewhere take
    up old vacancies. Jobs are therefore compared with a run where spending is held steady.
    """
    only_services = replace(
        MANY,
        exposure=replace(
            MANY.exposure,
            kappa=np.array([0.0, 0.0, 1.0]),
            kappa_low=np.array([0.0, 0.0, 0.8]),
            kappa_high=np.array([0.0, 0.0, 1.0]),
            adoption_today=np.array([0.0, 0.0, 0.2]),
        ),
    )
    scenario, params = toy_scenario(companies={"behaviour": "lean"}), toy_params()
    normal = run_baseline(only_services, scenario, params, 1, keep_spending=True)
    with_it, without = (
        simulate(
            prepare(only_services, scenario, params, Channels(spending=on)), 1, normal.quarters
        )
        for on in (True, False)
    )
    others = [toy.FARM, toy.FACTORY]
    assert (with_it["freed_hours.industry"][:, others] == 0).all()
    output = with_it["output.industry"] - normal.series["output.industry"]
    assert (output[-4:, others] < 0).all()
    jobs = with_it["employment.industry"] - without["employment.industry"]
    assert (jobs[-4:].mean(axis=0) < 0).all()


def test_a_dividend_moves_money_from_owners_to_the_lowest_fifth() -> None:
    tax = {"corporate_tax": {"mode": "relative", "change": 0.2}}
    without = result(MANY).diff
    paid = result(MANY, policy=tax | {"revenue_use": TO_ADULTS}).diff
    lowest = [one["income.disposable.fifth"][:, 0] for one in (without, paid)]
    assert lowest[1].mean() > lowest[0].mean()
    # Every household owns a fixed share of companies, so a smaller total is less for each.
    # The first quarter's dividends come from profit made before the change.
    total = [one["dividends.households.total"][1:] for one in (without, paid)]
    assert (total[1] < total[0]).all()


def test_the_first_dividend_costs_the_government_nothing() -> None:
    policy = {"corporate_tax": {"mode": "relative", "change": 0.2}, "revenue_use": TO_ADULTS}
    found = result(ai=NO_AI, policy=policy).diff
    raised = found["taxes.corporate.total"][0]
    assert raised > 0
    assert found["payments.total"][0] == pytest.approx(raised, abs=LESS_THAN_A_DOLLAR)


def test_less_spending_on_services_reaches_every_industry() -> None:
    """The whole chain on the real arrays, from demand to jobs, against numbers worked by hand."""
    base = base_year(SMALL)
    less = np.array([0.0, 0.0, 30 * toy.DOLLARS_PER_UNIT])
    demand = replace(base.demand, consumption=base.demand.consumption - less)
    output = io.solve_output(
        io.leontief_inverse(base.inputs.domestic),
        io.domestic_final_demand(demand, base.import_share),
    )
    np.testing.assert_allclose(
        (output - base.output) / toy.DOLLARS_PER_UNIT, [-1.0889, -4.9002, -38.1125], atol=5e-5
    )
    jobs = io.labour_needed(base.workers_per_output, output - base.output).sum(axis=1)
    np.testing.assert_allclose(jobs, [-2.18, -7.35, -152.45], atol=5e-3)


@given(st.tuples(st.floats(-0.5, 0), st.floats(-0.5, 0), st.floats(-0.5, 0)))
def test_cheaper_goods_alone_never_make_anyone_poorer(cuts: tuple[float, float, float]) -> None:
    """With the same money, every household can buy as much as before or more."""
    prices = np.maximum(1 + io.price_change(toy.A, np.array(cuts) * toy.VALUE_ADDED), 0.05)
    by_category = io.consumer_prices(
        prices, SMALL.bridge.pce_to_industry, toy.NO_IMPORTS, np.ones(3)
    )
    assert (by_category <= 1 + 1e-12).all()
    assert (SMALL.households.hh_budget_shares @ by_category <= 1 + 1e-12).all()


# --- more of one setting never moves its own result the wrong way ---


@settings(max_examples=25, deadline=None)
@given(share, share)
def test_passing_on_more_savings_never_raises_prices(first: float, second: float) -> None:
    """Judged in the first quarter, before anyone has reacted to the new prices."""

    def prices(passed_on: float) -> np.ndarray:
        shares = {"layoffs": 0.3, "freezes": 0.3, "redeployment": 0.4,
                  "prices": passed_on, "raises": 0.0, "investment": 0.0}  # fmt: skip
        return result(companies={"behaviour": "custom", "custom": shares}).scenario[
            "prices.category"
        ][0]

    low, high = sorted((first, second))
    assert (prices(high) <= prices(low) + 1e-12).all()


@settings(max_examples=25, deadline=None)
@given(share, share)
def test_a_larger_payment_never_takes_from_the_lowest_fifth(first: float, second: float) -> None:
    def income(paid: float) -> float:
        use = {"equal_payment_per_adult": paid, "deficit_reduction": 1 - paid}
        policy = {"corporate_tax": {"mode": "points", "change": 0.1}, "revenue_use": use}
        return float(result(policy=policy).scenario["income.disposable.fifth"][0, 0])

    low, high = sorted((first, second))
    assert income(high) >= income(low) - 1e-6


@settings(max_examples=25, deadline=None)
@given(st.floats(0.5, 2.0), st.floats(0.5, 2.0))
def test_more_generous_benefits_never_pay_out_less(first: float, second: float) -> None:
    """Judged while the same people are out of work. Later, they may wait for a better job."""

    def paid(scale: float) -> float:
        policy = {"unemployment_benefits": {"formula_scale": scale}}
        return float(result(policy=policy).scenario["benefits.unemployment.total"][0])

    low, high = sorted((first, second))
    assert paid(high) >= paid(low) - 1e-6


@settings(max_examples=25, deadline=None)
@given(st.floats(0.0, 0.2), st.floats(0.0, 0.2))
def test_a_higher_tax_on_profits_raises_money_and_lowers_dividends(
    first: float, second: float
) -> None:
    def taxed(change: float) -> dict[str, np.ndarray]:
        tax = {"corporate_tax": {"mode": "points", "change": change}}
        return dict(result(ai=NO_AI, policy=tax).scenario)

    low, high = (taxed(one) for one in sorted((first, second)))
    name = "taxes.corporate.total"
    assert high[name][0] >= low[name][0] - LESS_THAN_A_DOLLAR
    assert high["dividends.total"][1] <= low["dividends.total"][1] + LESS_THAN_A_DOLLAR
    profit = np.array([100.0, -50.0])
    owed = [corporate_tax(profit, np.full(2, 0.75), 0.21 + one) for one in sorted((first, second))]
    assert (owed[1] >= owed[0]).all()


# --- anything goes ---


@st.composite
def any_policy(draw: st.DrawFn) -> dict[str, Any]:
    uses = ("equal_payment_per_adult", "displaced_worker_payment", "wage_subsidy", "retraining",
            "deficit_reduction")  # fmt: skip
    parts = draw(st.lists(st.integers(0, 10), min_size=5, max_size=5).filter(any))
    return {
        "corporate_tax": {"mode": "points", "change": draw(st.floats(0.0, 0.2))},
        "ai_usage_tax": draw(share),
        "revenue_use": {use: part / sum(parts) for use, part in zip(uses, parts, strict=True)},
        "unemployment_benefits": {
            "formula_scale": draw(st.floats(0.5, 2.0)),
            "max_weeks_scale": draw(st.floats(0.5, 2.0)),
        },
    }


@settings(max_examples=100, deadline=None)
@given(
    any_policy(),
    st.sampled_from(["lean", "reasoned_default", "grow", "freeze_hiring"]),
    share,
    share,
    st.integers(0, 2**32),
)
def test_every_setting_together_keeps_the_books(
    policy: dict[str, Any], behaviour: str, new_work: float, spread: float, seed: int
) -> None:
    """Money and people are checked inside the run, every quarter: finishing means they add up."""
    scenario = toy_scenario(
        ai=scenario_dict()["ai"] | {"spread": spread},
        companies={"behaviour": behaviour},
        new_work_per_job_automated=new_work,
        policy=policy,
    )
    found = run(SMALL, scenario, toy_params(), seed)
    assert all(np.isfinite(values).all() for values in found.scenario.values())
