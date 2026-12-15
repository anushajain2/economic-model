import dataclasses
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ripple_engine import quarter as q
from ripple_engine import run as r
from ripple_engine.accounts import AccountingError, Ledger, post
from ripple_engine.conventions import ENGINE_VERSION, Sector, Status, ValueAdded
from ripple_engine.population import PopulationError
from ripple_engine.scenario import Scenario, ScenarioError, baseline_of
from ripple_engine.setup import prepare
from ripple_engine.state import base_year, government_state, initial_state
from ripple_engine.types import Series

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()
PARAMS = toy_params()
SETUP = prepare(SNAPSHOT, baseline_of(toy_scenario()), PARAMS)
START = initial_state(SNAPSHOT, SETUP.base, SETUP.base_profits, SETUP.base_situations)


def test_engine_version_matches_the_package() -> None:
    package = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert tomllib.loads(package.read_text())["project"]["version"] == ENGINE_VERSION


# --- starting point ---


def test_toy_households_fill_every_job_and_buy_everything_made_for_them() -> None:
    households, weights = SNAPSHOT.households, SNAPSHOT.households.hh_weight
    employed = households.p_status == Status.EMPLOYED
    filled = np.zeros((3, 2))
    np.add.at(
        filled,
        (households.p_industry[employed], households.p_occupation[employed]),
        weights[households.p_household][employed],
    )
    np.testing.assert_allclose(filled, SNAPSHOT.labour.emp)
    np.testing.assert_allclose(filled.sum(axis=0), toy.JOBS_BY_OCCUPATION, atol=5e-3)

    bought = (weights @ START.households.spending) @ SNAPSHOT.bridge.pce_to_industry
    np.testing.assert_allclose(bought, toy.CONSUMPTION * toy.DOLLARS_PER_UNIT)


def test_initial_state_is_the_base_year() -> None:
    output = START.economy.output / toy.DOLLARS_PER_UNIT
    np.testing.assert_allclose(output, toy.OUTPUT, atol=5e-5)
    assert (START.economy.prices == 1).all()
    np.testing.assert_allclose(SETUP.staff_per_output * toy.DOLLARS_PER_UNIT, toy.WORKERS_PER_UNIT)
    stocks = START.accounts.stocks
    assert (stocks.firms_net_financial, stocks.government_debt, stocks.rest_of_world_net) == (
        0.0,
        0.0,
        0.0,
    )
    assert stocks.households_savings > 0


def test_inventories_count_as_investment() -> None:
    final_demand = SNAPSHOT.economy.final_demand.copy()
    final_demand[0, 1] -= 1_000.0
    final_demand[0, 5] += 1_000.0
    economy = dataclasses.replace(SNAPSHOT.economy, final_demand=final_demand)
    moved = base_year(dataclasses.replace(SNAPSHOT, economy=economy))
    np.testing.assert_allclose(moved.demand.investment, base_year(SNAPSHOT).demand.investment)


def test_government_revenue_and_spending_are_kept_apart() -> None:
    ledger = post(Ledger(0), "tax_income", Sector.HOUSEHOLDS, Sector.GOVERNMENT, 70.0)
    ledger = post(ledger, "tax_income", Sector.HOUSEHOLDS, Sector.GOVERNMENT, 5.0)
    ledger = post(ledger, "government_purchases", Sector.GOVERNMENT, Sector.FIRMS, 30.0)
    government = government_state(ledger, debt=-45.0)
    assert government.revenue == {"tax_income": 75.0}
    assert government.spending == {"government_purchases": 30.0}
    assert government.debt == -45.0


# --- random streams ---


def test_random_streams_differ_by_module_and_quarter_but_repeat_with_the_seed() -> None:
    def first_draws(seed: int, quarter: int) -> list[float]:
        streams = r.quarter_streams(seed, quarter)
        return [streams.firms.random(), streams.matching.random(), streams.households.random()]

    assert first_draws(1, 0) == first_draws(1, 0)
    draws = first_draws(1, 0) + first_draws(1, 1) + first_draws(2, 0)
    assert len(set(draws)) == 9


def test_using_more_randomness_in_one_module_leaves_the_others_alone() -> None:
    calm, busy = r.quarter_streams(7, 3), r.quarter_streams(7, 3)
    busy.firms.random(1_000)
    assert calm.matching.random() == busy.matching.random()


# --- the run ---


def test_run_reports_what_is_needed_to_repeat_it() -> None:
    result = r.run(SNAPSHOT, toy_scenario(horizon_quarters=2), PARAMS, seed=9)
    assert result.seed == 9
    assert result.versions.engine == ENGINE_VERSION
    assert result.versions.data == "2024.1"
    assert len(result.scenario_hash) == 64
    assert {value.shape[0] for value in result.baseline.values()} == {2}


def test_first_quarter_matches_the_hand_worked_books() -> None:
    """Wages are jobs x hourly pay x 520 hours. Tax is 12.5% of the 80% of pay that is cash.

    120 retired households each get $3,000 from government and $1,000 from a pension. To spend
    $42 million, households need 42,000,000 - 36,471,724 + 3,647,172 - 480,000 = 8,695,448 of
    dividends, which is 80% of the total, as the rest goes abroad.
    Value added is 60,000,000. Less wages and 1% of output (923,775) in production tax, profit
    is 22,604,501. Corporate tax is 21% of three quarters of it: 3,560,209.
    """
    result = r.run(SNAPSHOT, toy_scenario(horizon_quarters=1), PARAMS, seed=1)
    base = {name: value[0] for name, value in result.baseline.items()}
    worked_out = {
        "wages.total": 36_471_724,
        "taxes.total": 3_647_172,
        "benefits.total": 360_000,
        "income.private.total": 120_000,
        "dividends.total": 10_869_310,
        "dividends.households.total": 8_695_448,
        "spending.total": 42_000_000,
        "taxes.production.total": 923_775,
        "taxes.corporate.total": 3_560_209,
        # profit - corporate tax - dividends - pensions - investment
        "balances.firms": 22_604_501 - 3_560_209 - 10_869_310 - 120_000 - 9_000_000,
        # purchases + benefits - every tax
        "balances.government_debt": 5_000_000 + 360_000 - 3_647_172 - 923_775 - 3_560_209,
        # dividends received - exports
        "balances.rest_of_world": 2_173_862 - 4_000_000,
    }
    for name, value in worked_out.items():
        assert base[name] == pytest.approx(value, abs=2), name


def test_one_quarter_repeats_base_year_profits() -> None:
    state, _ = q.step(START, 0, SETUP, None, r.quarter_streams(1, 0))
    surplus = SNAPSHOT.economy.va[:, ValueAdded.OPERATING_SURPLUS]
    np.testing.assert_allclose(state.economy.profits, surplus)
    after_tax = surplus * (1 - 0.75 * 0.21)
    np.testing.assert_allclose(state.economy.retained, after_tax * (1 - SNAPSHOT.economy.payout))


def test_difference_is_scenario_minus_a_baseline_without_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def series(scenario: Scenario) -> Series:
        return Series({"test.value": np.array([10.0 + scenario.ai.spread])})

    def fake_baseline(_snapshot: Any, scenario: Scenario, *_: Any) -> r.Baseline:
        return r.Baseline(series(baseline_of(scenario)), ())

    monkeypatch.setattr(r, "run_baseline", fake_baseline)
    monkeypatch.setattr(r, "simulate", lambda setup, *_: series(setup.scenario))
    result = r.run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)
    assert (result.baseline["test.value"][0], result.scenario["test.value"][0]) == (10.0, 11.0)
    assert result.diff["test.value"][0] == 1.0


def test_run_refuses_a_scenario_that_does_not_fit_the_data() -> None:
    version = scenario_dict()["version"] | {"data": "2020.1"}
    with pytest.raises(ScenarioError, match="data"):
        r.run(SNAPSHOT, toy_scenario(version=version), PARAMS, seed=1)
    too_high = {"corporate_tax": {"mode": "points", "change": 0.25}}
    with pytest.raises(ScenarioError, match="corporate"):
        r.run(SNAPSHOT, toy_scenario(policy=too_high), PARAMS, seed=1)


def test_missing_money_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    real = q.households.budget

    def leaky(*args: Any) -> Any:
        state, financing = real(*args)
        savings = state.savings.copy()
        savings[0] += 10_000.0
        return dataclasses.replace(state, savings=savings), financing

    monkeypatch.setattr(q.households, "budget", leaky)
    with pytest.raises(AccountingError, match="quarter 0: household 0"):
        r.run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)


def test_missing_people_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    real = q.run_job_market

    def careless(*args: Any) -> Any:
        jobs = real(*args)
        people = jobs.persons
        fields = {f.name: getattr(people, f.name)[:-1] for f in dataclasses.fields(people)}
        return dataclasses.replace(jobs, persons=type(people)(**fields))

    monkeypatch.setattr(q, "run_job_market", careless)
    with pytest.raises(PopulationError, match="quarter 0"):
        r.run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)
