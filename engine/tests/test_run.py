import dataclasses
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ripple_engine import run as r
from ripple_engine import stubs
from ripple_engine.accounts import AccountingError, Ledger, post
from ripple_engine.adoption import plan_ai
from ripple_engine.conventions import ENGINE_VERSION, Sector, Status, ValueAdded
from ripple_engine.population import PopulationError
from ripple_engine.scenario import Scenario, ScenarioError, baseline_of
from ripple_engine.state import base_year, government_state, initial_state
from ripple_engine.types import Series

from tests.fixtures.toy import economy as toy
from tests.fixtures.toy.snapshot import scenario_dict, toy_params, toy_scenario, toy_snapshot

SNAPSHOT = toy_snapshot()
PARAMS = toy_params()
NO_AI = plan_ai(SNAPSHOT, baseline_of(toy_scenario()), PARAMS)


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

    state = initial_state(SNAPSHOT, base_year(SNAPSHOT))
    bought = (weights @ state.households.spending) @ SNAPSHOT.bridge.pce_to_industry
    np.testing.assert_allclose(bought, toy.CONSUMPTION * toy.DOLLARS_PER_UNIT)


def test_initial_state_is_the_base_year() -> None:
    state = initial_state(SNAPSHOT, base_year(SNAPSHOT))
    output = state.economy.output / toy.DOLLARS_PER_UNIT
    np.testing.assert_allclose(output, toy.OUTPUT, atol=5e-5)
    assert (state.economy.prices == 1).all()
    np.testing.assert_allclose(
        state.economy.labour_coef * toy.DOLLARS_PER_UNIT, toy.WORKERS_PER_UNIT
    )
    stocks = state.accounts.stocks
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
    """$ million: wages 36.47, dividends 10.53, tax 5, spending 42, exports 4."""
    result = r.run(SNAPSHOT, toy_scenario(horizon_quarters=1), PARAMS, seed=1)
    base = {name: value[0] for name, value in result.baseline.items()}
    assert base["employment.total"] == pytest.approx(2516.33, abs=5e-3)
    assert base["wages.total"] == pytest.approx(36_471_724, abs=1)
    assert base["dividends.total"] == pytest.approx(10_528_276, abs=1)
    assert base["spending.total"] == pytest.approx(42_000_000, abs=1)
    assert base["taxes.total"] == pytest.approx(5_000_000, abs=1)
    assert base["balances.firms"] == pytest.approx(4_000_000, abs=1)
    assert base["balances.government_debt"] == pytest.approx(0, abs=1)
    assert base["balances.rest_of_world"] == pytest.approx(-4_000_000, abs=1)


def test_one_quarter_repeats_base_year_profits_and_unemployment() -> None:
    """Profit is sales less inputs and wages. 8 of the households are 40 unemployed people."""
    base = base_year(SNAPSHOT)
    start = initial_state(SNAPSHOT, base)
    state, _ = r.step(start, 0, SNAPSHOT, base, NO_AI, PARAMS, r.quarter_streams(1, 0))
    surplus = SNAPSHOT.economy.va[:, ValueAdded.OPERATING_SURPLUS]
    np.testing.assert_allclose(state.economy.profits, surplus)
    kept = surplus * (1 - SNAPSHOT.economy.payout)
    np.testing.assert_allclose(state.economy.retained, kept)

    result = r.run(SNAPSHOT, toy_scenario(horizon_quarters=1), PARAMS, seed=1)
    rate = result.baseline["unemployment.rate"][0]
    assert rate == pytest.approx(40 / (2516.33 + 40), rel=1e-5)


def test_unspent_income_is_saved() -> None:
    households = initial_state(SNAPSHOT, base_year(SNAPSHOT)).households
    spent = households.spending.sum(axis=1)
    richer = stubs.household_budget(households, spent + 100.0)
    np.testing.assert_allclose(richer.savings - households.savings, 100.0)


def test_difference_is_scenario_minus_a_baseline_without_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(_snapshot: Any, scenario: Scenario, _params: Any, _seed: int) -> Series:
        return Series({"test.value": np.array([10.0 + scenario.ai.spread])})

    monkeypatch.setattr(r, "simulate", fake)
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
    real = stubs.household_budget

    def leaky(*args: Any) -> Any:
        households = real(*args)
        savings = households.savings.copy()
        savings[0] += 10_000.0
        return dataclasses.replace(households, savings=savings)

    monkeypatch.setattr(stubs, "household_budget", leaky)
    with pytest.raises(AccountingError, match="quarter 0: household 0"):
        r.run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)


def test_missing_people_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def careless(persons: Any, *_: Any) -> Any:
        fields = {f.name: getattr(persons, f.name)[:-1] for f in dataclasses.fields(persons)}
        return type(persons)(**fields)

    monkeypatch.setattr(stubs, "job_market", careless)
    with pytest.raises(PopulationError, match="quarter 0"):
        r.run(SNAPSHOT, toy_scenario(), PARAMS, seed=1)
