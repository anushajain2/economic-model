"""The quarterly loop: run the baseline and the scenario, and take the difference."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from ripple_engine import accounts
from ripple_engine import io_model as io
from ripple_engine.conventions import ENGINE_VERSION, FloatArray, RandomStream, Sector
from ripple_engine.measures import MEASURES, SUMMARIES, Population
from ripple_engine.nodes import COMPUTED
from ripple_engine.params import Params
from ripple_engine.population import population_check, start_counts
from ripple_engine.quarter import Normal, Outputs, Streams, step
from ripple_engine.scenario import (
    Scenario,
    baseline_of,
    check_scenario,
    corporate_tax_rate,
    scenario_hash,
)
from ripple_engine.setup import Setup, prepare
from ripple_engine.state import initial_state
from ripple_engine.trace import Recorder, close_quarter, collect, record, template_of
from ripple_engine.types import RunResult, Series, Snapshot, Versions

_TEMPLATES = {template.family: template for template in COMPUTED}


def quarter_streams(seed: int, quarter: int) -> Streams:
    """Independent generators for each module in one quarter.

    Invariant: they depend only on the seed, module and quarter, so the baseline and the
    scenario draw the same numbers however many each module uses.
    """

    def generator(stream: RandomStream) -> np.random.Generator:
        sequence = np.random.SeedSequence(seed, spawn_key=(int(stream), quarter))
        return np.random.Generator(np.random.PCG64(sequence))

    return Streams(
        firms=generator(RandomStream.FIRMS),
        matching=generator(RandomStream.MATCHING),
        households=generator(RandomStream.HOUSEHOLDS),
    )


@dataclass(frozen=True, eq=False)
class Baseline:
    """The run without changes: its numbers, and what other runs compare themselves with."""

    series: Series
    quarters: tuple[Normal, ...]


def run(snapshot: Snapshot, scenario: Scenario, params: Params, seed: int) -> RunResult:
    """Baseline, scenario and their difference, from the same seed."""
    check_scenario(scenario, snapshot.meta)
    corporate_tax_rate(scenario.policy.corporate_tax, params["tax.corporate_rate"])
    baseline = run_baseline(snapshot, scenario, params, seed)
    changed = simulate(prepare(snapshot, scenario, params), seed, baseline.quarters)
    return RunResult(
        baseline=baseline.series,
        scenario=changed,
        diff=changed - baseline.series,
        versions=Versions(**snapshot.meta.versions.model_dump(), engine=ENGINE_VERSION),
        seed=seed,
        scenario_hash=scenario_hash(scenario),
    )


def run_baseline(
    snapshot: Snapshot, scenario: Scenario, params: Params, seed: int, keep_spending: bool = False
) -> Baseline:
    """Run the scenario without its changes. keep_spending: also keep what every household
    spends, which takes a lot of memory and is needed only to hold spending fixed."""
    setup = prepare(snapshot, baseline_of(scenario), params)
    recorder = Recorder()
    quarters = []
    for population, outputs in simulate_quarters(setup, seed, None):
        recorder = _record_quarter(recorder, population, outputs, setup)
        labour, spending = population.now.labour, population.now.households.spending
        quarters.append(
            Normal(
                labour.vacancies,
                labour.seekers,
                outputs.companies.dividends,
                outputs.spending_factor,
                outputs.jobs.matching,
                outputs.jobs.usual_drop,
                outputs.jobs.entry,
                spending if keep_spending else None,
            )
        )
    return Baseline(collect(recorder), tuple(quarters))


def simulate(setup: Setup, seed: int, normal: tuple[Normal, ...] | None) -> Series:
    """One run: every described number, by quarter. normal: the baseline's quarters."""
    recorder = Recorder()
    for population, outputs in simulate_quarters(setup, seed, normal):
        recorder = _record_quarter(recorder, population, outputs, setup)
    return collect(recorder)


def simulate_quarters(
    setup: Setup, seed: int, normal: tuple[Normal, ...] | None
) -> Iterator[tuple[Population, Outputs]]:
    """Each quarter's population and engine outputs.

    Money and people are checked every quarter; a gap stops the run.
    """
    snapshot, person_weight = setup.snapshot, setup.base.person_weight
    weights = snapshot.households.hh_weight
    state = initial_state(snapshot, setup.base, setup.base_profits, setup.base_situations)
    start = start_counts(state.persons, person_weight)
    for quarter in range(setup.scenario.horizon_quarters):
        previous = state
        usual = None if normal is None else normal[quarter]
        state, outputs = step(previous, quarter, setup, usual, quarter_streams(seed, quarter))
        accounts.check(
            previous.accounts.stocks,
            state.accounts.stocks,
            state.accounts.ledger,
            previous.households,
            state.households,
            weights,
        )
        population_check(state.persons, person_weight, start, quarter)
        similar = setup.params["work.similar_pay"]
        yield (
            Population(
                previous, state, outputs.households, snapshot, weights, person_weight, similar
            ),
            outputs,
        )


# --- what is recorded ---


def _record_quarter(
    recorder: Recorder, population: Population, outputs: Outputs, setup: Setup
) -> Recorder:
    quarter = population.now.quarter
    for name, value in quarter_values(population, outputs, setup).items():
        recorder = record(recorder, _TEMPLATES[name], value, quarter)
    close_quarter(recorder, COMPUTED, quarter)
    return recorder


# Kinds of payment that can go to foreign sellers.
_IMPORTS = ("intermediate", "consumption", "government_purchases", "investment")


def quarter_values(
    population: Population, outputs: Outputs, setup: Setup
) -> dict[str, FloatArray | float]:
    """Every described number this quarter, by family."""
    state, quarter = population.now, population.now.quarter
    economy, stocks, ledger = state.economy, state.accounts.stocks, state.accounts.ledger
    plan, market = outputs.plan, outputs.market

    def paid(kind: str) -> float:
        return float(sum(posting.paid for posting in ledger.postings if posting.kind == kind))

    by_function: dict[Callable[..., FloatArray], FloatArray] = {
        io.price_change: outputs.target_change,
        io.adjust_prices: economy.prices,
        io.import_shares: outputs.imported,
        io.consumer_prices: economy.consumer_prices,
        io.household_demand: market.consumption,
        io.domestic_final_demand: market.home_demand,
        io.solve_output: economy.output,
    }
    measures = {**MEASURES, **SUMMARIES}
    people = {name: measure(population) for name, measure in measures.items()}
    looking, working = float(people["unemployment.total"]), float(people["employment.total"])
    hours = plan.hours_per_output * economy.output[:, None]
    passed_on = -plan.unit_cost_change * population.before.economy.output
    kept = plan.saved - passed_on - plan.raises - plan.investment
    values: dict[str, FloatArray | float] = {
        template_of(function).family: value for function, value in by_function.items()
    }
    return (
        values
        | people
        | {
            "unemployment.rate": looking / (working + looking),
            "openings.total": float(outputs.jobs.openings.sum()),
            "layoffs.industry": outputs.jobs.layoffs,
            # AI
            "exposure.occupation": setup.ai.could_save,
            "adoption.industry": setup.ai.by_industry(quarter),
            "freed_hours.industry": hours.sum(axis=1),
            "freed_hours.occupation": hours.sum(axis=0),
            "freed_jobs.total": float((hours.sum(axis=0) / setup.snapshot.labour.hours).sum()),
            "ai_spending.per_output.industry": plan.ai_per_output,
            "ai_spending.industry": market.ai_spend,
            "prices.ai": outputs.ai_price,
            # companies
            "output.base_year.industry": setup.base.output,
            "layoffs.ai.industry": plan.layoffs.sum(axis=1),
            "freeze.industry": plan.freezes.sum(axis=1),
            "redeploy.industry": plan.redeployed.sum(axis=1),
            "savings.industry": plan.saved,
            "price_cut_share.industry": -plan.unit_cost_change,
            "raises.industry": plan.raises,
            "investment.ai.industry": plan.investment,
            "savings.prices.industry": passed_on,
            "savings.kept.industry": kept,
            "savings.total": float(plan.saved.sum()),
            "savings.prices.total": float(passed_on.sum()),
            "savings.raises.total": float(plan.raises.sum()),
            "savings.investment.total": float(plan.investment.sum()),
            "savings.kept.total": float(kept.sum()),
            "ai_spending.total": float(market.ai_spend.sum()),
            "profits.industry": economy.profits,
            "profits.total": float(economy.profits.sum()),
            "dividends.total": paid("dividends"),
            "wage_subsidy.total": paid("wage_subsidy"),
            # government and trade
            "taxes.corporate.total": paid("tax_corporate"),
            "taxes.ai.total": paid("tax_ai"),
            "taxes.production.total": paid("tax_production") - paid("production_subsidy"),
            "spending.total": paid("consumption"),
            "government.purchases.total": paid("government_purchases"),
            "investment.total": paid("investment"),
            "trade.exports.total": paid("exports"),
            "trade.imports.total": float(
                sum(
                    posting.paid
                    for posting in ledger.postings
                    if posting.payee is Sector.REST_OF_WORLD and posting.kind in _IMPORTS
                )
            ),
            "government.deficit.total": stocks.government_debt
            - population.before.accounts.stocks.government_debt,
            "balances.firms": stocks.firms_net_financial,
            "balances.government_debt": stocks.government_debt,
            "balances.rest_of_world": stocks.rest_of_world_net,
        }
    )
