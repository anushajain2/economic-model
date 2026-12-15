"""The quarterly loop: run the baseline and the scenario, and take the difference."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from ripple_engine import accounts, stubs
from ripple_engine import io_model as io
from ripple_engine.accounts import Ledger
from ripple_engine.adoption import AiPlan, ai_spending, freed_hours, plan_ai
from ripple_engine.conventions import (
    ENGINE_VERSION,
    FloatArray,
    RandomStream,
    Sector,
    ValueAdded,
)
from ripple_engine.measures import MEASURES, Population, employment, wage_bill
from ripple_engine.nodes import COMPUTED
from ripple_engine.params import Params
from ripple_engine.population import population_check, start_counts
from ripple_engine.scenario import (
    Scenario,
    baseline_of,
    check_scenario,
    corporate_tax_rate,
    scenario_hash,
)
from ripple_engine.state import (
    AccountsState,
    BaseYear,
    EconomyState,
    State,
    base_year,
    government_state,
    initial_state,
)
from ripple_engine.trace import Recorder, close_quarter, collect, record, template_of
from ripple_engine.types import RunResult, Series, Snapshot, Versions

_TEMPLATES = {template.family: template for template in COMPUTED}


@dataclass(frozen=True)
class Streams:
    """One quarter's random generators, one per module."""

    firms: np.random.Generator
    matching: np.random.Generator
    households: np.random.Generator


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


def run(snapshot: Snapshot, scenario: Scenario, params: Params, seed: int) -> RunResult:
    """Baseline, scenario and their difference, from the same seed."""
    check_scenario(scenario, snapshot.meta)
    corporate_tax_rate(scenario.policy.corporate_tax, params["tax.corporate_rate"])
    baseline = simulate(snapshot, baseline_of(scenario), params, seed)
    changed = simulate(snapshot, scenario, params, seed)
    return RunResult(
        baseline=baseline,
        scenario=changed,
        diff=changed - baseline,
        versions=Versions(**snapshot.meta.versions.model_dump(), engine=ENGINE_VERSION),
        seed=seed,
        scenario_hash=scenario_hash(scenario),
    )


def simulate(snapshot: Snapshot, scenario: Scenario, params: Params, seed: int) -> Series:
    """One run: every described number, by quarter."""
    recorder = Recorder()
    for population, outputs in simulate_quarters(snapshot, scenario, params, seed):
        quarter = population.now.quarter
        for name, value in (outputs | totals(population)).items():
            recorder = record(recorder, _TEMPLATES[name], value, quarter)
        close_quarter(recorder, COMPUTED, quarter)
    return collect(recorder)


def simulate_quarters(
    snapshot: Snapshot, scenario: Scenario, params: Params, seed: int
) -> Iterator[tuple[Population, dict[str, FloatArray | float]]]:
    """Each quarter's population and engine outputs.

    Money and people are checked every quarter; a gap stops the run.
    """
    base = base_year(snapshot)
    state = initial_state(snapshot, base)
    weights = snapshot.households.hh_weight
    start = start_counts(state.persons, base.person_weight)
    ai = plan_ai(snapshot, scenario, params)
    for quarter in range(scenario.horizon_quarters):
        previous = state
        streams = quarter_streams(seed, quarter)
        state, outputs = step(previous, quarter, snapshot, base, ai, params, streams)
        accounts.check(
            previous.accounts.stocks,
            state.accounts.stocks,
            state.accounts.ledger,
            previous.households,
            state.households,
            weights,
        )
        population_check(state.persons, base.person_weight, start, quarter)
        yield Population(previous, state, weights, base.person_weight), outputs


def step(
    state: State,
    quarter: int,
    snapshot: Snapshot,
    base: BaseYear,
    ai: AiPlan,
    params: Params,
    streams: Streams,
) -> tuple[State, dict[str, FloatArray | float]]:
    """One quarter in a fixed order. Returns the new state and the traced outputs by id."""
    data, economy = snapshot.households, state.economy
    weights = data.hh_weight

    # 1: hours freed by AI and what it costs, per dollar of output. This quarter's output
    # isn't known yet, so companies plan with last quarter's.
    hours_per_output = freed_hours(
        ai.rise(quarter), base.workers_per_output, snapshot.labour.hours, ai.saving, ai.passes
    )
    ai_per_output, ai_tax_per_output = ai_spending(
        hours_per_output,
        base.hourly_wage,
        snapshot.exposure.ai_cost_share,
        ai.cost_scale,
        ai.tax_rate,
    )

    # 2 and 3: what companies do with those hours and the savings.
    employed = employment(state.persons, base.person_weight, economy.labour_coef.shape)
    response = stubs.company_response(hours_per_output * economy.output[:, None])

    # 4: prices.
    target_change = io.price_change(base.inputs.domestic, response.unit_cost_change)
    prices = io.adjust_prices(economy.prices, 1 + target_change, params["prices.adjustment_speed"])
    imported = io.import_shares(
        base.import_share, prices, base.import_price, params["imports.price_response"]
    )
    bridge = snapshot.bridge.pce_to_industry
    consumer_prices = io.consumer_prices(prices, bridge, imported, base.import_price)

    # 5 and 6: incomes and taxes. Dividends come from last quarter's profits.
    dividends = snapshot.economy.payout * economy.profits
    surplus = snapshot.economy.va[:, ValueAdded.OPERATING_SURPLUS]
    base_dividends = float((snapshot.economy.payout * surplus).sum())
    income = stubs.household_income(state.persons, data, float(dividends.sum()), base_dividends)
    wages_paid = wage_bill(state.persons, base.person_weight, prices.size)
    ledger = _post_incomes(Ledger(quarter), income, weights, wages_paid, dividends)

    # 7: spending.
    after_tax = income.wages + income.dividends - income.taxes
    households = stubs.household_budget(state.households, after_tax)
    demand = io.RealDemand(
        consumption=io.household_demand(weights @ households.spending, consumer_prices, bridge),
        government=base.demand.government,
        investment=base.demand.investment + response.investment,
        exports=base.demand.exports,
    )

    # 8: output and sales, including AI bought from its suppliers.
    home_demand = io.domestic_final_demand(demand, imported)
    ai_price = io.ai_price(base.ai_supplier_mix, imported, prices, base.import_price)
    inputs = io.with_ai_inputs(
        base.inputs, ai_per_output / ai_price, base.ai_supplier_mix, imported
    )
    output = io.solve_output(io.leontief_inverse(inputs.domestic), home_demand)
    sales = io.nominal_sales(output, inputs, demand, imported, prices, base.import_price)
    ledger = io.post_sales(ledger, sales)
    ai_spend, ai_tax = ai_per_output * output, ai_tax_per_output * output
    ledger = accounts.post(
        ledger,
        "tax_ai",
        Sector.FIRMS,
        Sector.GOVERNMENT,
        float(ai_tax.sum()),
        {"paid": ai_tax},
    )
    inputs_bought = sales.intermediate.sum(axis=0) + sales.intermediate_imported.sum(axis=0)

    # 9 to 11: workers needed, and who finds or loses a job.
    needed = io.labour_needed(economy.labour_coef, output)
    layoffs, openings = io.demand_gap(needed, employed - response.layoffs)
    persons = stubs.job_market(state.persons, layoffs, openings, streams.matching)

    # 12: close the books.
    stocks = accounts.roll_stocks(state.accounts.stocks, ledger)
    new_economy = EconomyState(
        prices=prices,
        output=output,
        labour_coef=economy.labour_coef,
        ai_spend=ai_spend,
        profits=prices * output - inputs_bought - wages_paid - ai_tax,
        retained=economy.profits - dividends,
    )
    outputs: dict[Callable[..., FloatArray], FloatArray] = {
        io.price_change: target_change,
        io.adjust_prices: prices,
        io.import_shares: imported,
        io.consumer_prices: consumer_prices,
        io.household_demand: demand.consumption,
        io.domestic_final_demand: home_demand,
        io.solve_output: output,
    }
    new_state = State(
        quarter=quarter,
        economy=new_economy,
        labour=state.labour,
        households=households,
        persons=persons,
        government=government_state(ledger, stocks.government_debt),
        accounts=AccountsState(stocks, ledger),
    )
    hours = hours_per_output * output[:, None]
    recorded: dict[str, FloatArray | float] = {
        template_of(function).family: value for function, value in outputs.items()
    }
    return new_state, recorded | {
        "exposure.occupation": ai.could_save,
        "adoption.industry": ai.by_industry(quarter),
        "freed_hours.industry": hours.sum(axis=1),
        "freed_hours.occupation": hours.sum(axis=0),
        "ai_spending.industry": ai_spend,
        "prices.ai": ai_price,
        "ai_spending.per_output.industry": ai_per_output,
        "output.base_year.industry": base.output,
    }


def _post_incomes(
    ledger: Ledger,
    income: stubs.HouseholdIncome,
    weights: FloatArray,
    wages_paid: FloatArray,
    dividends_paid: FloatArray,
) -> Ledger:
    """Post wages, dividends and income tax, with both sides broken down where known."""
    households, firms, government = Sector.HOUSEHOLDS, Sector.FIRMS, Sector.GOVERNMENT
    for kind, received, paid in (
        ("wages", weights * income.wages, wages_paid),
        ("dividends", weights * income.dividends, dividends_paid),
    ):
        sides = {"paid": paid, "received": received}
        ledger = accounts.post(ledger, kind, firms, households, float(received.sum()), sides)
    taxes = weights * income.taxes
    sides = {"paid": taxes}
    return accounts.post(ledger, "tax_income", households, government, float(taxes.sum()), sides)


# Kinds of payment that can go to foreign sellers.
_IMPORTS = ("intermediate", "consumption", "government_purchases", "investment")


def totals(population: Population) -> dict[str, FloatArray | float]:
    """This quarter's national totals by id, from the households and from the ledger."""
    state = population.now
    stocks, postings = state.accounts.stocks, state.accounts.ledger.postings

    def paid(kind: str) -> float:
        return float(sum(posting.paid for posting in postings if posting.kind == kind))

    measured = {name: measure(population) for name, measure in MEASURES.items()}
    looking, working = float(measured["unemployment.total"]), float(measured["employment.total"])
    return measured | {
        "unemployment.rate": looking / (working + looking),
        "profits.industry": state.economy.profits,
        "dividends.total": paid("dividends"),
        "taxes.total": paid("tax_income"),
        "ai_tax.total": paid("tax_ai"),
        "spending.total": paid("consumption"),
        "government.purchases.total": paid("government_purchases"),
        "investment.total": paid("investment"),
        "trade.exports.total": paid("exports"),
        "trade.imports.total": float(
            sum(
                posting.paid
                for posting in postings
                if posting.payee is Sector.REST_OF_WORLD and posting.kind in _IMPORTS
            )
        ),
        "balances.firms": stocks.firms_net_financial,
        "balances.government_debt": stocks.government_debt,
        "balances.rest_of_world": stocks.rest_of_world_net,
    }
