"""The quarterly loop: run the baseline and the scenario, and take the difference."""

from dataclasses import dataclass

import numpy as np

from ripple_engine import accounts, stubs
from ripple_engine import io_model as io
from ripple_engine.accounts import Ledger
from ripple_engine.conventions import (
    ENGINE_VERSION,
    FloatArray,
    RandomStream,
    Sector,
    Status,
    weighted_total,
)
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
from ripple_engine.types import PersonState, RunResult, Series, Snapshot, Versions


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
    """One run. Money and people are checked every quarter; a gap stops the run."""
    base = base_year(snapshot)
    state = initial_state(snapshot, base)
    weights = snapshot.households.hh_weight
    start = start_counts(state.persons, base.person_weight)
    quarters = []
    for quarter in range(scenario.horizon_quarters):
        previous = state
        streams = quarter_streams(seed, quarter)
        state, prices = step(previous, quarter, snapshot, base, params, streams)
        accounts.check(
            previous.accounts.stocks,
            state.accounts.stocks,
            state.accounts.ledger,
            previous.households,
            state.households,
            weights,
        )
        population_check(state.persons, base.person_weight, start, quarter)
        quarters.append(summarise(state, prices, weights, base.person_weight))
    return Series({name: np.array([q[name] for q in quarters]) for name in quarters[0]})


def step(
    state: State,
    quarter: int,
    snapshot: Snapshot,
    base: BaseYear,
    params: Params,
    streams: Streams,
) -> tuple[State, FloatArray]:
    """One quarter in a fixed order. Returns the new state and consumer prices, [K]."""
    data, economy = snapshot.households, state.economy
    weights = data.hh_weight

    # 1 to 3: hours freed by AI, and what companies do with them and the savings.
    employed = employment(state.persons, base.person_weight, economy.labour_coef.shape)
    response = stubs.company_response(stubs.freed_hours(employed))

    # 4: prices.
    target = 1 + io.price_change(base.inputs.domestic, response.unit_cost_change)
    prices = io.adjust_prices(economy.prices, target, params["prices.adjustment_speed"])
    imported = io.import_shares(
        base.import_share, prices, base.import_price, params["imports.price_response"]
    )
    bridge = snapshot.bridge.pce_to_industry
    consumer_prices = io.consumer_prices(prices, bridge, imported, base.import_price)

    # 5 and 6: incomes and taxes. Dividends come from last quarter's profits.
    dividends = snapshot.economy.payout * economy.profits
    base_spending = state.households.spending.sum(axis=1)
    income = stubs.household_income(state.persons, data, float(dividends.sum()), base_spending)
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

    # 8: output and sales.
    output = io.solve_output(base.leontief, io.domestic_final_demand(demand, imported))
    sales = io.nominal_sales(output, base.inputs, demand, imported, prices, base.import_price)
    ledger = io.post_sales(ledger, sales)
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
        ai_spend=economy.ai_spend,
        profits=prices * output - inputs_bought - wages_paid,
        retained=economy.profits - dividends,
    )
    return State(
        quarter=quarter,
        economy=new_economy,
        labour=state.labour,
        households=households,
        persons=persons,
        government=government_state(ledger, stocks.government_debt),
        accounts=AccountsState(stocks, ledger),
    ), consumer_prices


def employment(persons: PersonState, weights: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Weighted workers by industry and occupation, [I, O]. weights: adults per record, [P]."""
    working = persons.status == Status.EMPLOYED
    total = np.zeros(shape)
    cells = (persons.industry[working], persons.occupation[working])
    np.add.at(total, cells, weights[working])
    return total


def wage_bill(persons: PersonState, weights: FloatArray, n_industries: int) -> FloatArray:
    """Weighted wages paid by each industry, dollars a quarter, [I]."""
    working = persons.status == Status.EMPLOYED
    paid = weights[working] * persons.wage[working]
    return np.bincount(persons.industry[working], weights=paid, minlength=n_industries)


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


def summarise(
    state: State, consumer_prices: FloatArray, weights: FloatArray, person_weight: FloatArray
) -> dict[str, FloatArray | float]:
    """This quarter's headline values by trace id. Totals are weighted national amounts."""
    stocks, ledger = state.accounts.stocks, state.accounts.ledger
    by_status = np.bincount(state.persons.status, weights=person_weight, minlength=len(Status))
    working = float(by_status[Status.EMPLOYED] + by_status[Status.GIG_PART_TIME])
    looking = float(by_status[Status.UNEMPLOYED])

    def paid(kind: str) -> float:
        return float(sum(posting.paid for posting in ledger.postings if posting.kind == kind))

    return {
        "employment.total": working,
        "unemployment.rate": looking / (working + looking),
        "output.industry": state.economy.output,
        "prices.industry": state.economy.prices,
        "prices.category": consumer_prices,
        "profits.industry": state.economy.profits,
        "wages.total": paid("wages"),
        "dividends.total": paid("dividends"),
        "taxes.total": float(sum(state.government.revenue.values())),
        "income.disposable.total": weighted_total(weights, state.households.income),
        "spending.total": paid("consumption"),
        "spending.category": weights @ state.households.spending,
        "balances.households_savings": stocks.households_savings,
        "balances.firms": stocks.firms_net_financial,
        "balances.government_debt": stocks.government_debt,
        "balances.rest_of_world": stocks.rest_of_world_net,
    }
