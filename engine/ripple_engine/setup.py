"""Everything about a run that is worked out once, before the first quarter."""

from dataclasses import dataclass

import numpy as np

from ripple_engine import firms, households, matching
from ripple_engine.adoption import AiPlan, plan_ai
from ripple_engine.conventions import (
    SPELL_QUARTERS,
    AreaType,
    FinalDemand,
    FloatArray,
    Level,
    Searcher,
    Situation,
    Status,
    ValueAdded,
)
from ripple_engine.government import corporate_tax
from ripple_engine.measures import employment, wage_bill
from ripple_engine.params import Params
from ripple_engine.scenario import Policy, Scenario, corporate_tax_rate
from ripple_engine.state import BaseYear, base_year, initial_persons, initial_spending
from ripple_engine.types import IntArray, PersonState, Snapshot


@dataclass(frozen=True)
class Channels:
    """Ways an AI change spreads. Turning one off keeps that response as it is in the baseline,
    which shows how much of a result it explains. The books balance either way."""

    spending: bool = True
    prices: bool = True
    dividends: bool = True
    ai_spending: bool = True
    government: bool = True
    job_switching: bool = True


@dataclass(frozen=True, eq=False)
class JobMarketBase:
    """The job market in normal times. usual_drop: average of 1 - the fall in pay on finding a
    new job, over the people who normally look for one."""

    network: matching.SearchNetwork
    state_shares: FloatArray  # of each industry's jobs, [S, I]
    usual_drop: float


@dataclass(frozen=True, eq=False)
class Setup:
    """A scenario applied to the data."""

    snapshot: Snapshot
    scenario: Scenario
    params: Params
    channels: Channels
    base: BaseYear
    ai: AiPlan
    companies: firms.CompanyPolicy
    corporate_rate: float
    base_corporate_rate: float
    staff_per_output: FloatArray  # workers in the household records per base-year dollar, [I, O]
    positions_per_output: FloatArray  # the same plus normal vacancies
    base_employment: float  # people in work in the base year
    production_tax_rate: FloatArray  # of sales, net of subsidies, [I]
    rank: IntArray  # 0 for each household's main earner, [P]
    types: households.TypeTable
    normal: households.SpendingPlan
    base_profits: FloatArray  # before tax, [I]
    base_situations: IntArray  # quarters so far, [H, situations]
    base_dividends: FloatArray  # by household in the base year, [H]
    investment_mix: FloatArray  # which industries investment buys from, [I]
    new_job_mix: FloatArray  # share of each occupation's jobs by industry, [I, O]
    price_level: FloatArray  # by state
    investment_factor: float  # base-year investment left after any tax rise
    jobs: JobMarketBase


def prepare(
    snapshot: Snapshot, scenario: Scenario, params: Params, channels: Channels | None = None
) -> Setup:
    """Work out everything that stays fixed during a run."""
    channels = channels or Channels()
    if not channels.government:
        scenario = scenario.model_copy(update={"policy": Policy()})
    data, economy, labour = snapshot.households, snapshot.economy, snapshot.labour
    base = base_year(snapshot)
    base_rate = params["tax.corporate_rate"]
    rate = corporate_tax_rate(scenario.policy.corporate_tax, base_rate)
    companies = firms.company_policy(snapshot.policies.company, scenario.companies)

    persons = initial_persons(snapshot)
    staff = employment(persons, base.person_weight, labour.emp.shape)
    production_tax = economy.va[:, ValueAdded.PRODUCTION_TAXES] / base.output
    rank = households.earner_rank(data)
    types = households.type_table(snapshot.policies, data, rank, labour.occupation_group)

    profit = base_profits(snapshot, base, persons)
    after_tax = profit - corporate_tax(profit, economy.corporate_share, base_rate)
    paid, _ = firms.payouts(after_tax, economy.payout)
    base_dividends = households.dividend_income(
        float(paid.sum()), params["dividends.foreign_share"], data.hh_equity_share, data.hh_weight
    )

    spending = initial_spending(snapshot)
    group = snapshot.bridge.category_group
    cushion = households.cushion_months(
        data.hh_liquid_savings,
        households.committed_total(spending, group),
        data.hh_min_debt_payment,
    )
    rows = types.lookup(cushion)
    situations = households.initial_situations(persons, rank, data)
    plan = households.combine_policies(situations, rows, snapshot.policies)

    share = economy.corporate_share
    less_profit = share * (rate - base_rate) / (1 - share * base_rate)
    weight = np.maximum(profit, 0)
    lost = float((weight * companies.tax_response * less_profit).sum() / max(weight.sum(), 1))
    bought = economy.final_demand[:, FinalDemand.INVESTMENT]
    by_job = staff.sum(axis=0)
    return Setup(
        snapshot=snapshot,
        scenario=scenario,
        params=params,
        channels=channels,
        base=base,
        ai=plan_ai(snapshot, scenario, params),
        companies=companies,
        corporate_rate=rate,
        base_corporate_rate=base_rate,
        staff_per_output=staff / base.output[:, None],
        positions_per_output=staff * (1 + labour.vacancy_rate[:, None]) / base.output[:, None],
        base_employment=float(staff.sum()),
        production_tax_rate=production_tax,
        rank=rank,
        types=types,
        normal=households.normal_spending(spending, group, plan.cut),
        base_profits=profit,
        base_situations=situations,
        base_dividends=base_dividends,
        investment_mix=bought / float(bought.sum()),
        new_job_mix=np.divide(staff, by_job, out=np.zeros_like(staff), where=by_job > 0),
        price_level=price_level(snapshot),
        investment_factor=1 - lost,
        jobs=_job_market(snapshot, base, persons),
    )


def base_profits(snapshot: Snapshot, base: BaseYear, persons: PersonState) -> FloatArray:
    """Base-year output less inputs, the pay of the workers in the records and taxes, [I]."""
    economy = snapshot.economy
    paid = wage_bill(persons, base.person_weight, base.output.size)
    inputs = economy.A.sum(axis=0) * base.output
    taxes = economy.va[:, ValueAdded.PRODUCTION_TAXES]
    return firms.profits(base.output, inputs, paid, np.zeros_like(paid), taxes)


# --- the job market in normal times ---


def seekers_by_cell(
    persons: PersonState, weight: FloatArray, group: IntArray, shape: tuple[int, int]
) -> FloatArray:
    """Weighted job-seekers by state, `Searcher` group and occupation, [S, groups, O]."""
    n_states, n_occupations = shape
    sizes = (n_states, len(Searcher), n_occupations)
    cell = np.ravel_multi_index((persons.state, group, np.maximum(persons.occupation, 0)), sizes)
    looking = np.where(persons.occupation >= 0, weight, 0.0)
    total: FloatArray = np.bincount(cell, weights=looking, minlength=int(np.prod(sizes))).reshape(
        sizes
    )
    return total


def search_plan(
    field: FloatArray, rows: IntArray, rank: IntArray, data_household: IntArray, step: IntArray
) -> FloatArray:
    """A policy for someone looking for work, by quarters out of work, central values, [P]."""
    situation = np.where(
        rank == 0, Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF
    )
    quarter = np.minimum(step, SPELL_QUARTERS - 1)
    found: FloatArray = field[rows[data_household], situation, quarter, Level.CENTRAL]
    return found


def _job_market(snapshot: Snapshot, base: BaseYear, persons: PersonState) -> JobMarketBase:
    labour, weight = snapshot.labour, base.person_weight
    working = persons.status == Status.EMPLOYED
    leaving = np.where(working, labour.quit_rate[np.maximum(persons.industry, 0)], 0.0)
    out = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.GIG_PART_TIME)
    looking = np.where(out, 1.0, leaving) * weight
    late = np.minimum(persons.quarters_out, SPELL_QUARTERS)
    drop = snapshot.transitions.rehire_pay_drop
    total = float(looking.sum())
    return JobMarketBase(
        network=matching.search_network(
            snapshot.transitions.transitions, snapshot.transitions.retrain_neighbours
        ),
        state_shares=matching.state_shares(labour.emp_state),
        usual_drop=float((looking * (1 - drop[late])).sum()) / total if total > 0 else 1.0,
    )


def price_level(snapshot: Snapshot) -> FloatArray:
    """Average price level of each state, weighted by where its people live, [S]."""
    data = snapshot.households
    parity = snapshot.rules.price_parities
    people = np.zeros_like(parity)
    np.add.at(people, (data.hh_state, data.hh_area), data.hh_weight)
    total = people.sum(axis=1)
    plain = parity[:, AreaType.SUBURB]
    weighted: FloatArray = np.divide(
        (people * parity).sum(axis=1), total, out=plain.copy(), where=total > 0
    )
    return weighted
