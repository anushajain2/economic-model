"""What changes from quarter to quarter, and where every run starts."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ripple_engine.accounts import Ledger, Stocks, opening_stocks
from ripple_engine.conventions import (
    FinalDemand,
    FloatArray,
    Sector,
    Situation,
    Unit,
    ValueAdded,
)
from ripple_engine.io_model import (
    Inputs,
    RealDemand,
    ai_supplier_mix,
    domestic_final_demand,
    leontief_inverse,
    solve_output,
)
from ripple_engine.types import ArrayBundle, HouseholdState, PersonState, Snapshot, array


@dataclass(frozen=True, eq=False)
class EconomyState(ArrayBundle):
    """Industries. Output is in base-year dollars; profits are before tax."""

    prices: FloatArray = array("I", unit=Unit.PRICE_INDEX)
    output: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    labour_coef: FloatArray = array("I", "O", unit=Unit.COUNT)  # workers per $ of output
    ai_spend: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    profits: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    retained: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


@dataclass(frozen=True, eq=False)
class LabourState(ArrayBundle):
    """Job openings, local pay, and the rise in AI adoption since the base year."""

    vacancies: FloatArray = array("S", "O", unit=Unit.COUNT)
    wage: FloatArray = array("S", "O", unit=Unit.DOLLARS_PER_QUARTER)
    adoption_change: FloatArray = array("I", unit=Unit.FRACTION)


@dataclass(frozen=True)
class GovState:
    """Government's receipts and payments this quarter by kind, and its debt, in dollars."""

    revenue: Mapping[str, float]
    spending: Mapping[str, float]
    debt: float


@dataclass(frozen=True)
class AccountsState:
    stocks: Stocks
    ledger: Ledger


@dataclass(frozen=True)
class State:
    """Everything at the end of a quarter. Steps return new states and never change old ones."""

    quarter: int
    economy: EconomyState
    labour: LabourState
    households: HouseholdState
    persons: PersonState
    government: GovState
    accounts: AccountsState


@dataclass(frozen=True)
class BaseYear:
    """Base-year facts that every quarter refers back to, worked out once per run."""

    inputs: Inputs
    import_share: FloatArray
    import_price: FloatArray
    demand: RealDemand
    output: FloatArray
    workers_per_output: FloatArray  # per base-year dollar, [I, O]
    hourly_wage: FloatArray  # [I, O]
    ai_supplier_mix: FloatArray
    person_weight: FloatArray


def base_year(snapshot: Snapshot) -> BaseYear:
    """Inputs, demand and output in the base year, when every price is 1.

    Inventory changes count as investment. Invariant: output meets base-year demand exactly.
    """
    economy = snapshot.economy
    use = economy.final_demand
    inputs = Inputs(domestic=economy.A_dom, imported=economy.A - economy.A_dom)
    demand = RealDemand(
        consumption=use[:, FinalDemand.CONSUMPTION],
        government=use[:, FinalDemand.GOVERNMENT],
        investment=use[:, FinalDemand.INVESTMENT] + use[:, FinalDemand.INVENTORIES],
        exports=use[:, FinalDemand.EXPORTS],
    )
    home_demand = domestic_final_demand(demand, economy.import_share)
    output = solve_output(leontief_inverse(inputs.domestic), home_demand)
    supplies_ai = np.array(snapshot.meta.ai_supplier_mask)
    return BaseYear(
        inputs=inputs,
        import_share=economy.import_share,
        import_price=np.ones_like(economy.import_share),
        demand=demand,
        output=output,
        workers_per_output=snapshot.labour.emp / output[:, None],
        hourly_wage=snapshot.labour.wage / snapshot.labour.hours,
        ai_supplier_mix=ai_supplier_mix(supplies_ai, output),
        person_weight=snapshot.households.hh_weight[snapshot.households.p_household],
    )


def government_state(ledger: Ledger, debt: float) -> GovState:
    """Government's side of every payment in the ledger, summed by kind."""
    revenue: dict[str, float] = {}
    spending: dict[str, float] = {}
    for posting in ledger.postings:
        if posting.payee is Sector.GOVERNMENT:
            revenue[posting.kind] = revenue.get(posting.kind, 0.0) + posting.received
        if posting.payer is Sector.GOVERNMENT:
            spending[posting.kind] = spending.get(posting.kind, 0.0) + posting.paid
    return GovState(MappingProxyType(revenue), MappingProxyType(spending), debt)


def initial_state(snapshot: Snapshot, base: BaseYear) -> State:
    """The end of the base year, just before quarter 0.

    Household savings are real balances. Credit used, arrears and the balances of firms,
    government and the rest of the world start at zero, so they show changes since then.
    """
    households = _initial_households(snapshot)
    stocks = opening_stocks(households, snapshot.households.hh_weight, 0.0, 0.0, 0.0)
    ledger = Ledger(quarter=-1)
    zeros = np.zeros_like(base.output)
    return State(
        quarter=-1,
        economy=EconomyState(
            prices=np.ones_like(base.output),
            output=base.output,
            labour_coef=base.workers_per_output,
            ai_spend=zeros,
            profits=snapshot.economy.va[:, ValueAdded.OPERATING_SURPLUS],
            retained=zeros,
        ),
        labour=LabourState(
            vacancies=np.zeros_like(snapshot.labour.wage_state),
            wage=snapshot.labour.wage_state,
            adoption_change=zeros,
        ),
        households=households,
        persons=_initial_persons(snapshot),
        government=government_state(ledger, stocks.government_debt),
        accounts=AccountsState(stocks, ledger),
    )


def _initial_households(snapshot: Snapshot) -> HouseholdState:
    """spending_hk = (housing + other committed + flexible) x budget share, $ a quarter."""
    data = snapshot.households
    zeros = np.zeros_like(data.hh_weight)
    total = data.hh_housing_cost + data.hh_committed_other + data.hh_flexible_budget
    return HouseholdState(
        savings=data.hh_liquid_savings,
        credit_used=zeros,
        arrears=zeros,
        income=zeros,
        spending=total[:, None] * data.hh_budget_shares,
        situations=np.zeros((zeros.size, len(Situation)), dtype=np.bool_),
    )


def _initial_persons(snapshot: Snapshot) -> PersonState:
    data = snapshot.households
    none = np.zeros_like(data.p_status)
    return PersonState(
        status=data.p_status,
        industry=data.p_industry,
        occupation=data.p_occupation,
        state=data.hh_state[data.p_household],
        wage=data.p_wage,
        hours=data.p_hours,
        quarters_out=none,
        ui_weeks_left=data.p_ui_weeks,
        reservation=np.ones_like(data.p_wage),
        retraining_left=none,
    )
