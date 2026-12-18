"""Turn the tidy tables and the laws into everything the model needs about the base year."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ripple_engine.conventions import AreaType, FinalDemand, FloatArray
from ripple_engine.types import (
    BridgeArrays,
    EconomyArrays,
    HouseholdArrays,
    LabourArrays,
    RulesArrays,
    TransitionArrays,
)

from pipeline import economy as eco
from pipeline import incomes
from pipeline import labour as lab
from pipeline import tasks as tk
from pipeline.crosswalks.industries import INDUSTRIES, covering, naics_to_bea
from pipeline.crosswalks.occupations import check_sorted, draw_occupations
from pipeline.crosswalks.spending import balance_to_industries, categories, pce_to_industry
from pipeline.laws import FederalTax, Law, rules_arrays
from pipeline.parse.census_btos import EVERYONE
from pipeline.population.package import SIZE, Jobs, build_population, check_arrays
from pipeline.reconcile_report import CrossCheck, report, require
from pipeline.sources import BASE_YEAR
from pipeline.sources.fed_scf import SURVEY_YEAR

ALL_PRICES = "CUUR0000SA0"  # consumer prices, all items, not adjusted for seasons
YEARLY = 13
SIZES = ("small", "medium", "large")


@dataclass(frozen=True, eq=False)
class BaseYearData:
    """Everything but the AI trials and the behaviour measurements."""

    industries: tuple[str, ...]
    occupations: tuple[str, ...]
    occupation_titles: tuple[str, ...]
    job_titles: dict[str, list[str]]  # everyday titles by occupation, for people to search
    occupation_groups: tuple[str, ...]
    states: tuple[str, ...]
    economy: EconomyArrays
    labour: LabourArrays
    households: HouseholdArrays
    rules: RulesArrays
    transitions: TransitionArrays
    bridge: BridgeArrays
    tasks: tk.TaskTable
    kappa: FloatArray  # share of jobs at companies ready to use AI, and its range, [I, 3]
    adoption_today: FloatArray
    foreign_share: float  # of what companies and businesses pay owners, for the registry
    report: str
    savings_gaps: pd.DataFrame


def build_base(
    tables: dict[str, pd.DataFrame],
    laws: Sequence[Law],
    states: Sequence[str],
    params: Mapping[str, float],
    seed: int,
    size: int = SIZE,
    industries: Sequence[str] = tuple(INDUSTRIES),
    reports: Path | None = None,
    low: Mapping[str, float] | None = None,
    high: Mapping[str, float] | None = None,
) -> BaseYearData:
    """Build the base year. The same inputs and seed always give the same arrays.

    low, high: parameters at the ends of their ranges, for the ranges of what rests on them.
    """
    national = {name: eco.national(tables, name, BASE_YEAR) for name in eco.NATIONAL}
    raw = eco.build_economy(tables, industries, eco.PUBLISHED_ROUNDING)
    economy = eco.settle_trade(eco.settle_rounding(raw))
    totals = incomes.household_totals(
        national,
        {name: eco.national(tables, name, incomes.REPORT_YEAR) for name in incomes.EARLIER},
        incomes.tax_returns(tables["wealth_homes"], float(tables["survey_homes"]["weight"].sum())),
    )
    rate = corporate_rate(laws, params["tax.corporate_rate"])
    by_group, holding = eco.corporate_tax_by_group(tables, industries, BASE_YEAR)
    to_governments = (national["federal_corporate_tax"], national["state_corporate_tax"])
    taxed = eco.corporate_taxes(economy, by_group, holding, to_governments, rate)
    payout = eco.payout_share(economy, taxed, totals.owners.paid_out, rate)
    compensation = economy.va[:, 0]

    # Jobs and pay.
    occupations = tuple(sorted(set(tables["matrix_jobs"]["occupation"])))
    check_sorted(list(occupations))
    adults = tables["survey_adults"]
    counted = lab.jobs_by_occupation(tables["matrix_jobs"], industries, occupations, reports)
    counted = lab.share_pooled(counted, compensation, industries)
    paid = lab.build_labour(
        counted,
        tables["wages_by_industry"],
        compensation,
        industries,
        occupations,
        eco.wage_share(tables, industries, BASE_YEAR),
    )
    employed = adults["status"] == 0
    workers = float(adults.loc[employed, "person_weight"].sum())
    people = lab.jobs_to_people(paid, workers)
    by_job = people.emp.sum(axis=0)
    usual_pay = (people.emp * people.wage).sum(axis=0) / np.where(by_job > 0, by_job, 1.0)
    wage_state = lab.state_pay(tables["wages_by_state"], states, occupations, usual_pay)
    rng = np.random.default_rng(seed)
    jobs_table = pd.Series(by_job, index=list(occupations))
    named = adults.assign(occupation=draw_occupations(adults["occupation"], jobs_table, rng))

    # Households.
    rules = rules_arrays(laws, states, price_levels(tables["price_parities"], states))
    jobs = Jobs(
        industries=tuple(industries),
        occupations=occupations,
        states=tuple(states),
        emp=people.emp,
        wage_state=wage_state,
        cash_share=people.cash_share,
        compensation=compensation,
        job_losers=lab.job_losers_looking(tables["job_losers"], industries, BASE_YEAR),
    )
    population = build_population(
        tables, jobs, totals, rules, price_rise(tables["consumer_prices"]), seed, size
    )
    check_arrays(population.arrays)

    weight = population.arrays.hh_weight

    groups = tuple(sorted({code[:2] for code in occupations}))
    labour = LabourArrays(
        emp=people.emp,
        wage=people.wage,
        emp_state=lab.state_jobs(adults, tables["survey_homes"], states, people.emp, industries),
        wage_state=population.wage_state,
        quit_rate=lab.turnover(tables["turnover"], industries, "quits"),
        leave_rate=lab.leaving_work(tables["leaving_work"], industries, BASE_YEAR),
        job_loss_share=lab.job_loss_share(tables["leaving_work"], industries, BASE_YEAR),
        ui_take_up=np.full(len(industries), population.ui_take_up),
        vacancy_rate=lab.turnover(tables["turnover"], industries, "openings"),
        cash_share=people.cash_share,
        occupation_group=np.array([groups.index(code[:2]) for code in occupations]),
        hours=lab.usual_hours(named, occupations),
    )

    homes = population.arrays
    budgets = homes.hh_housing_cost + homes.hh_committed_other + homes.hh_flexible_budget
    by_category = homes.hh_weight @ (budgets[:, None] * homes.hh_budget_shares)
    bought = economy.final_demand[:, FinalDemand.CONSUMPTION]
    bridge = balance_to_industries(
        pce_to_industry(
            tables["spending_bridge"],
            economy.commodity_shares,
            pd.Series(economy.output, index=list(industries)),
        ),
        by_category,
        bought,
    )

    checks = [
        CrossCheck("Value added against GDP", float(raw.va.sum()), national["gdp"], 0.005),
        CrossCheck(
            "Pay by industry against the national total",
            float(compensation.sum()),
            national["compensation"],
            0.005,
        ),
        CrossCheck(
            "Wages by industry against the national total",
            float(people.cash_share @ compensation),
            national["wages"],
            0.01,
        ),
        CrossCheck(
            "Jobs in the matrix against jobs after linking codes",
            float(counted.sum()),
            float(tables["matrix_jobs"]["jobs"].sum()),
            0.001,
        ),
        CrossCheck(
            "Spending by category against the national total",
            float(tables["spending_bridge"][list(_PARTS)].sum().sum()),
            national["spending"],
            0.005,
        ),
        CrossCheck(
            "Dividends going abroad against shares owned abroad",
            national["dividends_abroad"] / national["net_dividends"],
            incomes.owned_abroad(tables["share_ownership"]),
            0.1,
        ),
        CrossCheck(
            "Share of payouts going abroad: the model's setting against the accounts",
            params["dividends.foreign_share"],
            totals.owners.foreign_share,
            0.02,
        ),
        # Ours leave out tax on capital gains, and have no deductions for mortgages or gifts.
        CrossCheck(
            "Federal income tax before credits paid out, against the national total",
            float(weight @ np.maximum(population.taxes.federal, 0)),
            national["federal_tax"],
            0.1,
        ),
        CrossCheck(
            "State income tax against the national total",
            float(weight @ population.taxes.state),
            national["state_tax"],
            0.1,
        ),
        CrossCheck(
            "Household spending against their purchases in the input-output table",
            float(by_category.sum()),
            float(bought.sum()),
            0.005,
        ),
    ]
    require(checks)
    titles = tables["occupations"].set_index("occupation")["title"]
    return BaseYearData(
        industries=tuple(industries),
        occupations=occupations,
        occupation_titles=tuple(str(titles.get(code, code)) for code in occupations),
        job_titles=tk.job_titles(tables["job_titles"], occupations),
        occupation_groups=groups,
        states=tuple(states),
        economy=eco.economy_arrays(economy, taxed, payout),
        labour=labour,
        households=population.arrays,
        rules=rules,
        transitions=TransitionArrays(
            transitions=tk.transitions(
                tables["occupation_moves"], tables["occupation_codes"], occupations, jobs_table
            ),
            retrain_neighbours=tk.retraining_neighbours(tables["related_occupations"], occupations),
            rehire_pay_drop=tk.pay_drop(tables["pay_after_spells"]),
        ),
        bridge=BridgeArrays(
            pce_to_industry=bridge,
            category_group=np.array([int(group) for group in categories().values()]),
        ),
        tasks=tk.build_tasks(tables, occupations, jobs_table),
        kappa=np.column_stack(
            [
                readiness(tables["company_sizes"], industries, values)
                for values in (low or params, params, high or params)
            ]
        ),
        adoption_today=ai_use(tables["ai_use"], industries),
        foreign_share=totals.owners.foreign_share,
        report=report(checks, paid.changes, paid.filled),
        savings_gaps=population.savings_gaps,
    )


_PARTS = ("producers", "transport", "wholesale", "retail")


def corporate_rate(laws: Sequence[Law], registered: float) -> float:
    """Today's federal rate, which the law file and the registry must agree on."""
    rates = [law.corporate_rate for law in laws if isinstance(law, FederalTax)]
    if rates != [registered]:
        raise ValueError(f"the registry has a corporate tax rate of {registered}, the law {rates}")
    return registered


def price_levels(table: pd.DataFrame, states: Sequence[str]) -> FloatArray:
    """Price level by state and area, [S, area], national average 1.

    Cities and suburbs share their state's metropolitan level and rural areas have the other.
    A state with only one of the two has it everywhere.
    """
    wide = table.pivot(index="state", columns="metropolitan", values="index")
    wide = wide.reindex(index=list(states), columns=[False, True])
    if missing := wide.index[wide.isna().all(axis=1)].tolist():
        raise ValueError(f"no price level for {', '.join(missing)}")
    rural = wide[False].fillna(wide[True]).to_numpy(dtype=np.float64)
    metropolitan = wide[True].fillna(wide[False]).to_numpy(dtype=np.float64)
    levels = np.zeros((len(states), len(AreaType)))
    levels[:, AreaType.CITY] = levels[:, AreaType.SUBURB] = metropolitan
    levels[:, AreaType.RURAL] = rural
    return levels


def price_rise(series: pd.DataFrame) -> float:
    """Consumer prices in the base year over those in the year of the wealth survey."""
    yearly = series[(series["series"] == ALL_PRICES) & (series["month"] == YEARLY)]
    level = yearly.set_index("year")["value"]
    return float(level[BASE_YEAR] / level[SURVEY_YEAR])


def readiness(
    sizes: pd.DataFrame, industries: Sequence[str], params: Mapping[str, float]
) -> FloatArray:
    """Share of each industry's jobs at companies ready to use AI: kappa, [I].

    kappa = sum over sizes of (share of jobs at companies of that size x its readiness).
    Government agencies are large organisations, and the company counts leave them out.
    """
    known = matched_sizes(sizes)
    shares = known.reindex(list(industries))
    ready = np.array([params[f"adoption.ready_{size}"] for size in SIZES])
    result: FloatArray = np.where(
        shares.isna().any(axis=1), params["adoption.ready_large"], shares.to_numpy() @ ready
    )
    return result


def matched_sizes(sizes: pd.DataFrame) -> pd.DataFrame:
    """Share of jobs by company size, from the most detailed codes that fit each industry."""
    table = naics_to_bea(sizes)
    table = table[table["bea"] != ""]
    length = table["industry"].str.len()
    table = table[length == length.groupby(table["bea"]).transform("min")]
    wide = table.pivot_table(index="bea", columns="size", values="jobs", aggfunc="sum")
    wide = wide.reindex(columns=list(SIZES)).fillna(0.0)
    return wide[wide.sum(axis=1) > 0].div(wide.sum(axis=1), axis=0)


# The survey names sectors that have several codes by the first one.
_WHOLE_SECTORS = {"31": "31-33", "44": "44-45", "48": "48-49"}


def ai_use(table: pd.DataFrame, industries: Sequence[str]) -> FloatArray:
    """Share of companies already using AI, from the survey's sectors, [I].

    Sectors the survey doesn't cover, such as farming and government, get the share of all
    companies, or if that isn't known the average of the sectors it does cover.
    """
    by_sector = table.set_index("sector")["share"].rename(index=_WHOLE_SECTORS)
    everywhere = float(by_sector.get(EVERYONE, by_sector.mean()))
    found = [covering(one, list(by_sector.index)) for one in industries]
    return np.array([float(by_sector[code]) if code else everywhere for code in found])
