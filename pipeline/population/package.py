"""Put households and adults together as the engine reads them."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from ripple_engine import government
from ripple_engine.conventions import (
    NO_INDEX,
    QUARTERS_PER_YEAR,
    SPELL_QUARTERS,
    WEEKS_PER_QUARTER,
    FloatArray,
    Status,
)
from ripple_engine.households import earner_rank
from ripple_engine.types import BoolArray, HouseholdArrays, IntArray, RulesArrays

from pipeline import incomes
from pipeline.crosswalks.industries import POOLED, sector_of
from pipeline.crosswalks.occupations import draw_occupations
from pipeline.labour import bea_industry
from pipeline.population.budgets import Budgets, HealthCare, build_budgets, donor_table
from pipeline.population.incomes import (
    BenefitIncome,
    OwnerIncome,
    benefit_income,
    employer_care,
    other_means,
    owner_income,
    plan_rates,
    spread,
)
from pipeline.population.match import NEAREST, MatchKeys, match_donors
from pipeline.population.rake import Margin, RakeResult, rake
from pipeline.population.rules_apply import Claims, benefit_if_laid_off, starting_claims
from pipeline.population.sample import adults_of, draw_sample, income_fifths, percentile
from pipeline.sources import BASE_YEAR
from pipeline.surveys import kind_of

SIZE = 75_000  # households
WEEKS_PER_YEAR = WEEKS_PER_QUARTER * QUARTERS_PER_YEAR
AGE_BANDS = (18, 25, 35, 45, 55, 65, 75)  # lowest age in each
FEWEST_WORKERS = 30  # survey records behind a total worth matching on its own
LARGE_GAP = 0.15  # between our typical savings and the check survey's


@dataclass(frozen=True, eq=False)
class Jobs:
    """The job market the households have to fill. Pay includes benefits and employer taxes."""

    industries: tuple[str, ...]
    occupations: tuple[str, ...]
    states: tuple[str, ...]
    emp: FloatArray  # workers, [I, O]
    wage_state: FloatArray  # dollars a quarter, [S, O]
    cash_share: FloatArray  # [I]
    compensation: FloatArray  # dollars a quarter, [I]
    job_losers: FloatArray  # share of job-seekers from each industry who lost their job, [I]


@dataclass(frozen=True, eq=False)
class Population:
    arrays: HouseholdArrays
    raking: RakeResult
    savings_gaps: pd.DataFrame
    wage_state: FloatArray  # local pay at the level these workers earn, [S, O]
    taxes: government.TaxBreakdown  # in the base year, by home
    ui_take_up: float  # share of people who lose a job and can claim benefit that do


def build_population(
    tables: dict[str, pd.DataFrame],
    jobs: Jobs,
    totals: incomes.HouseholdTotals,
    rules: RulesArrays,
    wealth_inflation: float,
    seed: int,
    size: int = SIZE,
) -> Population:
    """Synthetic households from a sample of the main survey, filled in from the others.

    People are re-weighted until counts match official totals. Dollar amounts are then scaled to
    the national accounts, because surveys mostly miss dollars, not people. wealth_inflation:
    prices in the base year over those in the year of the wealth survey.
    """
    rng = np.random.default_rng(seed)
    homes = tables["survey_homes"]
    homes = homes[homes["state"].isin(jobs.states)]
    sample = draw_sample(homes, size, rng)
    adults = adults_of(sample, tables["survey_adults"])
    home = adults["household"].to_numpy(dtype=np.int64)
    places = {code: i for i, code in enumerate(jobs.states)}
    state: IntArray = np.array(sample["state"].map(places), dtype=np.int64)

    industry, occupation = place_workers(adults, jobs, rng)
    industry, occupation = settle_jobs(
        industry,
        occupation,
        (adults["status"] == Status.EMPLOYED).to_numpy(),
        sample["weight"].to_numpy(dtype=np.float64)[home],
        jobs,
        rng,
    )
    everyone = tables["survey_adults"][tables["survey_adults"]["home"].isin(homes["home"])]
    margins = [
        households_by_state(state, homes, jobs.states),
        adults_by_age(home, adults["age"].to_numpy(), everyone),
        *workers_by_job(home, adults["status"].to_numpy(), industry, occupation, jobs),
    ]
    raked = rake(sample["weight"].to_numpy(dtype=np.float64), margins)
    weights = raked.weights

    about = _describe(sample, adults, weights)
    wealth = tables["wealth_homes"].assign(
        level=lambda table: percentile(table["income"], table["weight"])
    )
    richest = match_donors(about, wealth, WEALTH_KEYS, NEAREST, rng)
    owned = wealth.iloc[richest].reset_index(drop=True)
    spenders = donor_table(tables["spending_homes"]).assign(
        spender_kind=lambda table: table["kind"],
        level=lambda table: percentile(table["income"], table["weight"]),
    )
    for region in REGIONS:
        spenders[f"region_{region}"] = (spenders["region"] == region).astype(float)
    buyer = match_donors(about, spenders, SPENDING_KEYS, NEAREST, rng)

    area = sample["area"].to_numpy(dtype=np.int64)
    benefits = benefit_income(adults, home, weights, totals.benefits)
    children = _children(sample).sum(axis=1)
    insured = employer_care(adults, home, children, weights, totals.employer_care)
    savings = owned["liquid_savings"].to_numpy(dtype=np.float64)
    free_banking = spread(totals.free_banking, savings, weights, "bank services")
    budgets = build_budgets(
        spenders,
        buyer,
        sample,
        weights,
        rules.price_parities[state, area],
        HealthCare(benefits.medical + insured, totals.medicines),
        free_banking,
        tables["spending_bridge"],
    )
    wage, wage_state = worker_pay(adults, industry, occupation, state[home], weights[home], jobs)
    cash = wage * np.where(industry >= 0, jobs.cash_share[industry], 1.0)
    status = adults["status"].to_numpy(dtype=np.int64)
    spells = tables["job_loss_spells"]
    spells = spells[spells["year"] == BASE_YEAR]
    claims = starting_claims(
        status == Status.UNEMPLOYED,
        np.where(industry >= 0, jobs.job_losers[np.maximum(industry, 0)], 0.0),
        benefit_if_laid_off(cash, state[home], status, rules, also=status == Status.UNEMPLOYED),
        rules.ui_weeks[state[home]],
        (spells["weeks"].to_numpy(dtype=np.int64), spells["people"].to_numpy(dtype=np.float64)),
        weights[home],
        totals.benefits.unemployment,
        rng.random((2, len(adults))),
    )
    owners = owner_income(
        owned["dividends"].to_numpy(dtype=np.float64),
        owned["business_income"].to_numpy(dtype=np.float64),
        owned["own_business"].to_numpy(dtype=np.float64),
        owned["retirement_savings"].to_numpy(dtype=np.float64),
        weights,
        totals.owners,
    )
    arrays = _arrays(
        sample, adults, owned, budgets, weights, state, industry, occupation, wage,
        cash, benefits, owners, free_banking, totals.savings, claims, wealth_inflation,
    )  # fmt: skip
    payouts = owners.share * (totals.owners.dividends + totals.owners.business)
    units = government.tax_units(arrays, earner_rank(arrays))
    taxes = government.usual_taxes(cash, payouts, units, arrays, rules)
    arrays = replace(arrays, hh_other_means=other_means(arrays, cash, payouts, taxes.total, rules))
    gaps = compare_savings(arrays, sample["region"].to_numpy(), tables["savings_check"])
    return Population(arrays, raked, gaps, wage_state, taxes, claims.take_up)


# --- what households are matched on ---

REGIONS = (1, 2, 3, 4)
WEALTH_KEYS = MatchKeys(("kind", "tenure"), ("age", "children", "education", "level"))
SPENDING_KEYS = MatchKeys(
    ("spender_kind", "tenure"), ("children", "level", *(f"region_{one}" for one in REGIONS))
)


def _describe(sample: pd.DataFrame, adults: pd.DataFrame, weights: FloatArray) -> pd.DataFrame:
    """Each household as the donor surveys would describe it.

    Income is compared by rank, because the surveys define it differently. The wealth survey
    doesn't count other adults, so households that have some are matched on the family in them.
    """
    head = adults.sort_values(["household", "head"], ascending=[True, False], kind="stable")
    head = head.drop_duplicates("household").set_index("household")
    children = sample[["children_0_4", "children_5_12", "children_13_17"]].sum(axis=1)
    none = pd.Series(0, index=sample.index)
    table = pd.DataFrame(
        {
            "kind": kind_of(sample["partner"], children, none),
            "spender_kind": sample["kind"],
            "tenure": sample["tenure"],
            "age": head["age"].astype(float),
            "children": children.astype(float),
            "education": head["education"].astype(float),
            "level": percentile(sample["income"], pd.Series(weights)),
        }
    )
    for region in REGIONS:
        table[f"region_{region}"] = (sample["region"] == region).astype(float)
    return table


# --- national totals to match ---


def households_by_state(state: IntArray, homes: pd.DataFrame, states: Sequence[str]) -> Margin:
    target = homes.groupby("state")["weight"].sum().reindex(list(states), fill_value=0.0)
    one_each = np.arange(state.size)
    return Margin("households by state", one_each, state, np.ones(state.size), target.to_numpy())


def adults_by_age(home: IntArray, age: IntArray, everyone: pd.DataFrame) -> Margin:
    """Adults by age band, from every adult in the survey, not only the ones drawn."""

    def band(ages: IntArray) -> IntArray:
        return np.searchsorted(AGE_BANDS, ages, side="right") - 1

    target = np.bincount(
        band(everyone["age"].to_numpy()),
        weights=everyone["person_weight"],
        minlength=len(AGE_BANDS),
    ).astype(np.float64)
    return Margin("adults by age", home, band(age), np.ones(home.size), target)


def workers_by_job(
    home: IntArray, status: IntArray, industry: IntArray, occupation: IntArray, jobs: Jobs
) -> list[Margin]:
    """Workers by industry, and by broad sector and occupation group.

    Combinations with few survey records are joined within their sector, because a handful of
    people can't stand for a whole occupation.
    """
    working = status == Status.EMPLOYED
    who, where, what = home[working], industry[working], occupation[working]
    sectors = np.array([sector_of(code) for code in jobs.industries])
    groups = np.array([code[:2] for code in jobs.occupations])
    cells = pd.MultiIndex.from_product([sorted(set(sectors)), [*sorted(set(groups)), "rest"]])
    place = {pair: i for i, pair in enumerate(cells)}
    code = np.array([[place[sector, group] for group in groups] for sector in sectors])
    target = np.bincount(code.ravel(), weights=jobs.emp.ravel(), minlength=len(cells))
    cell = code[where, what]
    records = np.bincount(cell, minlength=len(cells))
    rest = np.array([place[sector, "rest"] for sector, _ in cells])
    final = np.where((records < FEWEST_WORKERS) | (target == 0), rest, np.arange(len(cells)))
    joined = np.bincount(final, weights=target, minlength=len(cells)).astype(np.float64)
    one_each = np.ones(who.size)
    return [
        Margin("workers by industry", who, where, one_each, jobs.emp.sum(axis=1)),
        Margin("workers by sector and occupation group", who, final[cell], one_each, joined),
    ]


# --- jobs and pay ---


def place_workers(
    adults: pd.DataFrame, jobs: Jobs, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """The industry and occupation of everyone in the workforce, [P] each, or -1.

    People outside it who had a job in the last few years keep that one, so they can come back.
    Broad job codes are split by how many work in each detailed job. Anyone whose industry or
    occupation is unknown, such as the armed forces, gets one that is usual for the other.
    """
    status = adults["status"]
    in_market = (
        status.isin([Status.EMPLOYED, Status.UNEMPLOYED]).to_numpy()
        | ((status == Status.OUT_OF_WORKFORCE) & (adults["occupation"] != "")).to_numpy()
    )
    place = {code: i for i, code in enumerate(jobs.industries)}
    number = {code: i for i, code in enumerate(jobs.occupations)}
    by_job = pd.Series(jobs.emp.sum(axis=0), index=list(jobs.occupations))
    named = draw_occupations(adults["occupation"].where(in_market, ""), by_job, rng)
    occupation: IntArray = np.array(named.map(number).fillna(NO_INDEX), dtype=np.int64)
    industry: IntArray = np.array(
        [
            place.get(bea_industry(str(code), int(employer)), NO_INDEX) if wanted else NO_INDEX
            for code, employer, wanted in zip(
                adults["industry"], adults["employer"], in_market, strict=True
            )
        ],
        dtype=np.int64,
    )
    size = jobs.emp.sum(axis=1)
    for group in POOLED:
        rows = np.array([place[code] for code in group if code in place], dtype=np.int64)
        pooled = np.isin(industry, rows)
        if rows.size > 1 and size[rows].sum() > 0:
            industry[pooled] = rng.choice(rows, pooled.sum(), p=size[rows] / size[rows].sum())
    industry[(industry >= 0) & (size[np.maximum(industry, 0)] == 0)] = NO_INDEX

    everywhere = jobs.emp.sum(axis=0) / jobs.emp.sum()
    for one in np.flatnonzero(in_market & (occupation < 0)):
        known = industry[one] >= 0
        mix = jobs.emp[industry[one]] / size[industry[one]] if known else everywhere
        occupation[one] = rng.choice(mix.size, p=mix)
    for one in np.flatnonzero(in_market & (industry < 0)):
        mix = jobs.emp[:, occupation[one]]
        mix = mix if mix.sum() > 0 else size
        industry[one] = rng.choice(mix.size, p=mix / mix.sum())
    return industry, occupation


def settle_jobs(
    industry: IntArray,
    occupation: IntArray,
    working: BoolArray,
    weight: FloatArray,
    jobs: Jobs,
    rng: np.random.Generator,
) -> tuple[IntArray, IntArray]:
    """Industries and occupations after moving as few workers as needed to match job records.

    People describe their industry differently from the records of companies: head-office staff
    name the company's trade, for example. Within each occupation group, workers of industries
    with more than their share move at random to those with less. They keep their occupation
    unless the new industry has nobody in it, and then get a usual one from the same group. How
    many people work in each group is left for the weights to settle.
    """
    where, what = industry.copy(), occupation.copy()
    group = np.array([code[:2] for code in jobs.occupations])
    for one in sorted(set(group)):
        columns = np.flatnonzero(group == one)
        who = np.flatnonzero(working & (industry >= 0) & (group[occupation] == one))
        wanted = jobs.emp[:, columns].sum(axis=1)
        if who.size == 0 or wanted.sum() == 0:
            continue
        found = np.bincount(industry[who], weights=weight[who], minlength=wanted.size)
        wanted = wanted * found.sum() / wanted.sum()
        short = np.maximum(wanted - found, 0.0)
        surplus = np.divide(found - wanted, found, out=np.zeros_like(found), where=found > 0)
        moving = who[rng.random(who.size) < surplus[industry[who]]]
        if moving.size == 0 or short.sum() == 0:
            continue
        where[moving] = rng.choice(wanted.size, moving.size, p=short / short.sum())
        for person in moving[jobs.emp[where[moving], occupation[moving]] == 0]:
            mix = jobs.emp[where[person], columns]
            what[person] = rng.choice(columns, p=mix / mix.sum())
    return where, what


def worker_pay(
    adults: pd.DataFrame,
    industry: IntArray,
    occupation: IntArray,
    state: IntArray,
    weight: FloatArray,
    jobs: Jobs,
) -> tuple[FloatArray, FloatArray]:
    """Everything an employer spends on each worker, [P], and local pay to match, [S, O].

    Reported pay is spread over the weeks worked. People who worked less than a quarter of the
    year, or reported no pay, get what their job usually pays where they live, for their hours.
    Each industry's workers then add up to its compensation, and the table of local pay moves
    to the same level. People out of work have the pay they would get, or got in their last job.
    """
    status = adults["status"].to_numpy()
    in_market = industry >= 0
    weeks = adults["weeks"].to_numpy(dtype=np.float64)
    earned = adults["earnings"].to_numpy(dtype=np.float64)
    reported = (earned > 0) & (weeks >= WEEKS_PER_QUARTER)
    hours = adults["hours"].to_numpy(dtype=np.float64)
    worked = status == Status.EMPLOYED
    usual = float(np.average(hours[worked], weights=weight[worked]))
    share = np.where(hours > 0, hours / usual, 1.0)
    local = jobs.wage_state[state, np.maximum(occupation, 0)] * share
    full = earned * WEEKS_PER_YEAR / np.maximum(weeks, 1) / jobs.cash_share[industry]
    pay = np.where(in_market, np.where(reported, full, local), 0.0)
    bill = np.bincount(
        industry[worked], weights=(weight * pay)[worked], minlength=len(jobs.industries)
    )
    scale = np.divide(jobs.compensation, bill, out=np.ones_like(bill), where=bill > 0)
    pay = pay * np.where(in_market, scale[industry], 0.0)
    level = local_pay(jobs.wage_state, pay, weight, state, occupation, worked, jobs.occupations)
    usual_there = level[state, np.maximum(occupation, 0)] * share
    result: FloatArray = np.where(in_market & ~worked & ~reported, usual_there, pay)
    return result, level


def local_pay(
    wage_state: FloatArray,
    wage: FloatArray,
    weight: FloatArray,
    state: IntArray,
    occupation: IntArray,
    working: BoolArray,
    codes: Sequence[str],
) -> FloatArray:
    """Pay by state and occupation, moved to the level today's workers earn, [S, O].

    Each occupation is multiplied by what its workers earn / what the table says they would.
    New workers are paid from this table, so without it total pay would drift as people change
    jobs. Occupations with few survey records use the ratio for their whole group.
    """
    who, what = np.flatnonzero(working), occupation[working]
    groups = sorted({code[:2] for code in codes})
    group = np.array([groups.index(code[:2]) for code in codes])
    earned = weight[who] * wage[who]
    listed = weight[who] * wage_state[state[who], what]

    def ratio(cells: IntArray, n: int) -> FloatArray:
        actual = np.bincount(cells, weights=earned, minlength=n)
        table = np.bincount(cells, weights=listed, minlength=n)
        everyone = np.full(n, earned.sum() / listed.sum())
        return np.divide(actual, table, out=everyone, where=table > 0)

    records = np.bincount(what, minlength=len(codes))
    own, shared = ratio(what, len(codes)), ratio(group[what], len(groups))[group]
    return wage_state * np.where(records >= FEWEST_WORKERS, own, shared)


# --- the arrays themselves ---


def _arrays(
    sample: pd.DataFrame,
    adults: pd.DataFrame,
    owned: pd.DataFrame,
    budgets: Budgets,
    weights: FloatArray,
    state: IntArray,
    industry: IntArray,
    occupation: IntArray,
    wage: FloatArray,
    cash: FloatArray,
    benefits: BenefitIncome,
    owners: OwnerIncome,
    free_banking: FloatArray,
    savings: incomes.Savings,
    claims: Claims,
    wealth_inflation: float,
) -> HouseholdArrays:
    n, home = len(sample), adults["household"].to_numpy()
    status = adults["status"].to_numpy(dtype=np.int64)
    housing, committed, flexible = budgets.parts()
    total = budgets.spending.sum(axis=1)
    quarters_out = np.clip(np.round(_weeks_out(adults) / WEEKS_PER_QUARTER), 1, SPELL_QUARTERS)

    def by_home(values: pd.Series | FloatArray) -> FloatArray:
        return np.bincount(home, weights=values, minlength=n).astype(np.float64)

    # The survey's interest includes dividends and rent, and the accounts' total leaves out
    # dividends, which owners get separately. So its amounts only say who gets a share.
    interest = np.maximum(by_home(adults["interest"]), 0)
    interest = spread(savings.interest_and_rent, interest, weights, "interest")
    # Pensions stay as reported. The accounts' total also counts savings that people move from
    # one retirement account to another.
    pensions = by_home(adults["pension"])
    working = status == Status.EMPLOYED
    plan_own, plan_employer = plan_rates(
        by_home(np.where(working, cash, 0.0)),
        by_home(np.where(working, wage, 0.0)),
        owned["retirement_savings"].to_numpy() > 0,
        weights,
        savings,
    )

    def dollars(name: str) -> FloatArray:
        return owned[name].to_numpy(dtype=np.float64) * wealth_inflation

    return HouseholdArrays(
        hh_weight=weights,
        hh_state=state.astype(np.int64),
        hh_area=sample["area"].to_numpy(dtype=np.int64),
        hh_kind=sample["kind"].to_numpy(dtype=np.int64),
        hh_tenure=sample["tenure"].to_numpy(dtype=np.int64),
        hh_children=_children(sample),
        hh_income_fifth=income_fifths(sample["income"], pd.Series(weights)),
        hh_housing_cost=housing,
        hh_committed_other=committed,
        hh_flexible_budget=flexible,
        hh_budget_shares=budgets.spending / total[:, None],
        hh_liquid_savings=dollars("liquid_savings"),
        hh_credit_available=np.maximum(dollars("card_limit") - dollars("card_balance"), 0),
        hh_min_debt_payment=dollars("debt_payment") + budgets.home_debt,
        hh_retirement_savings=dollars("retirement_savings"),
        hh_equity_share=owners.share,
        hh_business_part=owners.business_part,
        hh_dividend_part=owners.dividend_part,
        hh_public_income=benefits.total,
        hh_social_security=benefits.social_security,
        hh_private_income=pensions + interest + owners.from_abroad + free_banking,
        hh_private_taxed=pensions + savings.taxed * interest + owners.abroad_business,
        hh_private_dividends=owners.abroad_dividends,
        hh_plan_own=plan_own,
        hh_plan_employer=plan_employer,
        hh_own_rent=budgets.own_rent,
        hh_other_means=np.zeros(n),  # needs all the others
        p_household=home.astype(np.int64),
        p_age=adults["age"].to_numpy(dtype=np.int64),
        p_marital=adults["marital"].to_numpy(dtype=np.int64),
        p_education=adults["education"].to_numpy(dtype=np.int64),
        p_status=status,
        p_occupation=occupation,
        p_industry=industry,
        p_wage=wage,
        p_hours=np.where(status == Status.EMPLOYED, adults["hours"], 0.0).astype(np.float64),
        p_employer_insurance=adults["employer_insurance"].to_numpy(dtype=np.bool_),
        p_ui_weekly=claims.weekly,
        p_ui_weeks=claims.weeks,
        p_quarters_out=np.where(status == Status.UNEMPLOYED, quarters_out, 0).astype(np.int64),
    )


def _weeks_out(adults: pd.DataFrame) -> FloatArray:
    """Weeks without work in the last year, [P]."""
    weeks: FloatArray = WEEKS_PER_YEAR - adults["weeks"].to_numpy(dtype=np.float64)
    return weeks


def _children(sample: pd.DataFrame) -> IntArray:
    """Children by age band, [H, ChildAge]."""
    return sample[["children_0_4", "children_5_12", "children_13_17"]].to_numpy(np.int64)


# --- checks against another survey ---


def weighted_median(values: FloatArray, weights: FloatArray) -> float:
    order = np.argsort(values, kind="stable")
    reach = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(reach, reach[-1] / 2)])


def compare_savings(data: HouseholdArrays, region: IntArray, check: pd.DataFrame) -> pd.DataFrame:
    """Typical savings by kind, income fifth and region, against the check survey's.

    `large` marks gaps over 15%, for someone to review.
    """
    theirs = check.assign(fifth=income_fifths(check["income"], check["weight"]))
    ours = {"kind": data.hh_kind, "fifth": data.hh_income_fifth, "region": region}
    rows = []
    for name, codes in ours.items():
        for code in sorted(set(codes.tolist()) & set(theirs[name].tolist())):
            mine, other = codes == code, theirs[theirs[name] == code]
            typical = weighted_median(data.hh_liquid_savings[mine], data.hh_weight[mine])
            published = weighted_median(other["savings"].to_numpy(), other["weight"].to_numpy())
            gap = abs(typical - published) / max(published, 1.0)
            rows.append((name, code, typical, published, gap, gap > LARGE_GAP))
    return pd.DataFrame(rows, columns=["group", "code", "ours", "published", "gap", "large"])


def check_arrays(data: HouseholdArrays) -> None:
    """Budgets make sense for every household, and every worker has a job."""
    for name in ("hh_housing_cost", "hh_committed_other", "hh_flexible_budget", "hh_own_rent"):
        if (getattr(data, name) < 0).any():
            raise ValueError(f"{name} is negative for someone")
    if (data.hh_own_rent > data.hh_housing_cost).any():
        raise ValueError("someone saves more rent than their housing is worth")
    working = data.p_status == Status.EMPLOYED
    if ((data.p_industry < 0) | (data.p_occupation < 0))[working].any():
        raise ValueError("someone works without an industry or an occupation")
