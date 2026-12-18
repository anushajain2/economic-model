"""One quarter, in a fixed order: companies, prices, incomes, spending, output, jobs, accounts.

Dimension letters: H households, P adults, S states, I industries, O occupations, K spending
categories. Money is dollars a quarter.
"""

from dataclasses import dataclass, replace

import numpy as np

from ripple_engine import accounts, firms, government, households, matching, rules_eval, wages
from ripple_engine import io_model as io
from ripple_engine.accounts import Ledger
from ripple_engine.adoption import ai_spending, freed_hours
from ripple_engine.conventions import (
    CHOICE_DRAWS,
    CHURN_DRAWS,
    LAYOFF_DRAWS,
    MATCHING_DRAWS,
    MONTHS_PER_QUARTER,
    NO_INDEX,
    QUARTERS_PER_YEAR,
    FloatArray,
    Level,
    Searcher,
    Sector,
    Situation,
    Status,
    Unit,
)
from ripple_engine.flows import CompanyFlows, HouseholdFlows
from ripple_engine.households import HouseholdPlan
from ripple_engine.measures import employment, wage_bill
from ripple_engine.setup import Setup, search_plan, seekers_by_cell
from ripple_engine.state import (
    AccountsState,
    EconomyState,
    LabourState,
    State,
    government_state,
    initial_spending,
)
from ripple_engine.types import ArrayBundle, BoolArray, HouseholdState, IntArray, PersonState, array


@dataclass(frozen=True)
class Streams:
    """One quarter's random generators, one per module."""

    firms: np.random.Generator
    matching: np.random.Generator
    households: np.random.Generator


@dataclass(frozen=True, eq=False)
class Normal:
    """The same quarter of the run without changes, with the same luck."""

    vacancies: FloatArray  # [S, O]
    seekers: FloatArray  # [S, O]
    dividends: FloatArray  # [I]
    spending_factor: FloatArray  # keeps the baseline's spending at its base-year level, [K]
    matching: float  # hiring efficiency that keeps its employment steady
    usual_drop: float  # average of 1 - the fall in pay on finding a job, over job-seekers
    entry: float  # chance of starting to look for work that keeps its workforce steady
    spending: FloatArray | None  # [H, K]; kept only when spending is held at this level


# --- companies ---


@dataclass(frozen=True, eq=False)
class CompanyPlan(ArrayBundle):
    """What companies decide before output is known, planning with last quarter's output."""

    hours_per_output: FloatArray = array("I", "O", unit=Unit.HOURS_PER_QUARTER)
    ai_per_output: FloatArray = array("I", unit=Unit.FRACTION)
    ai_tax_per_output: FloatArray = array("I", unit=Unit.FRACTION)
    layoffs: FloatArray = array("I", "O", unit=Unit.COUNT)
    freezes: FloatArray = array("I", "O", unit=Unit.COUNT)
    redeployed: FloatArray = array("I", "O", unit=Unit.COUNT)
    saved: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    unit_cost_change: FloatArray = array("I", unit=Unit.FRACTION)
    raises: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    investment: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


def plan_companies(state: State, quarter: int, setup: Setup, staff: FloatArray) -> CompanyPlan:
    """Split newly freed hours and the savings. staff: people at work now, [I, O].

    Only hours freed since last quarter can end jobs, or the same job would be cut twice.
    Savings come from all the hours AI does.
    """
    ai, labour, base = setup.ai, setup.snapshot.labour, setup.base
    cost_share, output = setup.snapshot.exposure.ai_cost_share, state.economy.output
    rise = ai.rise(quarter)
    hours = freed_hours(rise, base.workers_per_output, labour.hours, ai.saving, ai.passes)
    spent, tax = ai_spending(hours, base.hourly_wage, cost_share, ai.cost_scale, ai.tax_rate)
    if not setup.channels.ai_spending:
        spent, tax = np.zeros_like(spent), np.zeros_like(tax)

    newly = np.maximum(rise - ai.rise(quarter - 1), 0)
    new_hours = freed_hours(newly, setup.staff_per_output, labour.hours, ai.saving, ai.passes)
    quit_hours = staff * labour.quit_rate[:, None] * labour.hours
    split = firms.split_freed_hours(new_hours * output[:, None], setup.companies.freed, quit_hours)

    with_tax = ai.cost_scale * (1 + ai.tax_rate)
    saved = firms.savings(hours * output[:, None], base.hourly_wage, cost_share, with_tax)
    decisions = firms.savings_decisions(saved, setup.companies.saved, output)
    passed_on = decisions.unit_cost_change
    return CompanyPlan(
        hours_per_output=hours,
        ai_per_output=spent,
        ai_tax_per_output=tax,
        layoffs=firms.positions(split.layoff, labour.hours),
        freezes=firms.positions(split.freeze, labour.hours),
        redeployed=firms.positions(split.redeploy, labour.hours),
        saved=saved,
        unit_cost_change=passed_on if setup.channels.prices else np.zeros_like(passed_on),
        raises=decisions.raises,
        investment=decisions.investment,
    )


# --- incomes ---


def pay_incomes(
    state: State, plan: CompanyPlan, setup: Setup, normal: Normal | None
) -> tuple[HouseholdFlows, CompanyFlows, IntArray]:
    """Everyone's income this quarter, and weeks of unemployment benefit left, [P].

    People are paid for the jobs they had at the start of the quarter. Corporate tax and
    dividends come from last quarter's profits, and policy payments from that tax and last
    quarter's AI tax, so revenue is known before it is paid out.
    """
    snapshot, params, channels = setup.snapshot, setup.params, setup.channels
    data, rules, policy = snapshot.households, snapshot.rules, setup.scenario.policy
    persons, weight, economy = state.persons, setup.base.person_weight, state.economy

    # Companies.
    bill = wage_bill(persons, weight, economy.output.size)
    raise_rate = np.divide(plan.raises, bill, out=np.zeros_like(bill), where=bill > 0)
    pay = households.wage_income(persons, raise_rate, params["work.gig_pay_ratio"])
    gig_pay = float((weight * pay)[persons.status == Status.GIG_PART_TIME].sum())
    by_size = economy.output / float(economy.output.sum())
    share, local = snapshot.economy.corporate_share, snapshot.economy.state_corporate_tax
    tax = government.corporate_tax(economy.profits, share, setup.corporate_rate, local)
    normal_tax = government.corporate_tax(economy.profits, share, setup.base_corporate_rate, local)
    after_tax = economy.profits - tax
    paid, retained = firms.payouts(after_tax, snapshot.economy.payout)
    if not channels.dividends and normal is not None:
        paid, retained = normal.dividends, after_tax - normal.dividends
    revenue = float((tax - normal_tax).sum() + economy.ai_tax.sum())
    split = government.split_revenue(revenue, policy.revenue_use, persons, weight)
    wages_paid = bill * (1 + raise_rate) + gig_pay * by_size
    subsidy = split.to_firms * wages_paid / float(wages_paid.sum())
    companies = CompanyFlows(
        wages=wages_paid,
        corporate_tax=tax,
        dividends=paid,
        retained=retained,
        subsidy=subsidy,
    )

    # Households.
    def by_home(values: FloatArray) -> FloatArray:
        return households.add_up(values, data)

    in_industry = persons.industry >= 0
    cash_share = np.where(in_industry, snapshot.labour.cash_share[persons.industry], 1.0)
    cash_pay = pay * np.where(persons.status == Status.GIG_PART_TIME, 1.0, cash_share)
    scale = policy.unemployment_benefits.formula_scale
    benefit, weeks_left = government.ui_benefits(persons, persons.wage * cash_share, rules, scale)
    dividends = households.dividend_income(
        float(paid.sum()), params["dividends.foreign_share"], data.hh_equity_share, data.hh_weight
    )
    payment = government.policy_payments(split, persons, weight)
    received = by_home(pay)
    plans = data.hh_plan_own * by_home(cash_pay) + data.hh_plan_employer * received
    incomes = government.split_incomes(cash_pay, benefit, dividends, setup.units, data, rules)
    home_state = persons.state[_main_earner(setup)]
    taxes = government.household_taxes(incomes, setup.units, data, home_state, rules)

    unemployment = by_home(benefit)
    taxed = received + unemployment + dividends + data.hh_private_income
    average = np.clip(
        np.divide(taxes.total, taxed, out=np.zeros_like(taxed), where=taxed > 0), 0, 1
    )
    working = persons.status == Status.EMPLOYED
    raised = persons.wage * np.where(working & in_industry, raise_rate[persons.industry], 0.0)
    moved = households.lasting_pay_change(
        persons, data, params["work.gig_pay_ratio"], params["work.similar_pay"]
    )
    in_hand = 1 - np.divide(plans, received, out=np.zeros_like(plans), where=received > 0)
    before_tax = by_home(raised + moved) * in_hand + dividends - setup.base_dividends
    flows = HouseholdFlows(
        pay=pay,
        wages=received,
        unemployment=unemployment,
        other_benefits=data.hh_public_income + by_home(persons.pension),
        payments=by_home(payment),
        dividends=dividends,
        private=data.hh_private_income,
        own_rent=data.hh_own_rent,
        other_means=np.zeros_like(received),  # depends on the rest
        debt_payments=data.hh_min_debt_payment,
        plan_savings=plans,
        federal_tax=taxes.federal,
        state_tax=taxes.state,
        payroll_tax=taxes.payroll,
        lasting_change=by_home(payment) + before_tax * (1 - average),
    )
    earned = flows.disposable - flows.payments - flows.dividends
    means = households.other_means(data.hh_other_means, earned - setup.usual_earned)
    return replace(flows, other_means=means), companies, weeks_left


def _main_earner(setup: Setup) -> IntArray:
    """The record of each household's main earner, [H]."""
    main = np.flatnonzero(setup.rank == 0)
    owner = setup.snapshot.households.p_household[main]
    records = np.empty_like(main)
    records[owner] = main
    return records


def post_incomes(
    ledger: Ledger, flows: HouseholdFlows, companies: CompanyFlows, weights: FloatArray
) -> Ledger:
    """Post every income and tax, with both sides broken down where known."""
    people, owners = Sector.HOUSEHOLDS, Sector.FIRMS
    state, abroad = Sector.GOVERNMENT, Sector.REST_OF_WORLD

    def total(values: FloatArray) -> FloatArray:
        weighted: FloatArray = weights * values
        return weighted

    paid_home = total(flows.dividends)
    foreign = max(float(companies.dividends.sum() - paid_home.sum()), 0.0)
    income_tax = flows.federal_tax + flows.state_tax
    for kind, payer, payee, sides in (
        ("wages", owners, people, {"paid": companies.wages, "received": total(flows.wages)}),
        ("dividends", owners, people, {"received": paid_home}),
        ("dividends", owners, abroad, {"paid": np.array([foreign])}),
        ("private_income", owners, people, {"received": total(flows.private + flows.own_rent)}),
        ("other_means", owners, people, {"received": total(np.maximum(flows.other_means, 0))}),
        ("other_means", people, owners, {"paid": total(np.maximum(-flows.other_means, 0))}),
        ("debt_payments", people, owners, {"paid": total(flows.debt_payments)}),
        ("plan_savings", people, owners, {"paid": total(flows.plan_savings)}),
        ("benefits", state, people, {"received": total(flows.unemployment + flows.other_benefits)}),
        ("policy_payments", state, people, {"received": total(flows.payments)}),
        ("tax_refunds", state, people, {"received": total(np.maximum(-income_tax, 0))}),
        ("tax_income", people, state, {"paid": total(np.maximum(income_tax, 0))}),
        ("tax_payroll", people, state, {"paid": total(flows.payroll_tax)}),
        ("tax_corporate", owners, state, {"paid": companies.corporate_tax}),
        ("wage_subsidy", state, owners, {"received": companies.subsidy}),
    ):
        amount = float(next(iter(sides.values())).sum())
        ledger = accounts.post(ledger, kind, payer, payee, amount, sides)
    return ledger


# --- spending ---


def spend(
    state: State,
    flows: HouseholdFlows,
    setup: Setup,
    consumer_prices: FloatArray,
    normal: Normal | None,
) -> tuple[HouseholdState, households.Financing, households.HouseholdPlan, FloatArray]:
    """What each household spends, how it pays for it, its plan, and `Normal.spending_factor`."""
    data, policies = setup.snapshot.households, setup.snapshot.policies
    params, group = setup.params, setup.snapshot.bridge.category_group
    before, persons = state.households, state.persons

    weights = data.hh_weight @ (setup.normal.committed + setup.normal.flexible)
    index = float(consumer_prices @ weights)
    price_change = index / float(state.economy.consumer_prices @ weights) - 1
    situations = households.detect_situations(
        before.situations,
        persons,
        setup.rank,
        data,
        flows.payments,
        price_change,
        params["prices.fall_noticed"],
        params["work.gig_pay_ratio"],
        params["work.similar_pay"],
    )
    fixed = households.committed_total(setup.normal.committed, group) - data.hh_own_rent
    cushion = households.cushion_months(before.savings, fixed, data.hh_min_debt_payment)
    plan = households.combine_policies(situations, setup.types.lookup(cushion), policies)
    committed, flexible = households.planned_spending(
        setup.normal, group, plan, flows.lasting_change, consumer_prices
    )
    limit = data.hh_credit_available
    affordable = households.within_means(
        flexible, group, flows.disposable, committed, before, limit
    )
    free = affordable.sum(axis=1) >= flexible.sum(axis=1)
    if normal is None:
        target = data.hh_weight @ initial_spending(setup.snapshot)
        factor = households.steady_factor(
            target, committed, affordable, free, group, data.hh_weight
        )
    else:
        factor = normal.spending_factor
    flexible = affordable * np.where(free[:, None], factor, 1.0)
    if not setup.channels.spending and normal is not None and normal.spending is not None:
        # Spending is held at its normal level, so savings and credit take up any difference.
        committed, flexible = normal.spending, np.zeros_like(flexible)
        limit = np.full_like(limit, np.inf)
    now, financing = households.budget(
        before, flows.disposable, committed, flexible, limit, situations
    )
    return now, financing, plan, factor


def post_financing(ledger: Ledger, financing: households.Financing, weights: FloatArray) -> Ledger:
    """Post new credit, arrears and repayments."""
    people, lenders = Sector.HOUSEHOLDS, Sector.FIRMS
    for kind, payer, payee, side, amounts in (
        ("credit_draw", lenders, people, "received", financing.credit_drawn),
        ("arrears", lenders, people, "received", financing.arrears_added),
        ("debt_repayment", people, lenders, "paid", financing.credit_repaid),
        ("arrears_repayment", people, lenders, "paid", financing.arrears_repaid),
    ):
        owed = weights * amounts
        ledger = accounts.post(ledger, kind, payer, payee, float(owed.sum()), {side: owed})
    return ledger


# --- output ---


@dataclass(frozen=True, eq=False)
class Market(ArrayBundle):
    """What is bought and made this quarter."""

    consumption: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    home_demand: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    output: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    profits: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    ai_spend: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)
    ai_tax: FloatArray = array("I", unit=Unit.DOLLARS_PER_QUARTER)


def make_and_sell(
    ledger: Ledger,
    spending: FloatArray,
    plan: CompanyPlan,
    companies: CompanyFlows,
    setup: Setup,
    prices: FloatArray,
    consumer_prices: FloatArray,
    imported: FloatArray,
    ai_price: float,
) -> tuple[Ledger, Market]:
    """Output that meets demand, every sale, and the profit left. spending: national, [K]."""
    base, bridge = setup.base, setup.snapshot.bridge.pce_to_industry
    demand = io.RealDemand(
        consumption=io.household_demand(spending, consumer_prices, bridge),
        government=base.demand.government,
        investment=base.demand.investment * setup.investment_factor
        + float(plan.investment.sum()) * setup.investment_mix,
        exports=base.demand.exports,
    )
    home_demand = io.domestic_final_demand(demand, imported)
    inputs = io.with_ai_inputs(
        base.inputs, plan.ai_per_output / ai_price, base.ai_supplier_mix, imported
    )
    output = io.solve_output(io.leontief_inverse(inputs.domestic), home_demand)
    sales = io.nominal_sales(output, inputs, demand, imported, prices, base.import_price)
    ledger = io.post_sales(ledger, sales)

    ai_spend, ai_tax = plan.ai_per_output * output, plan.ai_tax_per_output * output
    revenue = prices * output
    production_tax = revenue * setup.production_tax_rate
    owners, state = Sector.FIRMS, Sector.GOVERNMENT
    for kind, payer, payee, side, amounts in (
        ("tax_ai", owners, state, "paid", ai_tax),
        ("tax_production", owners, state, "paid", np.maximum(production_tax, 0)),
        ("production_subsidy", state, owners, "received", np.maximum(-production_tax, 0)),
    ):
        ledger = accounts.post(ledger, kind, payer, payee, float(amounts.sum()), {side: amounts})
    bought = sales.intermediate.sum(axis=0) + sales.intermediate_imported.sum(axis=0)
    left = firms.profits(
        revenue, bought - ai_spend, companies.wages, ai_spend + ai_tax, production_tax
    )
    return ledger, Market(
        consumption=demand.consumption,
        home_demand=home_demand,
        output=output,
        profits=left + companies.subsidy,
        ai_spend=ai_spend,
        ai_tax=ai_tax,
    )


# --- jobs ---


@dataclass(frozen=True, eq=False)
class JobMarket:
    """Everyone after this quarter's layoffs, quits, hires and choices."""

    persons: PersonState
    labour: LabourState
    layoffs: FloatArray  # everyone laid off, [I]
    openings: FloatArray  # [I, O]
    matching: float  # see `Normal`
    usual_drop: float  # see `Normal`
    entry: float  # see `Normal`


def run_job_market(
    state: State,
    quarter: int,
    weeks_left: IntArray,
    plan: CompanyPlan,
    companies: CompanyFlows,
    household_plan: households.HouseholdPlan,
    output: FloatArray,
    staff: FloatArray,
    setup: Setup,
    normal: Normal | None,
    streams: Streams,
) -> JobMarket:
    """Layoffs and quits, then openings, hires, household choices and local pay."""
    snapshot, params = setup.snapshot, setup.params
    weight, labour, ai = setup.base.person_weight, snapshot.labour, setup.ai
    n = weight.size
    persons = _finish_retraining(replace(state.persons, ui_weeks_left=weeks_left))

    # Who leaves. Layoffs for AI come first, so more of them never spares anyone.
    draws = streams.firms.random((LAYOFF_DRAWS, n))
    per_output, redeploying = (
        io.labour_coefficients(
            setup.positions_per_output, ai.saving, ai.rise(quarter), share, ai.passes
        )
        for share in (setup.companies.share_cut, np.ones_like(output))
    )
    from_ai = firms.select_layoffs(plan.layoffs, persons, weight, draws)
    created = matching.new_work_openings(
        float(weight[from_ai].sum()),
        setup.scenario.new_work_per_job_automated,
        labour.emp.sum(axis=0),
        ai.saving,
    )
    new_jobs = state.labour.new_jobs + created
    cheaper = companies.subsidy.sum() / companies.wages.sum()
    wanted = io.staff_needed(per_output, redeploying, output, setup.base.output)
    wanted = wanted * (1 + params["jobs.subsidy_response"] * cheaper)
    wanted = wanted + setup.new_job_mix * new_jobs
    extra = io.demand_layoffs(staff - plan.layoffs - plan.freezes, wanted, state.labour.wanted)
    laid_off = firms.select_layoffs(plan.layoffs + extra, persons, weight, draws)
    drawn = streams.matching.random((MATCHING_DRAWS + 1, n))
    luck, claim_luck = drawn[:MATCHING_DRAWS], drawn[MATCHING_DRAWS]
    quits = matching.normal_churn(persons, weight, labour.leave_rate, luck[:CHURN_DRAWS])
    persons = _leave(persons, laid_off, quits & ~laid_off, setup, claim_luck)

    # Openings, and who gets them.
    _, openings = io.demand_gap(wanted, employment(persons, weight, staff.shape))
    persons, vacancies, seekers, waiting, efficiency, usual_drop = _hire(
        persons,
        openings,
        state.labour.wage,
        household_plan.row,
        setup,
        luck[CHURN_DRAWS:],
        None if normal is None else (normal.matching, normal.usual_drop),
    )
    reference = (vacancies, seekers) if normal is None else (normal.vacancies, normal.seekers)
    scarce = _scarce_nearby(vacancies, seekers, *reference, setup)
    can_retrain = waiting & (persons.occupation >= 0)
    can_retrain &= scarce[persons.state, np.maximum(persons.occupation, 0)]
    persons = replace(persons, can_retrain=can_retrain)
    persons, entry = _choose(
        persons,
        quarter,
        waiting,
        household_plan,
        vacancies,
        state.labour.wage,
        setup,
        streams.households.random((CHOICE_DRAWS, n)),
        None if normal is None else normal.entry,
    )

    # Local pay, and everyone's pay with it.
    tightness = wages.relative_tightness(vacancies, seekers, *reference)
    floor = snapshot.rules.min_wage[:, None] * labour.hours
    wage = wages.update_wages(state.labour.wage, tightness, params["wages.response"], floor)
    growth = (wage / state.labour.wage)[persons.state, np.maximum(persons.occupation, 0)]
    growth = np.where(persons.occupation >= 0, growth, 1.0)
    persons = replace(persons, wage=persons.wage * growth, pay_before=persons.pay_before * growth)
    by_industry = np.bincount(
        state.persons.industry[laid_off], weights=weight[laid_off], minlength=output.size
    )
    return JobMarket(
        persons,
        LabourState(vacancies, seekers, wage, new_jobs, wanted),
        by_industry,
        openings,
        efficiency,
        usual_drop,
        entry,
    )


def _finish_retraining(persons: PersonState) -> PersonState:
    """Count down retraining. Those who finish look for work in more occupations."""
    training = persons.status == Status.RETRAINING
    left = np.where(training, persons.retraining_left - 1, 0)
    done = training & (left <= 0)
    return replace(
        persons,
        status=np.where(done, Status.UNEMPLOYED, persons.status),
        retraining_left=np.maximum(left, 0),
        retrained=persons.retrained | done,
        quarters_out=persons.quarters_out + training,
    )


def _leave(
    persons: PersonState,
    laid_off: BoolArray,
    quits: BoolArray,
    setup: Setup,
    draws: FloatArray,
) -> PersonState:
    """Put people who lost or left their jobs among the job-seekers.

    Those who lost a job can claim benefits, and the usual share of them do: everyone laid off,
    and among people who leave work in a normal quarter, the share who lost their job. draws:
    [P], the same in every scenario.
    """
    labour, industry = setup.snapshot.labour, np.maximum(persons.industry, 0)
    scale = setup.scenario.policy.unemployment_benefits.max_weeks_scale
    weeks = government.benefit_weeks(persons.state, setup.snapshot.rules, scale)
    take_up = labour.ui_take_up[industry]
    claims = laid_off & (draws < take_up)
    claims |= quits & (draws < take_up * labour.job_loss_share[industry])
    left = laid_off | quits
    return replace(
        persons,
        status=np.where(left, Status.UNEMPLOYED, persons.status),
        quarters_out=np.where(left, 0, persons.quarters_out),
        ui_weeks_left=np.where(claims, weeks, np.where(left, 0, persons.ui_weeks_left)),
        laid_off=persons.laid_off | laid_off,
        pay_before=np.where(left, persons.wage, persons.pay_before),
        longer_hours=persons.longer_hours & ~left,
    )


def _hire(
    persons: PersonState,
    openings: FloatArray,
    wage: FloatArray,
    rows: IntArray,
    setup: Setup,
    luck: FloatArray,
    usual: tuple[float, float] | None,
) -> tuple[PersonState, FloatArray, FloatArray, BoolArray, float, float]:
    """Match job-seekers with openings, [I, O].

    rows: policy row by household. luck: random numbers for where each person looks, who gets an
    offer (two) and which industry they join, [4, P]. usual: the efficiency of matching and the
    usual fall in pay in the run without changes, or None to work them out: the efficiency that
    brings employment back to its base-year level, and the average fall among job-seekers, so
    that changing jobs doesn't move average pay. Returns people, openings and seekers by state
    and occupation, who is still waiting, [P], and those two numbers.
    """
    snapshot, jobs, params = setup.snapshot, setup.jobs, setup.params
    weight, data = setup.base.person_weight, snapshot.households
    gig = persons.status == Status.GIG_PART_TIME
    looking = ((persons.status == Status.UNEMPLOYED) | gig) & (persons.occupation >= 0)
    group = np.where(persons.retrained, Searcher.RETRAINED, Searcher.USUAL)
    if not setup.channels.job_switching:
        group = np.where(persons.laid_off, Searcher.OWN_OCCUPATION, group)

    vacancies = matching.openings_by_cell(openings, snapshot.labour.emp_state)
    look = matching.search_shares(jobs.network, vacancies)
    cells = seekers_by_cell(persons, weight * looking, group, vacancies.shape)
    seekers = matching.effective_seekers(jobs.network, look, cells)
    policies = snapshot.policies
    reservation = search_plan(
        policies.reservation, rows, setup.rank, data.p_household, persons.quarters_out
    )
    gig_ratio = params["work.gig_pay_ratio"]
    current = np.where(gig, persons.wage * gig_ratio, 0.0)
    drop = snapshot.transitions.rehire_pay_drop
    who = np.flatnonzero(looking)
    alpha = params["matching.elasticity"]
    if usual is not None:
        efficiency, usual_drop = usual
    else:
        late = np.minimum(persons.quarters_out[who], drop.size - 1)
        total = float(weight[who].sum())
        usual_drop = float(weight[who] @ (1 - drop[late])) / total if total > 0 else 1.0
        accepting = matching.acceptance_rates(
            persons,
            who,
            weight,
            group,
            jobs.network,
            look,
            wage,
            reservation,
            current,
            drop,
            usual_drop,
        )
        at_work = float(weight[persons.status == Status.EMPLOYED].sum())
        missing = setup.base_employment - at_work
        efficiency = matching.steady_matching(seekers, vacancies, accepting, missing, alpha)
    made = matching.hires(seekers, vacancies, efficiency, alpha)

    target = np.full(weight.size, NO_INDEX)
    where, offers, order, joins = luck
    target[who] = matching.choose_target(
        jobs.network, look, persons.state[who], group[who], persons.occupation[who], where[who]
    )
    market = np.where(target >= 0, persons.state * vacancies.shape[1] + target, NO_INDEX)
    applied = np.bincount(market[market >= 0], weights=weight[market >= 0], minlength=seekers.size)
    chance = np.divide(made, seekers, out=np.zeros_like(made), where=seekers > 0).ravel()
    offered = firms.choose_people(market, applied * chance, weight, offers, order)

    offer = matching.offered_pay(persons, target, wage, persons.quarters_out, drop, usual_drop)
    hired = offered & matching.accept(offer, persons.wage, reservation, current)
    industry = persons.industry.copy()
    industry[hired] = matching.pick_industry(
        openings, jobs.state_shares, persons.state[hired], target[hired], joins[hired]
    )
    still = looking & ~hired
    into_gig = still & matching.takes_gig(reservation, gig_ratio) & (persons.wage > 0)
    status = np.where(
        hired, Status.EMPLOYED, np.where(into_gig, Status.GIG_PART_TIME, persons.status)
    )
    usual_hours = snapshot.labour.hours[np.maximum(target, 0)]
    poor = offered & ~hired & (offer < params["work.similar_pay"] * persons.wage)
    persons = replace(
        persons,
        status=status,
        industry=industry,
        occupation=np.where(hired, target, persons.occupation),
        wage=np.where(hired, offer, persons.wage),
        hours=np.where(hired & (persons.hours <= 0), usual_hours, persons.hours),
        quarters_out=np.where(hired, 0, persons.quarters_out + still),
        ui_weeks_left=np.where(hired, 0, persons.ui_weeks_left),
        reservation=np.where(looking, reservation, 1.0),
        low_offer=poor,
    )
    return persons, vacancies, seekers, persons.status == Status.UNEMPLOYED, efficiency, usual_drop


def _scarce_nearby(
    vacancies: FloatArray,
    seekers: FloatArray,
    normal_vacancies: FloatArray,
    normal_seekers: FloatArray,
    setup: Setup,
) -> BoolArray:
    """Where the jobs people usually move to are much scarcer than normal, [S, O]."""
    network, size = setup.jobs.network, vacancies.shape[1]
    weight = network.weight[Searcher.USUAL]

    def nearby(values: FloatArray) -> FloatArray:
        found = np.zeros_like(values)
        np.add.at(found.T, network.origin, (weight * values[:, network.target]).T)
        return found.reshape(-1, size)

    compared = wages.relative_tightness(
        nearby(vacancies), nearby(seekers), nearby(normal_vacancies), nearby(normal_seekers)
    )
    scarce: BoolArray = compared < setup.params["retraining.scarcity"]
    return scarce


def _choose(
    persons: PersonState,
    quarter: int,
    waiting: BoolArray,
    plan: households.HouseholdPlan,
    vacancies: FloatArray,
    wage: FloatArray,
    setup: Setup,
    luck: FloatArray,
    entry: float | None,
) -> tuple[PersonState, float]:
    """Retraining, moving, retiring, stopping the search, and what partners do.

    luck: [5, P]. entry: chance that someone outside the workforce starts looking, or None to
    work out the one that brings the workforce back to its base-year size. Also returned.
    """
    snapshot, params, rank = setup.snapshot, setup.params, setup.rank
    data, policies, hours = snapshot.households, snapshot.policies, snapshot.labour.hours
    home, occupation = data.p_household, np.maximum(persons.occupation, 0)
    persons = _normal_hours(persons, plan, setup)
    row = plan.row[home]
    own = np.where(rank == 0, Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF)
    shared = plan.situation[home]

    def chance(field: FloatArray, situation: IntArray) -> FloatArray:
        found: FloatArray = field[row, np.maximum(situation, 0), Level.CENTRAL]
        return np.where(situation >= 0, found, 0.0)

    chances = matching.Chances(
        retrain=chance(policies.retrain, own),
        move=chance(policies.move, own),
        stop_search=search_plan(
            policies.stop_search, plan.row, rank, home, np.maximum(persons.quarters_out - 1, 0)
        ),
        early_claim=chance(policies.early_claim, own),
        partner_more_hours=chance(policies.partner_more_hours, shared),
        partner_start_search=chance(policies.partner_start_search, shared),
    )
    out = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.RETRAINING)
    earning = (persons.status == Status.EMPLOYED) | (persons.status == Status.GIG_PART_TIME)
    anyone_earning = households.add_up(earning.astype(np.float64), data) > 0

    def decide(normal_entry: float) -> matching.Choices:
        return matching.household_choices(
            persons,
            waiting,
            (shared >= 0) & ~out,
            chances,
            data.p_age + quarter // QUARTERS_PER_YEAR,
            int(snapshot.rules.pension_age),
            ~anyone_earning[home],
            hours[occupation],
            normal_entry,
            luck[:-1],
        )

    if entry is None:
        entry = matching.entry_chance(
            persons, decide(0.0), setup.base.person_weight, snapshot.households.p_status
        )
    choices = decide(entry)
    movers = np.flatnonzero(choices.moves)
    goes_to = np.full(data.hh_weight.size, NO_INDEX)
    goes_to[home[movers]] = matching.choose_state(
        persons.state[movers],
        persons.occupation[movers],
        vacancies,
        wage,
        setup.price_level,
        luck[-1, movers],
    )
    destination = np.where(goes_to[home] >= 0, goes_to[home], persons.state)
    cash_share = snapshot.labour.cash_share[np.maximum(persons.industry, 0)]
    pension = rules_eval.pension(
        persons.pay_before * cash_share / MONTHS_PER_QUARTER, snapshot.rules
    )
    local = wage[destination, occupation] / wage[persons.state, occupation]
    persons = matching.apply_choices(
        persons,
        choices,
        destination,
        pension * MONTHS_PER_QUARTER,
        round(params["retraining.quarters"]),
        hours[occupation],
    )
    persons = replace(persons, wage=persons.wage * local, pay_before=persons.pay_before * local)
    return persons, entry


def _normal_hours(
    persons: PersonState, plan: households.HouseholdPlan, setup: Setup
) -> PersonState:
    """People who worked longer while someone was out of work go back to their usual hours: those
    of the base year, or for people without a job then, what is usual in their occupation."""
    data = setup.snapshot.households
    in_job = setup.snapshot.labour.hours[np.maximum(persons.occupation, 0)]
    usual = np.where(data.p_hours > 0, data.p_hours, in_job)
    over = persons.longer_hours & (plan.situation[data.p_household] < 0)
    hours = np.where(over, usual, persons.hours)
    ratio = np.where(over, hours / np.where(over, persons.hours, 1.0), 1.0)
    return replace(
        persons,
        hours=hours,
        wage=persons.wage * ratio,
        pay_before=persons.pay_before * ratio,
        longer_hours=persons.longer_hours & ~over,
    )


# --- the whole quarter ---


@dataclass(frozen=True, eq=False)
class Outputs:
    """What a quarter reports beyond the new state."""

    plan: CompanyPlan
    households: HouseholdFlows
    companies: CompanyFlows
    market: Market
    jobs: JobMarket
    target_change: FloatArray
    imported: FloatArray
    ai_price: float
    spending_factor: FloatArray
    household_plan: HouseholdPlan


def step(
    state: State, quarter: int, setup: Setup, normal: Normal | None, streams: Streams
) -> tuple[State, Outputs]:
    """One quarter. normal: the same quarter of the baseline, or None if this is the baseline."""
    snapshot, base, params = setup.snapshot, setup.base, setup.params
    weights, bridge = snapshot.households.hh_weight, snapshot.bridge.pce_to_industry
    staff = employment(state.persons, base.person_weight, snapshot.labour.emp.shape)

    plan = plan_companies(state, quarter, setup, staff)

    target_change = io.price_change(base.inputs.domestic, plan.unit_cost_change)
    prices = io.adjust_prices(
        state.economy.prices, 1 + target_change, params["prices.adjustment_speed"]
    )
    imported = io.import_shares(
        base.import_share, prices, base.import_price, params["imports.price_response"]
    )
    consumer_prices = io.consumer_prices(prices, bridge, imported, base.import_price)
    ai_price = io.ai_price(base.ai_supplier_mix, imported, prices, base.import_price)

    flows, companies, weeks_left = pay_incomes(state, plan, setup, normal)
    ledger = post_incomes(Ledger(quarter), flows, companies, weights)

    now, financing, household_plan, factor = spend(state, flows, setup, consumer_prices, normal)
    ledger = post_financing(ledger, financing, weights)

    ledger, market = make_and_sell(
        ledger,
        weights @ now.spending,
        plan,
        companies,
        setup,
        prices,
        consumer_prices,
        imported,
        ai_price,
    )

    jobs = run_job_market(
        state,
        quarter,
        weeks_left,
        plan,
        companies,
        household_plan,
        market.output,
        staff,
        setup,
        normal,
        streams,
    )

    stocks = accounts.roll_stocks(state.accounts.stocks, ledger)
    economy = EconomyState(
        prices=prices,
        consumer_prices=consumer_prices,
        output=market.output,
        ai_spend=market.ai_spend,
        ai_tax=market.ai_tax,
        profits=market.profits,
        retained=companies.retained,
    )
    new_state = State(
        quarter=quarter,
        economy=economy,
        labour=jobs.labour,
        households=now,
        persons=jobs.persons,
        government=government_state(ledger, stocks.government_debt),
        accounts=AccountsState(stocks, ledger),
    )
    return new_state, Outputs(
        plan,
        flows,
        companies,
        market,
        jobs,
        target_change,
        imported,
        ai_price,
        factor,
        household_plan,
    )
