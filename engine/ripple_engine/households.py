"""Household incomes, the situations households are in, and what they spend, save and owe.

Dimension letters: H households, P adults, K spending categories, B household types. Money is
dollars a quarter unless noted.
"""

from dataclasses import dataclass

import numpy as np

from ripple_engine.conventions import (
    AGE_BANDS,
    CUSHION_BANDS,
    FLEXIBLE_GROUPS,
    INCOME_FIFTHS,
    MONTHS_PER_QUARTER,
    NO_INDEX,
    PLAN_QUARTERS,
    WEEKS_PER_QUARTER,
    AreaType,
    CategoryGroup,
    ChildAge,
    FloatArray,
    HouseholdKind,
    Level,
    Situation,
    Status,
    Tenure,
    TypeKey,
    Unit,
)
from ripple_engine.types import (
    ArrayBundle,
    BoolArray,
    ContractError,
    HouseholdArrays,
    HouseholdState,
    IntArray,
    Kind,
    PersonState,
    PolicyArrays,
    array,
)

# --- incomes ---


def add_up(values: FloatArray, data: HouseholdArrays) -> FloatArray:
    """Sum of adults' amounts by household, [H]."""
    return np.bincount(data.p_household, weights=values, minlength=data.hh_weight.size)


def wage_income(persons: PersonState, raise_rate: FloatArray, gig_pay_ratio: float) -> FloatArray:
    """Pay of people in work x (1 + their industry's raise), [P].

    raise_rate: raises paid out of AI savings, as a share of the industry's wages, [I]. Gig
    work pays a share of the person's last pay and gets no raise.
    """
    working = persons.status == Status.EMPLOYED
    raised = 1 + raise_rate[np.where(persons.industry >= 0, persons.industry, 0)]
    rate = np.where(working, raised, 0.0)
    gig = persons.status == Status.GIG_PART_TIME
    return persons.wage * np.where(gig, gig_pay_ratio, rate)


def lasting_pay_change(
    persons: PersonState, data: HouseholdArrays, gig_pay_ratio: float, similar_pay: float
) -> FloatArray:
    """Pay now, minus the pay that normal spending is based on, [P].

    Normal spending assumes the base-year job, or the last one for people who were looking.
    Counts changes of job, local pay rises and leaving or joining the workforce. Left out, and
    0 here: people looking for work or retraining, and anyone who took a lower-paid job after a
    layoff, because their household's policy for those situations already says what they cut.
    """
    looked = (data.p_status == Status.EMPLOYED) | (data.p_status == Status.UNEMPLOYED)
    normal = np.where(looked, data.p_wage, 0.0)
    gig = persons.status == Status.GIG_PART_TIME
    working = gig | (persons.status == Status.EMPLOYED)
    pay = np.where(working, persons.wage * np.where(gig, gig_pay_ratio, 1.0), 0.0)
    searching = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.RETRAINING)
    cut = working & persons.laid_off & (pay < similar_pay * persons.pay_before)
    return np.where(searching | cut, 0.0, pay + persons.pension - normal)


def dividend_income(
    dividends_total: float, foreign_share: float, equity_share: FloatArray, weights: FloatArray
) -> FloatArray:
    """total x (1 - foreign share) x this household's part of all shares held at home, [H].

    equity_share: in any proportional unit. Invariant: sum(weight x result) is the home total.
    """
    owned = equity_share / float((weights * equity_share).sum())
    return dividends_total * (1 - foreign_share) * owned


def other_means(base: FloatArray, change: FloatArray) -> FloatArray:
    """Money from sources surveys miss, or if negative what a home pays towards it, [H].

    Earning less first stops what a home pays, and earning more first replaces what it gets.
    base: amounts in the base year. change: in income after tax since then, without payouts to
    owners and policy payments.
    """
    gets = np.maximum(np.maximum(base, 0) - np.maximum(change, 0), 0)
    pays = np.maximum(np.maximum(-base, 0) - np.maximum(-change, 0), 0)
    result: FloatArray = gets - pays
    return result


def earner_rank(data: HouseholdArrays) -> IntArray:
    """0 for each household's best-paid adult, 1 for the second, and so on, [P]."""
    order = np.lexsort((-data.p_wage, data.p_household))
    owner = data.p_household[order]
    first = np.flatnonzero(np.diff(owner, prepend=-1))
    rank = np.empty(owner.size, dtype=np.int64)
    sizes = np.diff(first, append=owner.size)
    rank[order] = np.arange(owner.size) - np.repeat(first, sizes)
    return rank


# --- household types ---

_N_CHILD = len(ChildAge) + 1
_N_AGES, _N_CUSHIONS = len(AGE_BANDS) + 1, len(CUSHION_BANDS) + 1


@dataclass(frozen=True, eq=False)
class TypeTable:
    """Finds the policy row for any household. `fixed` holds the keys that never change."""

    rows: IntArray  # one entry for every combination of keys
    fixed: IntArray  # [H, keys]; the cushion column is filled in each quarter

    def lookup(self, cushion_months: FloatArray) -> IntArray:
        """Policy row by household, given months of fixed costs that savings cover, [H]."""
        keys = self.fixed.copy()
        keys[:, TypeKey.CUSHION] = np.searchsorted(CUSHION_BANDS, cushion_months, side="right")
        found: IntArray = self.rows[tuple(keys.T)]
        if (found < 0).any():
            raise ContractError(f"no policy for household type {keys[found < 0][0].tolist()}")
        return found


def type_table(
    policies: PolicyArrays, data: HouseholdArrays, rank: IntArray, groups: IntArray
) -> TypeTable:
    """Match each household to the most specific policy row that fits it.

    rank: from `earner_rank`. groups: occupation group by occupation, [O].
    """
    rows = match_rows(policies.type_keys, int(groups.max()) + 1)
    return TypeTable(rows, fixed_keys(data, rank, groups))


def match_rows(keys: IntArray, n_groups: int) -> IntArray:
    """The most specific row of `keys` for every combination of keys, or -1."""
    sizes = (
        len(HouseholdKind),
        _N_CHILD,
        _N_AGES,
        INCOME_FIFTHS,
        _N_CUSHIONS,
        len(Tenure),
        len(AreaType),
        n_groups,
    )
    rows = np.full(sizes, NO_INDEX)
    general_first = np.argsort(-(keys < 0).sum(axis=1), kind="stable")
    for row in general_first:
        place = tuple(slice(None) if key < 0 else int(key) for key in keys[row])
        rows[place] = row
    return rows


def fixed_keys(data: HouseholdArrays, rank: IntArray, groups: IntArray) -> IntArray:
    """Each household's type, with 0 for its cushion, which changes over time, [H, keys]."""
    main = np.flatnonzero(rank == 0)
    main = main[np.argsort(data.p_household[main])]
    occupation = data.p_occupation[main]
    fixed = np.zeros((data.hh_weight.size, len(TypeKey)), dtype=np.int64)
    fixed[:, TypeKey.KIND] = data.hh_kind
    fixed[:, TypeKey.YOUNGEST_CHILD] = youngest_child(data.hh_children)
    fixed[:, TypeKey.AGE] = np.searchsorted(AGE_BANDS, data.p_age[main], side="right")
    fixed[:, TypeKey.INCOME_FIFTH] = data.hh_income_fifth - 1
    fixed[:, TypeKey.TENURE] = data.hh_tenure
    fixed[:, TypeKey.AREA] = data.hh_area
    # Someone who has never worked counts with the first group.
    fixed[:, TypeKey.OCCUPATION_GROUP] = np.where(occupation >= 0, groups[occupation], 0)
    return fixed


def youngest_child(children: IntArray) -> IntArray:
    """0 with no children, otherwise 1 + the youngest child's age band, [H]."""
    has = children > 0
    return np.where(has.any(axis=1), 1 + has.argmax(axis=1), 0)


# --- situations ---


def detect_situations(
    before: IntArray,
    persons: PersonState,
    rank: IntArray,
    data: HouseholdArrays,
    regular_payment: FloatArray,
    price_change: float,
    price_fall_noticed: float,
    gig_pay_ratio: float,
    similar_pay: float,
) -> IntArray:
    """Quarters in a row that each situation has applied, counting this one, [H, situations].

    before: last quarter's counts. price_change: change in consumer prices since last quarter.
    similar_pay: share of old pay below which a new job counts as a pay cut.
    Only people who were laid off count as having taken a pay cut: others chose to change jobs.
    One-off payments and changes in household tax law aren't possible in a scenario, so those
    situations never apply.
    """
    n = data.hh_weight.size
    active = np.zeros((n, len(Situation)), dtype=np.bool_)

    def mark(situation: Situation, people: BoolArray) -> None:
        active[data.p_household[people], situation] = True

    out_of_work = (persons.status == Status.UNEMPLOYED) | (persons.status == Status.RETRAINING)
    mark(Situation.MAIN_EARNER_LAID_OFF, out_of_work & (rank == 0))
    mark(Situation.SECOND_EARNER_LAID_OFF, out_of_work & (rank == 1))
    working = persons.status == Status.EMPLOYED
    gig = persons.status == Status.GIG_PART_TIME
    pay = persons.wage * np.where(gig, gig_pay_ratio, 1.0)
    cut = (working | gig) & persons.laid_off & (pay < similar_pay * persons.pay_before)
    mark(Situation.HOURS_OR_PAY_CUT, cut)
    ending = (persons.ui_weeks_left > 0) & (persons.ui_weeks_left <= WEEKS_PER_QUARTER)
    mark(Situation.BENEFITS_ENDING, out_of_work & ending)
    active[:, Situation.PRICES_FALL] = price_change < -price_fall_noticed
    active[:, Situation.REGULAR_PAYMENT] = regular_payment > 0
    mark(Situation.LOWER_PAID_OFFER, persons.low_offer)
    mark(Situation.RETRAINING_AVAILABLE, persons.can_retrain)
    return np.where(active, before + 1, 0)


def initial_situations(persons: PersonState, rank: IntArray, data: HouseholdArrays) -> IntArray:
    """Quarters each household's earners had been out of work when the run starts, at least 1."""
    counts = np.zeros((data.hh_weight.size, len(Situation)), dtype=np.int64)
    out = persons.status == Status.UNEMPLOYED
    for place, situation in enumerate(
        (Situation.MAIN_EARNER_LAID_OFF, Situation.SECOND_EARNER_LAID_OFF)
    ):
        people = np.flatnonzero(out & (rank == place))
        counts[data.p_household[people], situation] = np.maximum(persons.quarters_out[people], 1)
    return counts


# From most to least severe. The first that applies decides work-related choices.
WORK_SITUATIONS = (
    Situation.MAIN_EARNER_LAID_OFF,
    Situation.SECOND_EARNER_LAID_OFF,
    Situation.BENEFITS_ENDING,
    Situation.HOURS_OR_PAY_CUT,
)


@dataclass(frozen=True, eq=False)
class HouseholdPlan(ArrayBundle):
    """What each household's policy says this quarter."""

    cut: FloatArray = array("H", FLEXIBLE_GROUPS, unit=Unit.FRACTION)
    spend_share: FloatArray = array("H", unit=Unit.FRACTION)  # of a lasting rise in income
    row: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)  # policy row
    situation: IntArray = array("H", unit=Unit.CODE, kind=Kind.INT)  # for work, or -1


def combine_policies(situations: IntArray, rows: IntArray, policies: PolicyArrays) -> HouseholdPlan:
    """One plan per household from all the situations it is in.

    Cuts take the largest share across situations, because nobody cuts the same spending twice
    for two reasons. Work-related choices follow the most severe situation.
    """
    cut = np.zeros((rows.size, FLEXIBLE_GROUPS))
    work = np.full(rows.size, NO_INDEX)
    for situation in Situation:
        quarters = situations[:, situation]
        here = np.flatnonzero(quarters)
        if here.size:
            step = np.minimum(quarters[here], PLAN_QUARTERS) - 1
            wanted = policies.cut_share[rows[here], situation, :, step, Level.CENTRAL]
            cut[here] = np.maximum(cut[here], wanted)
    for situation in reversed(WORK_SITUATIONS):
        work[situations[:, situation] > 0] = situation
    paid = np.clip(situations[:, Situation.REGULAR_PAYMENT], 1, PLAN_QUARTERS) - 1
    share = policies.spend_share[rows, Situation.REGULAR_PAYMENT, paid, Level.CENTRAL]
    return HouseholdPlan(cut, share, rows, work)


# --- budget ---


@dataclass(frozen=True, eq=False)
class SpendingPlan(ArrayBundle):
    """What a household spends when nothing has happened to it, by category."""

    committed: FloatArray = array("H", "K", unit=Unit.DOLLARS_PER_QUARTER)
    flexible: FloatArray = array("H", "K", unit=Unit.DOLLARS_PER_QUARTER)


def committed_total(spending: FloatArray, group: IntArray) -> FloatArray:
    """Fixed costs: housing and everything else that can't be cut within a year, [H].

    spending: dollars by category, [H, K]. group: `CategoryGroup` by category, [K].
    """
    total: FloatArray = spending[:, group >= FLEXIBLE_GROUPS].sum(axis=1)
    return total


def normal_spending(base: FloatArray, group: IntArray, cut: FloatArray) -> SpendingPlan:
    """Base-year spending, with cuts that households were already making undone.

    base: dollars, [H, K]. group: `CategoryGroup` by category, [K]. cut: share of each flexible
    group that households in trouble in the base year had cut, [H, groups].
    """
    flexible = group < FLEXIBLE_GROUPS
    kept = np.ones_like(base)
    kept[:, flexible] = 1 - cut[:, group[flexible]]
    if (kept <= 0).any():
        raise ContractError("a policy cuts a whole spending group, so normal spending is unknown")
    return SpendingPlan(np.where(flexible, 0.0, base), np.where(flexible, base / kept, 0.0))


def planned_spending(
    normal: SpendingPlan,
    group: IntArray,
    plan: HouseholdPlan,
    lasting_change: FloatArray,
    prices: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """(committed, flexible) spending this quarter in dollars, each [H, K].

    committed: housing stays the same in dollars; other fixed costs follow their prices.
    flexible: normal x (1 - cut), plus the plan's share of any lasting change in income, up or
    down, spread like the rest of the flexible budget. lasting_change: policy payments, raises
    and changes in dividends, [H]. prices: consumer prices by category, [K].
    Rule: flexible spending can't be negative.
    """
    committed = normal.committed * np.where(group == CategoryGroup.HOUSING, 1.0, prices)
    kept = np.ones(normal.flexible.shape)
    flexible_groups = group < FLEXIBLE_GROUPS
    kept[:, flexible_groups] = 1 - plan.cut[:, group[flexible_groups]]
    flexible = normal.flexible * kept
    total = flexible.sum(axis=1)
    wanted = np.maximum(total + plan.spend_share * lasting_change, 0)
    scale = np.divide(wanted, total, out=np.zeros_like(total), where=total > 0)
    return committed, flexible * scale[:, None]


def within_means(
    flexible: FloatArray,
    group: IntArray,
    disposable: FloatArray,
    committed: FloatArray,
    previous: HouseholdState,
    credit_limit: FloatArray,
) -> FloatArray:
    """Flexible spending that income, savings and credit can pay for after fixed costs, [H, K].

    Rule: a household that runs out of money stops everything except groceries and transport
    before it leaves bills unpaid, and until it has paid off old ones. flexible, committed:
    dollars, [H, K].
    """
    needs = (group == CategoryGroup.GROCERIES) | (group == CategoryGroup.TRANSPORT)
    credit = np.maximum(credit_limit - previous.credit_used, 0)
    bills = committed.sum(axis=1) + previous.arrears
    available = disposable + previous.savings + credit - bills
    essential = flexible[:, needs].sum(axis=1)
    rest = flexible.sum(axis=1) - essential
    share = np.divide(available - essential, rest, out=np.ones_like(rest), where=rest > 0)
    kept: FloatArray = flexible * np.where(needs, 1.0, np.clip(share, 0, 1)[:, None])
    return kept


def steady_factor(
    target: FloatArray,
    committed: FloatArray,
    flexible: FloatArray,
    free: BoolArray,
    group: IntArray,
    weights: FloatArray,
) -> FloatArray:
    """What flexible spending must be multiplied by to add up to the base year's, [K].

    Used when nothing changes, so that the model's baseline is the base year; the same factors
    then apply to every scenario. target: national dollars by category. free: households that
    haven't run out of money, the only ones to adjust, [H].
    """
    adjustable = (weights * free) @ flexible
    missing = target - weights @ (committed + flexible)
    change = np.divide(missing, adjustable, out=np.zeros_like(target), where=adjustable > 0)
    return np.where(group < FLEXIBLE_GROUPS, np.maximum(1 + change, 0), 1.0)


@dataclass(frozen=True, eq=False)
class Financing(ArrayBundle):
    """How each household covered a gap or used a surplus, in dollars."""

    credit_drawn: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    credit_repaid: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    arrears_added: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)
    arrears_repaid: FloatArray = array("H", unit=Unit.DOLLARS_PER_QUARTER)


def budget(
    previous: HouseholdState,
    disposable: FloatArray,
    committed: FloatArray,
    flexible: FloatArray,
    credit_limit: FloatArray,
    situations: IntArray,
) -> tuple[HouseholdState, Financing]:
    """Pay for the plan. gap = committed + flexible - disposable, by household.

    A gap is covered from savings, then credit up to the limit, then by falling behind on fixed
    costs; if even that isn't enough, flexible spending shrinks to fit. A surplus pays off
    arrears, then credit, then goes into savings. committed, flexible: [H, K].
    Invariant: savings change by income - spending + new debt - repayments, and never go below 0.
    """
    fixed, wanted = committed.sum(axis=1), flexible.sum(axis=1)
    gap = fixed + wanted - disposable
    short, spare = np.maximum(gap, 0), np.maximum(-gap, 0)

    from_savings = np.minimum(short, np.maximum(previous.savings, 0))
    short = short - from_savings
    drawn = np.minimum(short, np.maximum(credit_limit - previous.credit_used, 0))
    short = short - drawn
    unaffordable = np.minimum(np.maximum(short - fixed, 0), wanted)
    behind = short - unaffordable
    share_bought = np.divide(
        wanted - unaffordable, wanted, out=np.ones_like(wanted), where=wanted > 0
    )
    spending = committed + flexible * share_bought[:, None]

    arrears_repaid = np.minimum(spare, previous.arrears)
    credit_repaid = np.minimum(spare - arrears_repaid, previous.credit_used)
    saved = spare - arrears_repaid - credit_repaid
    state = HouseholdState(
        savings=previous.savings - from_savings + saved,
        credit_used=previous.credit_used + drawn - credit_repaid,
        arrears=previous.arrears + behind - arrears_repaid,
        income=disposable,
        spending=spending,
        situations=situations,
    )
    return state, Financing(drawn, credit_repaid, behind, arrears_repaid)


def cushion_months(
    savings: FloatArray, committed: FloatArray, min_debt_payment: FloatArray
) -> FloatArray:
    """Savings / monthly fixed costs, [H]. Without fixed costs, savings never run out.

    committed: cash fixed costs, without the rent owners pay themselves. committed and
    min_debt_payment: dollars a quarter, [H].
    """
    monthly = (committed + min_debt_payment) / MONTHS_PER_QUARTER
    endless = np.full_like(monthly, np.inf)
    return np.divide(savings, monthly, out=endless, where=monthly > 0)
