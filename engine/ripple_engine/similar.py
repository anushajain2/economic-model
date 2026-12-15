"""Simulated households like one that someone describes, and what happens to them."""

import numpy as np

from ripple_engine.conventions import (
    CUSHION_BANDS,
    FEWEST_SIMILAR,
    FIXED_KEYS,
    MONTHS_PER_QUARTER,
    WEEKS_PER_QUARTER,
    DisplacedPath,
    FloatArray,
    Status,
    TypeKey,
)
from ripple_engine.government import benefit_weeks, weekly_benefit
from ripple_engine.households import committed_total, cushion_months, earner_rank, fixed_keys
from ripple_engine.measures import Population, displaced_path, weighted_median
from ripple_engine.params import Params
from ripple_engine.quarter import Normal
from ripple_engine.run import run_baseline, simulate_quarters
from ripple_engine.scenario import Scenario, baseline_of, check_scenario
from ripple_engine.setup import Setup, prepare
from ripple_engine.state import initial_spending
from ripple_engine.types import BoolArray, IntArray, Record, Snapshot


class Profile(Record):
    """A household someone describes. Codes are those of the engine's own lists; a detail left
    out matches everyone. `state` and `occupation_group` are places in the snapshot's lists."""

    kind: int | None = None
    youngest_child: int | None = None
    tenure: int | None = None
    occupation_group: int | None = None
    income_fifth: int | None = None
    cushion: int | None = None
    area: int | None = None
    state: int | None = None


class SimilarHouseholds(Record):
    """What households like this one look like and what happens to them in a scenario.

    Money is a typical (median) household's, dollars a month. `households` is how many records
    this rests on, `stands_for` how many real households. `ignored` lists details dropped
    because too few households matched all of them. Paths are shares of the main earners laid
    off since the start, empty if nobody was.
    """

    example: int
    households: int
    stands_for: float
    ignored: tuple[str, ...]
    fixed_costs: float
    flexible_spending: float
    months_of_savings: float | None  # None if there are no fixed costs to cover
    weekly_benefit: float
    benefit_weeks: int
    laid_off_share: float
    paths: dict[str, float]
    income_change: tuple[float, ...]  # total by quarter, against the baseline
    spending_change: tuple[float, ...]


_KEYS = {
    "kind": TypeKey.KIND,
    "youngest_child": TypeKey.YOUNGEST_CHILD,
    "tenure": TypeKey.TENURE,
    "occupation_group": TypeKey.OCCUPATION_GROUP,
    "income_fifth": TypeKey.INCOME_FIFTH,
    "area": TypeKey.AREA,
}


def fixed_costs(snapshot: Snapshot) -> FloatArray:
    """Cash costs that can't be cut quickly, payments on debts included, dollars a quarter, [H]."""
    data = snapshot.households
    committed = committed_total(initial_spending(snapshot), snapshot.bridge.category_group)
    total: FloatArray = committed - data.hh_own_rent + data.hh_min_debt_payment
    return total


def months_covered(snapshot: Snapshot) -> FloatArray:
    """Months of fixed costs that savings cover in the base year, [H]."""
    fixed = fixed_costs(snapshot)
    return cushion_months(snapshot.households.hh_liquid_savings, fixed, np.zeros_like(fixed))


def details(snapshot: Snapshot) -> dict[str, IntArray]:
    """Each household's value for every detail of a `Profile`, [H]."""
    data = snapshot.households
    keys = fixed_keys(data, earner_rank(data), snapshot.labour.occupation_group)
    return {name: keys[:, column] for name, column in _KEYS.items()} | {
        "cushion": np.searchsorted(CUSHION_BANDS, months_covered(snapshot), side="right"),
        "state": data.hh_state,
    }


def match(
    snapshot: Snapshot, profile: Profile, fewest: int = FEWEST_SIMILAR
) -> tuple[BoolArray, tuple[str, ...]]:
    """Households that fit, and the details ignored to find enough of them.

    Details are dropped from the last in `Profile` to the first, because the earlier ones
    matter more to what a household can do.
    """
    known = details(snapshot)
    wanted = [name for name, value in profile.model_dump().items() if value is not None]
    ignored: list[str] = []
    while True:
        fits = np.ones(snapshot.households.hh_weight.size, dtype=np.bool_)
        for name in wanted:
            fits &= known[name] == getattr(profile, name)
        if fits.sum() >= fewest or not wanted:
            return fits, tuple(ignored)
        ignored.append(wanted.pop())


def similar_households(
    snapshot: Snapshot, scenario: Scenario, params: Params, profile: Profile
) -> SimilarHouseholds:
    """Run the scenario and look only at households that fit the profile."""
    check_scenario(scenario, snapshot.meta)
    fits, ignored = match(snapshot, profile)
    data, seed = snapshot.households, scenario.uncertainty.seed
    weights = data.hh_weight * fits
    adult_weight = weights[data.p_household]
    main = earner_rank(data) == 0

    normal = run_baseline(snapshot, scenario, params, seed).quarters
    usual, _ = _follow(prepare(snapshot, baseline_of(scenario), params), seed, None, weights)
    changed, last = _follow(prepare(snapshot, scenario, params), seed, normal, weights)

    out = main & last.now.persons.laid_off
    by_path = np.bincount(
        displaced_path(last)[out], weights=adult_weight[out], minlength=len(DisplacedPath)
    )
    laid_off = float(by_path.sum())
    paths = {
        code: float(by_path[place] / laid_off)
        for place, (code, _) in enumerate(FIXED_KEYS["path"])
        if laid_off > 0
    }

    # What unemployment would bring the main earners now in work, under their state's law.
    earning = np.flatnonzero(main & fits[data.p_household] & (data.p_status == Status.EMPLOYED))
    home, rules = data.hh_state[data.p_household[earning]], snapshot.rules
    generosity = scenario.policy.unemployment_benefits
    cash = data.p_wage[earning] * snapshot.labour.cash_share[data.p_industry[earning]]
    weekly = weekly_benefit(cash / WEEKS_PER_QUARTER, home, rules, generosity.formula_scale)
    weeks = benefit_weeks(home, rules, generosity.max_weeks_scale).astype(np.float64)

    months = weighted_median(months_covered(snapshot), weights)
    return SimilarHouseholds(
        example=_typical(snapshot, np.flatnonzero(fits)),
        households=int(fits.sum()),
        stands_for=float(weights.sum()),
        ignored=ignored,
        fixed_costs=weighted_median(fixed_costs(snapshot), weights) / MONTHS_PER_QUARTER,
        flexible_spending=weighted_median(data.hh_flexible_budget, weights) / MONTHS_PER_QUARTER,
        months_of_savings=months if np.isfinite(months) else None,
        weekly_benefit=weighted_median(weekly, adult_weight[earning]),
        benefit_weeks=int(weighted_median(weeks, adult_weight[earning])),
        laid_off_share=laid_off / float(adult_weight[main].sum()),
        paths=paths,
        income_change=tuple((changed[:, 0] / usual[:, 0] - 1).tolist()),
        spending_change=tuple((changed[:, 1] / usual[:, 1] - 1).tolist()),
    )


def _follow(
    setup: Setup, seed: int, normal: tuple[Normal, ...] | None, weights: FloatArray
) -> tuple[FloatArray, Population]:
    """The group's total income and spending by quarter, [quarters, 2], and the last quarter."""
    totals = []
    for population, _ in simulate_quarters(setup, seed, normal):
        now = population.now.households
        totals.append([weights @ now.income, weights @ now.spending.sum(axis=1)])
    return np.array(totals), population


def _typical(snapshot: Snapshot, inside: IntArray) -> int:
    """The household whose pay is closest to the middle of its group, to follow as an example."""
    data = snapshot.households
    pay = np.bincount(data.p_household, weights=data.p_wage, minlength=data.hh_weight.size)
    middle = weighted_median(pay[inside], data.hh_weight[inside])
    return int(inside[np.abs(pay[inside] - middle).argmin()])
